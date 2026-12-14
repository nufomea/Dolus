// ======================================================================
// Dolus 3.0 — src/train/train_loop.h
// ======================================================================
// 책임: 세대 루프 오케스트레이션과 중단/재개.
//
// 포함할 내용:
//   - class TrainRun { create(name, mode, from); open(name); run(RunControl&) (체크포인트 있으면 재개)
//   -   loop: selfplay → train → quantize/export → (gate_every 세대마다 gate) → checkpoint → log.csv
//   -   두 모드 모두: 자기대국은 nets/best.nnue 로. gate_every 세대마다 새 망 vs best 게이트(Chess960 배치 + 8수 쌍, SPRT,
//       탐색 제한은 그 모드의 자기대국과 같음), H1 채택일 때만 best 교체. 불합격이어도 학습 가중치는 그대로 이어서 학습한다.
//       게이트 쌍은 번호 순서대로 확정하고 판정도 그 순서로 내리므로 결과가 쓰레드 수와 무관하며 중단·재개된다.
//   -   stop 요청 시 진행 중 게임/배치 완료 후 저장. RunControl::on_poll 로 status 출력 }
//   - list_runs(), export_net(name, file), print_status(name)
//
// 사용처: cli/train_cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "selfplay.h"
#include "trainer.h"
#include "checkpoint.h"
#include "../game/match.h"
#include "../util/input.h"
#include "../util/timer.h"

namespace dolus::train {


inline std::string runs_root() { return "runs"; }
inline std::string run_dir(const std::string& name) { return runs_root() + "/" + name; }

inline std::string gen_name(const char* prefix, int gen, const char* ext) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%05d%s", prefix, gen, ext);
    return buf;
}

inline bool valid_run_name(const std::string& n) {
    if (n.empty() || n.size() > 64) return false;
    for (char c : n)
        if (!(std::isalnum(uint8_t(c)) || c == '_' || c == '-' || c == '.')) return false;
    return n != "." && n != "..";
}

// 실행 중 진행 상황 (status 출력용)
struct RunProgress {
    int gen = 0;
    Phase phase = Phase::SELFPLAY;
    int64_t games = 0, games_total = 0, samples = 0;
    int epoch = 0, epochs = 0;
    int64_t batch = 0, batches = 0;
    double loss = 0;
    int gate_pairs = 0, gate_w = 0, gate_d = 0, gate_l = 0, gate_max_games = 0;
    double gate_llr = 0;
};

// 실행 제어: stop 플래그와 주기적 호출(입력 처리 등). on_poll 은 게임·배치마다 불린다.
struct RunControl {
    std::atomic<bool> stop{false};
    std::function<void(const RunProgress&)> on_poll;
    std::ostream* out = &std::cout;
    bool verbose = true;
};

class TrainRun {
public:
    // runs/<name>/ 와 config.cfg 생성
    static bool create(const std::string& name, TrainMode mode, const std::string& from, std::string* err) {
        if (!valid_run_name(name)) {
            if (err) *err = "이름은 영문·숫자·_-. 만 쓸 수 있습니다";
            return false;
        }
        const std::string dir = run_dir(name);
        if (util::file_exists(dir + "/config.cfg")) {
            if (err) *err = "이미 있는 실행입니다: " + dir;
            return false;
        }
        if (!from.empty() && !util::file_exists(from)) {
            if (err) *err = "시작 망 파일이 없습니다: " + from;
            return false;
        }
        if (!util::make_dirs(dir + "/data") || !util::make_dirs(dir + "/nets")) {
            if (err) *err = "폴더를 만들 수 없습니다: " + dir;
            return false;
        }
        TrainConfig cfg;
        cfg.mode = mode;
        cfg.from = from;
        if (mode == TrainMode::FAST) {
            cfg.epochs = 1;             // 3.1: 같은 데이터 반복을 줄인다 (SPRT H1)
            cfg.gate_max_games = 2000;  // 깊이 1 게이트는 빨라서 작은 향상도 판정될 때까지 둔다 (DEEP 은 400)
        }
        cfg.workers = std::max(1, int(std::thread::hardware_concurrency()) / 2);
        cfg.train_threads = cfg.workers;
        if (!cfg.save(dir + "/config.cfg")) {
            if (err) *err = "설정 저장 실패";
            return false;
        }
        return true;
    }

    bool open(const std::string& name, std::string* err) {
        name_ = name;
        dir_ = run_dir(name);
        if (!cfg_.load(dir_ + "/config.cfg", err)) return false;
        return true;
    }
    TrainConfig& config() { return cfg_; }
    const std::string& dir() const { return dir_; }
    const TrainState& state() const { return st_; }
    const Trainer& trainer() const { return tr_; }
    bool has_checkpoint() const {
        return util::file_exists(checkpoint_path(dir_)) || util::file_exists(checkpoint_prev_path(dir_));
    }

    // 체크포인트가 있으면 이어서, 없으면 처음부터. max_gens 세대(0 = 무한)까지 또는 stop 까지 돈다.
    // 반환: 0 정상(완료/중단), 1 오류
    int run(RunControl& ctl) {
        std::ostream& out = *ctl.out;
        if (has_checkpoint()) {
            std::string err;
            bool usedPrev = false;
            if (!load_checkpoint(dir_, st_, tr_, &err, &usedPrev)) {
                out << "재개 실패: " << err << "\n";
                return 1;
            }
            if (ctl.verbose)
                out << "재개: 세대 " << st_.gen << ", " << phase_name(st_.phase) << " 단계"
                    << (usedPrev ? " (checkpoint.bin 손상 → checkpoint.prev.bin 사용)" : "") << "\n";
            if (tr_.net.hidden != cfg_.hidden) {
                out << "은닉 크기는 학습 중에 바꿀 수 없습니다 (체크포인트 " << tr_.net.hidden << ", 설정 " << cfg_.hidden
                    << "). 체크포인트 값으로 계속합니다.\n";
                cfg_.hidden = tr_.net.hidden;
            }
            if (st_.mode == uint32_t(TrainMode::DEEP) && cfg_.mode == TrainMode::FAST) {
                // FAST→DEEP 전환을 체크포인트에 쓴 뒤 config.cfg 를 쓰기 전에 멈춘 경우
                apply_deep_config();
                if (!cfg_.save(dir_ + "/config.cfg")) {
                    out << "설정 저장 실패\n";
                    return 1;
                }
            }
            cfg_.stage_start = st_.stage_gen;
            if (st_.cfg_hash != cfg_.hash())
                out << "주의: 결과에 영향을 주는 설정이 체크포인트 이후 바뀌었습니다. 새 설정으로 계속합니다"
                       " (중단 없이 돌린 결과와 비트 일치는 보장되지 않음).\n";
        } else {
            tr_.init(cfg_.seed, cfg_.hidden);
            if (!cfg_.from.empty()) {
                std::string err;
                auto n = eval::load_network(cfg_.from, &err);
                if (!n) {
                    out << "시작 망 불러오기 실패: " << err << "\n";
                    return 1;
                }
                if (n->hidden != cfg_.hidden) {
                    out << "시작 망의 은닉 크기(" << n->hidden << ")가 설정 hidden(" << cfg_.hidden << ")과 다릅니다\n";
                    return 1;
                }
                tr_.net.from_network(*n);
            }
            st_ = TrainState{};
            st_.mode = uint32_t(cfg_.mode);
            st_.rng = util::Rng(cfg_.seed).save();
            // 시작 망(지정 망 또는 무작위 초기화)이 첫 best
            if (!eval::save_network(*tr_.net.quantize(), best_path())) {
                out << "망 저장 실패: " << best_path() << "\n";
                return 1;
            }
            st_.best_net = best_path();
            if (cfg_.mode == TrainMode::DEEP && cfg_.from.empty())
                out << "주의: 모드 B 를 무작위 초기화 망으로 시작합니다 (보통은 모드 A 의 best.nnue 를 from 으로 지정).\n";
            if (!save()) {
                out << "체크포인트 저장 실패\n";
                return 1;
            }
            if (ctl.verbose) out << "새 학습 시작: " << dir_ << " (" << train_mode_name(cfg_.mode) << ")\n";
        }
        st_.cfg_hash = cfg_.hash();
        while (!ctl.stop.load() && (cfg_.max_gens == 0 || st_.gen < cfg_.max_gens)) {
            if (st_.phase == Phase::SELFPLAY && st_.games_done == 0 && fast_finished()) {
                if (!switch_to_deep(ctl)) return 1;
            }
            if (st_.phase == Phase::SELFPLAY) {
                if (!selfplay_phase(ctl)) return 1;
            } else if (st_.phase == Phase::TRAIN) {
                if (!train_phase(ctl)) return 1;
            } else {
                if (!gate_phase(ctl)) return 1;
            }
        }
        if (ctl.stop.load() && ctl.verbose) out << "중단: 세대 " << st_.gen << ", " << phase_name(st_.phase) << " 단계에서 저장했습니다.\n";
        return 0;
    }

    RunProgress progress() const {
        RunProgress p;
        p.gen = st_.gen;
        p.phase = st_.phase;
        p.games = st_.games_done;
        p.games_total = cfg_.games_per_gen;
        p.samples = st_.committed_samples;
        p.epoch = st_.epoch;
        p.epochs = cfg_.epochs;
        p.batch = st_.batch;
        p.batches = batchesPerEpoch_;
        p.loss = st_.loss_count ? st_.loss_sum / double(st_.loss_count) : 0.0;
        p.gate_pairs = st_.gate_pairs;
        p.gate_w = st_.gate_w;
        p.gate_d = st_.gate_d;
        p.gate_l = st_.gate_l;
        p.gate_max_games = cfg_.gate_max_games;
        p.gate_llr = gate_sprt().llr();
        return p;
    }

    std::string data_path(int gen) const { return dir_ + "/data/" + gen_name("gen_", gen, ".bin"); }
    std::string net_path(int gen) const { return dir_ + "/nets/" + gen_name("gen_", gen, ".nnue"); }
    std::string best_path() const { return dir_ + "/nets/best.nnue"; }

    game::SprtState gate_sprt() const {
        game::SprtState s;
        s.elo0 = cfg_.gate_elo0;
        s.elo1 = cfg_.gate_elo1;
        s.w = st_.gate_w;
        s.d = st_.gate_d;
        s.l = st_.gate_l;
        return s;
    }

    // FAST 가 끝났는가: 게이트 연속 불합격이 fast_patience 이상
    bool fast_finished() const {
        return cfg_.mode == TrainMode::FAST && cfg_.fast_patience > 0 && st_.fail_streak >= cfg_.fast_patience;
    }

private:
    // DEEP 으로 바꿀 때 FAST 전용 기본값(새 FAST 실행의 epochs 1·gate_max_games 2000)이면 DEEP 기본값(2·400)으로 되돌린다
    void apply_deep_config() {
        const TrainConfig def;
        cfg_.mode = TrainMode::DEEP;
        if (cfg_.epochs == 1) cfg_.epochs = def.epochs;                          // 사용자가 바꾼 값은 그대로 둔다
        if (cfg_.gate_max_games == 2000) cfg_.gate_max_games = def.gate_max_games;
    }

    // FAST→DEEP 전환 (같은 실행 안에서, 세대 경계에서). 학습 가중치는 FAST best 로, Adam 상태는 0 으로,
    // 학습률 스케줄·HCE 감쇠·데이터 창은 이 세대부터 새로 센다. best 는 그대로 (DEEP 게이트의 첫 상대)
    bool switch_to_deep(RunControl& ctl) {
        std::ostream& out = *ctl.out;
        auto best = best_network(out);
        if (!best) return false;
        tr_.net.from_network(*best);
        tr_.opt.reset();
        apply_deep_config();
        st_.mode = uint32_t(TrainMode::DEEP);
        st_.stage_gen = st_.gen;
        st_.fail_streak = 0;
        cfg_.stage_start = st_.gen;
        if (!save() || !cfg_.save(dir_ + "/config.cfg")) {
            out << "FAST→DEEP 전환 저장 실패\n";
            return false;
        }
        if (ctl.verbose)
            out << "FAST 종료: 게이트 " << cfg_.fast_patience << "회 연속 불합격 → 세대 " << st_.gen
                << "부터 DEEP (best 에서 이어서, 깊이 " << cfg_.deep_depth << ")\n";
        return true;
    }

    bool save() {
        st_.cfg_hash = cfg_.hash();
        return save_checkpoint(dir_, st_, tr_);
    }

    bool selfplay_phase(RunControl& ctl) {
        std::ostream& out = *ctl.out;
        const std::string path = data_path(st_.gen);
        if (!truncate_to(path, st_.committed_samples)) {
            out << "데이터 파일 복구 실패: " << path << "\n";
            return false;
        }
        DataWriter writer;
        if (!writer.open_append(path)) {
            out << "데이터 파일을 열 수 없음: " << path << "\n";
            return false;
        }
        // 자기대국은 best 로 (게이트를 통과한 망만 데이터를 만든다)
        const std::shared_ptr<const eval::Network> net = best_network(out);
        if (!net) return false;
        util::Stopwatch sw;
        double baseMs = st_.selfplay_ms;
        bool ioError = false;
        if (ctl.verbose && st_.games_done == 0)
            out << "세대 " << st_.gen << ": 자기대국 " << cfg_.games_per_gen << "판 (동시 " << cfg_.workers << ")\n";
        auto commit = [&](int64_t, const SelfplayGame& g) {
            if (ioError) return;
            if (!writer.append_game(g.samples)) {
                ioError = true;
                ctl.stop = true;
                return;
            }
            ++st_.games_done;
            st_.committed_samples = writer.committed_count();
            if (g.result == game::GameResult::WHITE_WIN) ++st_.w;
            else if (g.result == game::GameResult::BLACK_WIN) ++st_.l;
            else ++st_.d;
            st_.plies += g.plies;
            if (st_.games_done % cfg_.ckpt_every_games == 0) {
                st_.selfplay_ms = baseMs + double(sw.elapsed_ms());
                if (!writer.sync() || !save()) {
                    ioError = true;
                    ctl.stop = true;
                }
            }
            if (ctl.on_poll) ctl.on_poll(progress());
        };
        run_selfplay(cfg_, st_.gen, net, st_.games_done, cfg_.games_per_gen - st_.games_done, cfg_.workers, commit, &ctl.stop);
        st_.selfplay_ms = baseMs + double(sw.elapsed_ms());
        if (ioError || !writer.sync()) {
            out << "데이터 쓰기 오류 (저장 공간을 확인하세요)\n";
            return false;
        }
        writer.close();
        if (st_.games_done >= cfg_.games_per_gen) {
            st_.phase = Phase::TRAIN;
            st_.epoch = 0;
            st_.batch = 0;
            st_.loss_sum = 0;
            st_.loss_count = 0;
            if (ctl.verbose)
                out << "  자기대국 완료: " << st_.games_done << "판, 샘플 " << st_.committed_samples << ", 백 +" << st_.w
                    << " =" << st_.d << " -" << st_.l << ", 평균 " << (st_.games_done ? st_.plies / st_.games_done : 0)
                    << " ply, " << int64_t(st_.selfplay_ms / 1000) << "초\n";
        }
        if (!save()) {
            out << "체크포인트 저장 실패\n";
            return false;
        }
        return true;
    }

    // 학습 데이터: 최근 window_gens 세대. 검증 세트는 "게임 단위"로 뺀다: 최신 세대의 val_every 번째 게임마다 하나.
    // (같은 게임의 포지션은 결과·평가가 강하게 얽혀 있어서, 포지션 단위로 나누면 검증 손실이 암기 정도를 따라간다.)
    // 이전 세대에서도 같은 번호의 게임은 학습에서 뺀다(고정 홀드아웃).
    void load_window(std::vector<PackedSample>& train, std::vector<PackedSample>& val) const {
        train.clear();
        val.clear();
        const int g0 = std::max(st_.stage_gen, st_.gen - cfg_.window_gens + 1);  // 모드 전환 전 데이터는 쓰지 않는다
        for (int g = g0; g <= st_.gen; ++g) {
            std::vector<PackedSample> v;
            read_samples(data_path(g), v, g == st_.gen ? st_.committed_samples : -1);
            const std::vector<int32_t> gi = game_index(v);
            for (size_t i = 0; i < v.size(); ++i) {
                if (cfg_.fast_quiet_only && v[i].noisy()) continue;  // 게임 번호는 거르기 전에 매겨 홀드아웃이 그대로
                const bool held = gi[i] % cfg_.val_every == cfg_.val_every - 1;
                if (!held) train.push_back(v[i]);
                else if (g == st_.gen) val.push_back(v[i]);
            }
        }
    }

    bool train_phase(RunControl& ctl) {
        std::ostream& out = *ctl.out;
        std::vector<PackedSample> data, val;
        load_window(data, val);
        if (data.empty()) {
            out << "학습 데이터가 없습니다\n";
            return false;
        }
        const double lr = cfg_.lr_at_gen(st_.gen);
        const size_t B = size_t(cfg_.batch);
        batchesPerEpoch_ = int64_t((data.size() + B - 1) / B);
        if (ctl.verbose && st_.epoch == 0 && st_.batch == 0)
            out << "  학습: 샘플 " << data.size() << " (검증 " << val.size() << "), 에폭 " << cfg_.epochs << " × 배치 "
                << batchesPerEpoch_ << ", lr " << lr << "\n";
        util::Stopwatch sw;
        const double baseMs = st_.train_ms;
        while (st_.epoch < cfg_.epochs) {
            const auto perm = Trainer::permutation(data.size(), cfg_.seed, st_.gen, st_.epoch);
            while (st_.batch < batchesPerEpoch_) {
                if (ctl.stop.load()) {
                    st_.train_ms = baseMs + double(sw.elapsed_ms());
                    return save() ? true : (out << "체크포인트 저장 실패\n", false);
                }
                const size_t b = size_t(st_.batch) * B, e = std::min(data.size(), b + B);
                st_.loss_sum += tr_.train_batch(cfg_, data, perm, b, e, st_.gen, st_.epoch, lr, cfg_.train_threads);
                st_.loss_count += int64_t(e - b);
                ++st_.batch;
                if (st_.batch % cfg_.ckpt_every_batches == 0) {
                    st_.train_ms = baseMs + double(sw.elapsed_ms());
                    if (!save()) {
                        out << "체크포인트 저장 실패\n";
                        return false;
                    }
                }
                if (ctl.on_poll) ctl.on_poll(progress());
            }
            ++st_.epoch;
            st_.batch = 0;
        }
        st_.train_ms = baseMs + double(sw.elapsed_ms());
        const EvalStats vs = tr_.evaluate(cfg_, val, st_.gen, cfg_.train_threads);
        const double trainLoss = st_.loss_count ? st_.loss_sum / double(st_.loss_count) : 0.0;
        // 내보내기: 세대 망. best 는 게이트를 통과할 때만 바뀐다
        auto qnet = tr_.net.quantize();
        const std::string np = net_path(st_.gen);
        const bool fast = cfg_.mode == TrainMode::FAST;
        if (!eval::save_network(*qnet, np)) {
            out << "망 저장 실패: " << np << "\n";
            return false;
        }
        st_.val_loss = vs.loss;
        st_.val_mae = vs.mae_hce;
        st_.train_samples = int64_t(data.size());
        if (ctl.verbose) {
            char buf[256];
            if (fast)
                std::snprintf(buf, sizeof(buf), "  학습 완료: train loss %.4f, val loss %.4f, |NNUE−HCE| %.1fcp, %d초 → %s\n",
                              trainLoss, vs.loss, vs.mae_hce, int(st_.train_ms / 1000), np.c_str());
            else
                std::snprintf(buf, sizeof(buf), "  학습 완료: train loss %.4f, val loss %.4f, %d초 → %s\n", trainLoss, vs.loss,
                              int(st_.train_ms / 1000), np.c_str());
            out << buf;
        }
        const bool gateNow = cfg_.gate_every > 0 && (st_.gen + 1) % cfg_.gate_every == 0;
        if (gateNow) {
            st_.phase = Phase::GATE;
            st_.gate_pairs = st_.gate_w = st_.gate_d = st_.gate_l = 0;
            st_.gate_ms = 0;
            if (!save()) {
                out << "체크포인트 저장 실패\n";
                return false;
            }
            return true;
        }
        return finish_generation(ctl, "-");
    }

    // 세대 마무리: log.csv 한 줄, 다음 세대로, 체크포인트
    bool finish_generation(RunControl& ctl, const std::string& gateCol) {
        const double trainLoss = st_.loss_count ? st_.loss_sum / double(st_.loss_count) : 0.0;
        append_log(trainLoss, cfg_.lr_at_gen(st_.gen), gateCol);
        st_.gen++;
        st_.phase = Phase::SELFPLAY;
        st_.games_done = st_.committed_samples = 0;
        st_.epoch = 0;
        st_.batch = 0;
        st_.loss_sum = 0;
        st_.loss_count = 0;
        st_.w = st_.d = st_.l = 0;
        st_.plies = 0;
        st_.selfplay_ms = st_.train_ms = st_.gate_ms = 0;
        st_.gate_pairs = st_.gate_w = st_.gate_d = st_.gate_l = 0;
        if (!save()) {
            *ctl.out << "체크포인트 저장 실패\n";
            return false;
        }
        return true;
    }

    // best.nnue (자기대국·게이트 상대). 파일이 없으면 현재 가중치로 다시 만든다
    std::shared_ptr<const eval::Network> best_network(std::ostream& out) {
        if (bestNet_) return bestNet_;
        std::string err;
        auto n = eval::load_network(best_path(), &err);
        if (!n) {
            out << "best.nnue 를 읽을 수 없어 현재 가중치로 다시 만듭니다 (" << err << ")\n";
            std::shared_ptr<const eval::Network> q(tr_.net.quantize());
            if (!eval::save_network(*q, best_path())) {
                out << "망 저장 실패: " << best_path() << "\n";
                return nullptr;
            }
            st_.best_net = best_path();
            bestNet_ = q;
            return bestNet_;
        }
        bestNet_ = std::shared_ptr<const eval::Network>(std::move(n));
        return bestNet_;
    }

    // 게이트 탐색 제한: 그 모드의 자기대국과 같다 (FAST: 깊이 1·fast_max_nodes, DEEP: deep_depth·deep_nodes)
    search::SearchLimits gate_limits() const {
        search::SearchLimits lim;
        if (cfg_.mode == TrainMode::FAST) {
            lim.depth = 1;
            lim.nodes = uint64_t(cfg_.fast_max_nodes);
        } else {
            lim.depth = cfg_.deep_depth;
            lim.nodes = uint64_t(cfg_.deep_nodes);
        }
        return lim;
    }

    // 게이트 엔진: NNUE 고정 망, 쓰레드 1, 랜덤 선택 끔 (결정적). 탐색 기법은 자기대국과 같다 (FAST 정지 탐색 설정 포함)
    std::unique_ptr<search::Engine> make_gate_engine(std::shared_ptr<const eval::Network> net) const {
        auto e = std::make_unique<search::Engine>();
        search::EngineOptions o = e->options();
        o.threads = 1;
        o.hash_mb = size_t(cfg_.selfplay_hash_mb);
        o.eval_mode = eval::EvalMode::NNUE;
        o.keep_tt = false;
        o.random_seed = 1;
        o.features.qsearch = cfg_.mode == TrainMode::FAST ? cfg_.fast_qsearch : true;
        o.selection.random_margin_cp = 0;
        e->set_options(o);
        e->set_fixed_network(std::move(net));
        return e;
    }

    // 게이트: 새 망(이번 세대 가중치) vs best. 쌍 p = Chess960 배치 + 무작위 8수에서 색을 바꿔 두 판.
    // 쌍을 번호 순서대로 확정하며 매 쌍 뒤에 SPRT 판정 → H1 이면 합격, H0 또는 gate_max_games 도달이면 불합격.
    bool gate_phase(RunControl& ctl) {
        std::ostream& out = *ctl.out;
        auto best = best_network(out);
        if (!best) return false;
        const std::shared_ptr<const eval::Network> cand(tr_.net.quantize());
        const int maxPairs = (cfg_.gate_max_games + 1) / 2;
        const uint64_t seed = mix_seed(cfg_.seed, 0x6A7E, uint64_t(st_.gen));
        auto decided = [&]() { return gate_sprt().decide() != 0 || st_.gate_pairs >= maxPairs; };
        const search::SearchLimits lim = gate_limits();
        if (ctl.verbose && st_.gate_pairs == 0)
            out << "  게이트: 새 망 vs best, 깊이 " << lim.depth << "·노드 " << lim.nodes << " (자기대국과 같음), SPRT("
                << cfg_.gate_elo0 << ", " << cfg_.gate_elo1 << "), 최대 " << 2 * maxPairs << "판 (동시 " << cfg_.workers << ")\n";
        const game::Adjudication adj = deep_adjudication(cfg_);
        struct PairResult { int w = 0, d = 0, l = 0; };
        std::mutex mtx;
        std::map<int, PairResult> pending;
        std::atomic<int> nextPair{st_.gate_pairs};
        std::atomic<bool> done{decided()};
        bool ioError = false;
        util::Stopwatch sw;
        const double baseMs = st_.gate_ms;
        const int ckptPairs = std::max(1, cfg_.ckpt_every_games / 2);
        auto worker = [&]() {
            auto ec = make_gate_engine(cand);
            auto eb = make_gate_engine(best);
            while (!done.load() && !ctl.stop.load()) {
                const int p = nextPair.fetch_add(1);
                if (p >= maxPairs) break;
                const game::Opening op = game::pair_opening(seed, p, 8, true);
                PairResult pr;
                for (int side = 0; side < 2; ++side) {
                    const bool candWhite = side == 0;
                    const game::GameResult r = candWhite
                        ? game::play_engine_game(*ec, *eb, op.fen, op.moves, lim, cfg_.max_plies, adj)
                        : game::play_engine_game(*eb, *ec, op.fen, op.moves, lim, cfg_.max_plies, adj);
                    if (r == game::GameResult::DRAW || r == game::GameResult::ONGOING) ++pr.d;
                    else if ((r == game::GameResult::WHITE_WIN) == candWhite) ++pr.w;
                    else ++pr.l;
                }
                std::lock_guard<std::mutex> lk(mtx);
                if (done.load()) break;  // 판정 이후에 끝난 쌍은 버린다
                pending.emplace(p, pr);
                while (!pending.empty() && pending.begin()->first == st_.gate_pairs && !done.load()) {
                    const PairResult& c = pending.begin()->second;
                    st_.gate_w += c.w;
                    st_.gate_d += c.d;
                    st_.gate_l += c.l;
                    ++st_.gate_pairs;
                    pending.erase(pending.begin());
                    if (decided()) done = true;
                    if (!done.load() && st_.gate_pairs % ckptPairs == 0) {
                        st_.gate_ms = baseMs + double(sw.elapsed_ms());
                        if (!save()) {
                            ioError = true;
                            ctl.stop = true;
                        }
                    }
                    if (ctl.on_poll) ctl.on_poll(progress());
                }
            }
        };
        const int n = std::max(1, std::min(cfg_.workers, maxPairs));
        std::vector<std::thread> ts;
        for (int i = 1; i < n; ++i) ts.emplace_back(worker);
        worker();
        for (auto& t : ts) t.join();
        st_.gate_ms = baseMs + double(sw.elapsed_ms());
        if (ioError) {
            out << "체크포인트 저장 실패\n";
            return false;
        }
        if (!decided()) return save() ? true : (out << "체크포인트 저장 실패\n", false);  // 중단: 이어서 진행
        const game::SprtState sp = gate_sprt();
        const bool pass = sp.decide() > 0;
        ++st_.gates_total;
        st_.fail_streak = pass ? 0 : st_.fail_streak + 1;
        if (pass) {
            if (!eval::save_network(*cand, best_path())) {
                out << "망 저장 실패: " << best_path() << "\n";
                return false;
            }
            bestNet_ = cand;
            st_.best_net = best_path();
            ++st_.gates_passed;
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s +%d=%d-%d", pass ? "pass" : "fail", sp.w, sp.d, sp.l);
        if (ctl.verbose) {
            char line[256];
            std::snprintf(line, sizeof(line), "  게이트 %s: +%d =%d -%d (%d판), Elo %+.1f, LLR %.2f%s, %d초\n",
                          pass ? "합격 → best.nnue 교체" : "불합격 (best 유지, 학습은 이어서)", sp.w, sp.d, sp.l, sp.games(),
                          sp.elo(), sp.llr(), sp.decide() == 0 ? " (최대 게임 수 도달)" : "", int(st_.gate_ms / 1000));
            out << line;
        }
        return finish_generation(ctl, buf);
    }

    void append_log(double trainLoss, double lr, const std::string& gateCol) {
        const std::string path = dir_ + "/log.csv";
        const bool fresh = !util::file_exists(path);
        FILE* f = std::fopen(path.c_str(), "a");
        if (!f) return;
        if (fresh)
            std::fprintf(f, "gen,games,samples,train_samples,train_loss,val_loss,val_mae_hce_cp,white_w,draw,white_l,avg_plies,lr,"
                            "gate,selfplay_s,train_s,gate_s,mode\n");
        std::fprintf(f, "%d,%lld,%lld,%lld,%.6f,%.6f,%.2f,%d,%d,%d,%.1f,%.3g,%s,%.1f,%.1f,%.1f,%s\n", st_.gen,
                     (long long)st_.games_done, (long long)st_.committed_samples, (long long)st_.train_samples, trainLoss,
                     st_.val_loss, st_.val_mae, st_.w, st_.d, st_.l,
                     st_.games_done ? double(st_.plies) / st_.games_done : 0.0, lr, gateCol.c_str(), st_.selfplay_ms / 1000,
                     st_.train_ms / 1000, st_.gate_ms / 1000, train_mode_name(cfg_.mode));
        std::fclose(f);
    }

    std::string name_, dir_;
    TrainConfig cfg_;
    TrainState st_;
    Trainer tr_;
    int64_t batchesPerEpoch_ = 0;
    std::shared_ptr<const eval::Network> bestNet_;  // 자기대국·게이트 상대 (best.nnue 캐시)
};

// 진행 상황 한 줄
inline std::string format_progress(const RunProgress& p) {
    char buf[200];
    if (p.phase == Phase::SELFPLAY)
        std::snprintf(buf, sizeof(buf), "세대 %d 자기대국 %lld/%lld판, 샘플 %lld", p.gen, (long long)p.games,
                      (long long)p.games_total, (long long)p.samples);
    else if (p.phase == Phase::TRAIN)
        std::snprintf(buf, sizeof(buf), "세대 %d 학습 에폭 %d/%d, 배치 %lld/%lld, loss %.4f", p.gen, p.epoch + 1, p.epochs,
                      (long long)p.batch, (long long)p.batches, p.loss);
    else
        std::snprintf(buf, sizeof(buf), "세대 %d 게이트 %d/%d판, 새 망 +%d =%d -%d, LLR %.2f", p.gen, 2 * p.gate_pairs,
                      p.gate_max_games, p.gate_w, p.gate_d, p.gate_l, p.gate_llr);
    return buf;
}

inline std::vector<std::string> list_runs() {
    std::vector<std::string> out;
    for (const std::string& n : util::list_dirs(runs_root()))
        if (util::file_exists(run_dir(n) + "/config.cfg")) out.push_back(n);
    return out;
}

// 상태 요약 (실행 중이 아닐 때)
inline bool print_status(const std::string& name, std::ostream& out) {
    TrainRun run;
    std::string err;
    if (!run.open(name, &err)) {
        out << err << "\n";
        return false;
    }
    out << "실행 " << name << " (" << train_mode_name(run.config().mode) << ")\n";
    if (!run.has_checkpoint()) {
        out << "  아직 시작하지 않음 (train start " << name << ")\n";
        return true;
    }
    TrainState st;
    auto tr = std::make_unique<Trainer>();
    if (!load_checkpoint(run.dir(), st, *tr, &err)) {
        out << "  " << err << "\n";
        return false;
    }
    out << "  세대 " << st.gen << ", " << phase_name(st.phase) << " 단계, 이번 세대 게임 " << st.games_done << "/"
        << run.config().games_per_gen << ", 샘플 " << st.committed_samples;
    if (st.phase == Phase::TRAIN) out << ", 에폭 " << st.epoch + 1 << " 배치 " << st.batch;
    if (st.phase == Phase::GATE) out << ", 게이트 " << 2 * st.gate_pairs << "판 (+" << st.gate_w << " =" << st.gate_d << " -" << st.gate_l << ")";
    out << "\n  게이트 통과 " << st.gates_passed << "/" << st.gates_total << ", 연속 불합격 " << st.fail_streak;
    if (run.config().mode == TrainMode::FAST && run.config().fast_patience > 0)
        out << " (" << run.config().fast_patience << "회면 DEEP 으로 전환)";
    if (run.config().mode == TrainMode::DEEP && st.stage_gen > 0) out << ", 세대 " << st.stage_gen << "부터 DEEP (FAST 에서 전환)";
    out << "\n  최근 망: " << (st.best_net.empty() ? "없음" : st.best_net) << "\n";
    std::ifstream log(run.dir() + "/log.csv");
    std::string line, last, header;
    std::getline(log, header);
    while (std::getline(log, line))
        if (!line.empty()) last = line;
    if (!last.empty()) out << "  log.csv 마지막 행:\n    " << header << "\n    " << last << "\n";
    return true;
}

// 현재 float 망을 양자화해 파일로 내보낸다
inline bool export_net(const std::string& name, const std::string& file, std::ostream& out) {
    TrainRun run;
    std::string err;
    if (!run.open(name, &err)) {
        out << err << "\n";
        return false;
    }
    TrainState st;
    auto tr = std::make_unique<Trainer>();
    if (!load_checkpoint(run.dir(), st, *tr, &err)) {
        out << err << "\n";
        return false;
    }
    if (!eval::save_network(*tr->net.quantize(), file)) {
        out << "저장 실패: " << file << "\n";
        return false;
    }
    out << "내보냄: " << file << " (세대 " << st.gen << ", " << phase_name(st.phase) << " 단계의 현재 가중치)\n";
    return true;
}

}  // namespace dolus::train
