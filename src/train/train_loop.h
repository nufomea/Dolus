// ======================================================================
// Dolus 3.0 — src/train/train_loop.h
// ======================================================================
// 책임: 세대 루프 오케스트레이션과 중단/재개.
//
// 포함할 내용:
//   - class TrainRun { create(name, mode, from); open(name); run(RunControl&) (체크포인트 있으면 재개)
//   -   loop: selfplay → train → quantize/export → (DEEP: gate, M9) → checkpoint → log.csv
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
#include <memory>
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
        if (cfg_.mode == TrainMode::DEEP) {
            out << "모드 B(DEEP)는 M9 에서 구현됩니다.\n";
            return 1;
        }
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
            if (st_.cfg_hash != cfg_.hash())
                out << "주의: 결과에 영향을 주는 설정이 체크포인트 이후 바뀌었습니다. 새 설정으로 계속합니다"
                       " (중단 없이 돌린 결과와 비트 일치는 보장되지 않음).\n";
        } else {
            tr_.init(cfg_.seed);
            if (!cfg_.from.empty()) {
                std::string err;
                auto n = eval::load_network(cfg_.from, &err);
                if (!n) {
                    out << "시작 망 불러오기 실패: " << err << "\n";
                    return 1;
                }
                tr_.net.from_network(*n);
            }
            st_ = TrainState{};
            st_.mode = uint32_t(cfg_.mode);
            st_.rng = util::Rng(cfg_.seed).save();
            if (!save()) {
                out << "체크포인트 저장 실패\n";
                return 1;
            }
            if (ctl.verbose) out << "새 학습 시작: " << dir_ << " (" << train_mode_name(cfg_.mode) << ")\n";
        }
        st_.cfg_hash = cfg_.hash();
        while (!ctl.stop.load() && (cfg_.max_gens == 0 || st_.gen < cfg_.max_gens)) {
            if (st_.phase == Phase::SELFPLAY) {
                if (!selfplay_phase(ctl)) return 1;
            } else if (st_.phase == Phase::TRAIN) {
                if (!train_phase(ctl)) return 1;
            } else {
                st_.phase = Phase::SELFPLAY;  // GATE 는 M9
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
        return p;
    }

    std::string data_path(int gen) const { return dir_ + "/data/" + gen_name("gen_", gen, ".bin"); }
    std::string net_path(int gen) const { return dir_ + "/nets/" + gen_name("gen_", gen, ".nnue"); }

private:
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
        const std::shared_ptr<const eval::Network> net(tr_.net.quantize());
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

    // 학습 데이터: 최근 window_gens 세대. 최신 세대의 val_every 번째마다 검증 세트로 뺀다
    void load_window(std::vector<PackedSample>& train, std::vector<PackedSample>& val) const {
        train.clear();
        val.clear();
        const int g0 = std::max(0, st_.gen - cfg_.window_gens + 1);
        for (int g = g0; g <= st_.gen; ++g) {
            std::vector<PackedSample> v;
            read_samples(data_path(g), v, g == st_.gen ? st_.committed_samples : -1);
            if (g == st_.gen) {
                for (size_t i = 0; i < v.size(); ++i)
                    (int64_t(i) % cfg_.val_every == cfg_.val_every - 1 ? val : train).push_back(v[i]);
            } else {
                for (size_t i = 0; i < v.size(); ++i)
                    if (int64_t(i) % cfg_.val_every != cfg_.val_every - 1) train.push_back(v[i]);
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
        // 내보내기: 세대 망 + best (모드 A 는 게이트 없이 최신 망이 best)
        auto qnet = tr_.net.quantize();
        const std::string np = net_path(st_.gen);
        if (!eval::save_network(*qnet, np) || !eval::save_network(*qnet, dir_ + "/nets/best.nnue")) {
            out << "망 저장 실패: " << np << "\n";
            return false;
        }
        st_.best_net = dir_ + "/nets/best.nnue";
        append_log(trainLoss, vs, lr, int64_t(data.size()));
        if (ctl.verbose) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "  학습 완료: train loss %.4f, val loss %.4f, |NNUE−HCE| %.1fcp, %d초 → %s\n",
                          trainLoss, vs.loss, vs.mae_hce, int(st_.train_ms / 1000), np.c_str());
            out << buf;
        }
        st_.gen++;
        st_.phase = Phase::SELFPLAY;
        st_.games_done = st_.committed_samples = 0;
        st_.epoch = 0;
        st_.batch = 0;
        st_.loss_sum = 0;
        st_.loss_count = 0;
        st_.w = st_.d = st_.l = 0;
        st_.plies = 0;
        st_.selfplay_ms = st_.train_ms = 0;
        if (!save()) {
            out << "체크포인트 저장 실패\n";
            return false;
        }
        return true;
    }

    void append_log(double trainLoss, const EvalStats& vs, double lr, int64_t trainSamples) {
        const std::string path = dir_ + "/log.csv";
        const bool fresh = !util::file_exists(path);
        FILE* f = std::fopen(path.c_str(), "a");
        if (!f) return;
        if (fresh)
            std::fprintf(f, "gen,games,samples,train_samples,train_loss,val_loss,val_mae_hce_cp,white_w,draw,white_l,avg_plies,lr,"
                            "gate,selfplay_s,train_s\n");
        std::fprintf(f, "%d,%lld,%lld,%lld,%.6f,%.6f,%.2f,%d,%d,%d,%.1f,%.3g,%s,%.1f,%.1f\n", st_.gen,
                     (long long)st_.games_done, (long long)st_.committed_samples, (long long)trainSamples, trainLoss, vs.loss,
                     vs.mae_hce, st_.w, st_.d, st_.l, st_.games_done ? double(st_.plies) / st_.games_done : 0.0, lr, "-",
                     st_.selfplay_ms / 1000, st_.train_ms / 1000);
        std::fclose(f);
    }

    std::string name_, dir_;
    TrainConfig cfg_;
    TrainState st_;
    Trainer tr_;
    int64_t batchesPerEpoch_ = 0;
};

// 진행 상황 한 줄
inline std::string format_progress(const RunProgress& p) {
    char buf[200];
    if (p.phase == Phase::SELFPLAY)
        std::snprintf(buf, sizeof(buf), "세대 %d 자기대국 %lld/%lld판, 샘플 %lld", p.gen, (long long)p.games,
                      (long long)p.games_total, (long long)p.samples);
    else
        std::snprintf(buf, sizeof(buf), "세대 %d 학습 에폭 %d/%d, 배치 %lld/%lld, loss %.4f", p.gen, p.epoch + 1, p.epochs,
                      (long long)p.batch, (long long)p.batches, p.loss);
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
