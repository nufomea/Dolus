// ======================================================================
// Dolus 4 (예비) — src/zero/trainer.h
// ======================================================================
// 책임: 무작위 대국 자료 → 증명 퍼즐 자료 → 자기대국 순의 시간 기반 학습.
// WDL 과 결과별 종국 진척도 t=exp(-남은 반수/τ) 를 별도 학습한다.
// 사람/다른 엔진 평가값을 학습 정답으로 사용하지 않는다. 최고 망은 고정 상대 평가만 사용한다.
// 시작: 표준 시작에서 무작위 수 또는 무작위 합법 기물 배치, 반반.
// 세대는 수집 묶음의 카운터이며 종료 조건은 시간·사용자 중단뿐이다.
// 포함할 내용: struct ZeroConfig, play_selfplay_game(), class ZeroRun (상태 저장·재개·학습 루프)
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include "zero_match.h"
#include "pretrain_data.h"
#include "../game/random_pos.h"
#include "../util/kvconfig.h"
#include "../util/timer.h"

namespace dolus::zero {

struct ZeroConfig {
    // 망
    int d_model = 128, layers = 4, heads = 4, mlp = 256, registers = 4;
    std::string token_kind = "info", tokens_off;
    // 자기대국: 게임 수는 한 번의 수집 묶음일 뿐 종료 조건이 아니다.
    int games_per_gen = 128, max_plies = 300, random_plies_min = 2, random_plies_max = 10;
    double temp = 0.01, temp_late = 0.003;
    int temp_plies = 20;
    // 종국 거리: t=exp(-remaining_plies/progress_tau), t=1 은 종국.
    double progress_tau = 200, wdl_weight = 1.0, progress_weight = 1.0;
    // 시간은 분 단위. train 호출마다 train_minutes 만큼 추가로 수행한다.
    double train_minutes = 900, random_pretrain_minutes = 30, puzzle_pretrain_minutes = 30;
    int random_samples = 100000, puzzle_samples = 16384, validation_samples = 192;
    int random_game_max_plies = 500, pretrain_mate = 2;
    std::string puzzle_import;
    // 옵티마이저 시간 기준 순환 학습률
    int batch = 256, buffer = 300000;
    double reuse = 3, lr = 5e-4, lr_min = 5e-5, wd = 0.01;
    double warmup_minutes = 5, lr_cycle_minutes = 120, lr_cycle_decay = 0.9;
    bool mirror = true;
    // 시간 기반 평가, 저장. gen 은 기록용 카운터만.
    double eval_minutes = 30, save_minutes = 5, keep_minutes = 60;
    int eval_games = 100;
    uint64_t seed = 1;

    template <class F>
    void each(F&& f) {
        f("d_model", d_model); f("layers", layers); f("heads", heads); f("mlp", mlp); f("registers", registers); f("token_kind", token_kind); f("tokens_off", tokens_off);
        f("games_per_gen", games_per_gen); f("max_plies", max_plies); f("random_plies_min", random_plies_min); f("random_plies_max", random_plies_max);
        f("temp", temp); f("temp_late", temp_late); f("temp_plies", temp_plies);
        f("progress_tau", progress_tau); f("wdl_weight", wdl_weight); f("progress_weight", progress_weight);
        f("train_minutes", train_minutes); f("random_pretrain_minutes", random_pretrain_minutes); f("puzzle_pretrain_minutes", puzzle_pretrain_minutes);
        f("random_samples", random_samples); f("puzzle_samples", puzzle_samples); f("validation_samples", validation_samples);
        f("random_game_max_plies", random_game_max_plies); f("pretrain_mate", pretrain_mate); f("puzzle_import", puzzle_import);
        f("batch", batch); f("buffer", buffer); f("reuse", reuse); f("lr", lr); f("lr_min", lr_min); f("wd", wd);
        f("warmup_minutes", warmup_minutes); f("lr_cycle_minutes", lr_cycle_minutes); f("lr_cycle_decay", lr_cycle_decay);
        f("mirror", mirror); f("eval_minutes", eval_minutes); f("save_minutes", save_minutes); f("keep_minutes", keep_minutes); f("eval_games", eval_games); f("seed", seed);
    }
    static bool parse(const std::string& s, int& v) { return num(s, [&](size_t* p) { v = std::stoi(s, p); }); }
    static bool parse(const std::string& s, uint64_t& v) { return num(s, [&](size_t* p) { v = std::stoull(s, p); }); }
    static bool parse(const std::string& s, double& v) { return num(s, [&](size_t* p) { v = std::stod(s, p); }); }
    static bool parse(const std::string& s, bool& v) {
        v = s == "1" || s == "true" || s == "on";
        return v || s == "0" || s == "false" || s == "off";
    }
    static bool parse(const std::string& s, std::string& v) { v = s; return true; }
    static bool structural(const std::string& k) {
        return k == "d_model" || k == "layers" || k == "heads" || k == "mlp" || k == "token_kind" || k == "tokens_off" || k == "registers"
            || k == "random_pretrain_minutes" || k == "puzzle_pretrain_minutes" || k == "random_samples" || k == "puzzle_samples" || k == "validation_samples"
            || k == "pretrain_mate" || k == "puzzle_import" || k == "random_game_max_plies" || k == "random_plies_min" || k == "random_plies_max"
            || k == "seed" || k == "progress_tau" || k == "eval_games" || k == "lr_cycle_minutes" || k == "warmup_minutes";
    }
    bool set(const std::string& key, const std::string& val) {
        bool ok = false;
        each([&](const char* k, auto& v) { if (key == k) ok = parse(val, v); });
        return ok;
    }
    bool load(const std::string& path) {
        util::KvConfig kv;
        if (!kv.load(path) || !kv.has("progress_tau") || !kv.has("random_pretrain_minutes")) return false;
        bool ok = true;
        each([&](const char* k, auto& v) { if (kv.has(k) && !parse(kv.get(k), v)) ok = false; });
        return ok;
    }
    bool save(const std::string& path) {
        util::KvConfig kv;
        each([&](const char* k, auto& v) {
            std::ostringstream s;
            s << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
            kv.set(k, s.str());
        });
        return kv.save(path, "Dolus 4 시간 기반 학습 설정 (docs/DOLUS4.md)");
    }
    bool valid(std::string* why) const {
        auto bad = [&](const char* m) { if (why) *why = m; return false; };
        NetConfig n;
        if (!net_config(n) || !n.valid()) return bad("망 구조 값 오류");
        if (games_per_gen < 1 || games_per_gen > 100000 || max_plies < 1 || max_plies > 60000
            || random_plies_min < 0 || random_plies_max < random_plies_min || random_plies_max > 500 || temp_plies < 0
            || !std::isfinite(temp) || !std::isfinite(temp_late) || temp < 0 || temp_late < 0) return bad("자기대국 값 오류");
        for (double x : {progress_tau, wdl_weight, progress_weight, train_minutes, random_pretrain_minutes, puzzle_pretrain_minutes, reuse, lr,
                        lr_min, wd, warmup_minutes, lr_cycle_minutes, lr_cycle_decay, eval_minutes, save_minutes, keep_minutes})
            if (!std::isfinite(x) || x < 0) return bad("유한한 0 이상의 설정이 필요합니다");
        if (progress_tau <= 0 || wdl_weight <= 0 || progress_weight <= 0 || train_minutes <= 0 || batch < 1 || buffer < batch || reuse <= 0
            || lr <= 0 || lr_min <= 0 || lr_min > lr || lr_cycle_minutes <= 0 || warmup_minutes >= lr_cycle_minutes
            || lr_cycle_decay <= 0 || lr_cycle_decay > 1 || save_minutes <= 0 || eval_games < 2 || eval_games % 2)
            return bad("학습/시간/평가 설정 오류");
        if (random_samples < 3 || random_samples > 1000000 || puzzle_samples < 3 || puzzle_samples > 100000
            || validation_samples < 3 || validation_samples > 10000 || random_game_max_plies < 10 || random_game_max_plies > 60000
            || pretrain_mate < 1 || pretrain_mate > 3) return bad("사전학습 자료 설정 오류");
        return true;
    }
    bool net_config(NetConfig& n) const {
        n.d = d_model; n.layers = layers; n.heads = heads; n.mlp = mlp; n.registers = registers;
        n.kind = -1;
        for (int k = 0; k < TOKEN_KIND_NB; ++k) if (token_kind == TOKEN_KIND_KEY[k]) n.kind = k;
        if (n.kind < 0) return false;
        std::stringstream ss(tokens_off);
        for (std::string k; std::getline(ss, k, ',');) {
            if (k.empty()) continue;
            const int t = token_from_key(k);
            if (t < 0) return false;
            n.tokens &= ~(1u << t);
        }
        return n.tokens != 0;
    }
private:
    template <class F>
    static bool num(const std::string& s, F&& f) {
        try { size_t p = 0; f(&p); return p == s.size() && !s.empty(); } catch (...) { return false; }
    }
};

inline double zero_lr(const ZeroConfig& c, double optimizer_seconds) {
    const double cycle = 60 * c.lr_cycle_minutes, warm = 60 * c.warmup_minutes;
    const double turn = std::floor(optimizer_seconds / cycle), elapsed = std::fmod(optimizer_seconds, cycle);
    const double peak = c.lr_min + (c.lr - c.lr_min) * std::max(0.25, std::pow(c.lr_cycle_decay, turn));
    if (warm > 0 && elapsed < warm) return c.lr_min + (peak - c.lr_min) * elapsed / warm;
    const double p = (elapsed - warm) / (cycle - warm);
    return c.lr_min + (peak - c.lr_min) * 0.5 * (1 + std::cos(3.141592653589793 * p));
}
inline float progress_target(uint16_t remaining, double tau) { return float(std::exp(-double(remaining) / tau)); }
inline bool known_result(const train::PackedSample& s) { return s.result >= -1 && s.result <= 1; }
inline bool known_progress(const train::PackedSample& s) { return known_result(s) && s.plies_to_end != UINT16_MAX; }

// ---------------------------------------------------------------- 자기대국 한 판
struct GameStats {
    int plies = 0, result = 0;  // result: 백 기준
    bool mate = false, from_random = false, completed = false, capped = false;
};
inline GameStats play_selfplay_game(Agent& agent, const ZeroConfig& c, uint64_t seed, std::vector<train::PackedSample>& out,
                                     int material_start = -1, const std::function<bool()>& stop = {}, bool retain_unlabelled = false) {
    util::Rng rng(seed);
    std::deque<StateInfo> st;
    Position pos;
    GameStats gs;
    gs.from_random = material_start < 0 ? rng.real01() < 0.5 : material_start != 0;
    if (!pretrain_start_position(rng, pos, st, gs.from_random, c.random_plies_min, c.random_plies_max)) return gs;
    const size_t first = out.size();
    while (gs.plies < c.max_plies) {
        if (stop && stop()) { out.resize(first); return gs; }
        train::PackedSample s = train::pack(pos);
        s.trap = pos.state()->repetition != 0;
        s.ply = uint16_t(gs.plies);
        out.push_back(s);
        const int i = agent.choose(pos, &rng, gs.plies < c.temp_plies ? c.temp : c.temp_late);
        if (i < 0) { out.resize(first); return gs; }
        const MoveScore m = agent.scores()[size_t(i)];
        st.emplace_back();
        pos.do_move(m.move, st.back());
        ++gs.plies;
        if (m.exact) {
            gs.mate = m.score > 0;
            gs.result = gs.mate ? (pos.side_to_move() == WHITE ? -1 : 1) : 0;
            gs.completed = true;
            break;
        }
    }
    if (!gs.completed) {
        // 수 제한은 실제 무승부가 아니다. WDL 및 진척도 정답으로 쓰지 않는다.
        gs.completed = gs.capped = true;
        if (!retain_unlabelled) out.resize(first);
        else for (size_t i = first; i < out.size(); ++i) { out[i].result = 2; out[i].plies_to_end = UINT16_MAX; }
        return gs;
    }
    for (size_t i = first; i < out.size(); ++i) {
        auto& s = out[i];
        s.result = int8_t(s.stm() == WHITE ? gs.result : -gs.result);
        s.plies_to_end = uint16_t(gs.plies - int(i - first));
    }
    return gs;
}

// ---------------------------------------------------------------- AdamW (한 줄 배열)
class ZeroAdam {
public:
    uint64_t t = 0;
    std::vector<float> m, v;
    void reset(size_t n) {
        t = 0;
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
    }
    void step(Net& net, const std::vector<float>& g, float gscale, double lr, double wd, const std::vector<uint8_t>& decay, int threads) {
        ++t;
        const float b1 = 0.9f, b2 = 0.999f;
        const float a = float(lr / (1 - std::pow(0.9, double(t)))), c2 = float(1 / (1 - std::pow(0.999, double(t)))), w1 = float(lr * wd);
        const size_t n = net.w.size();
        auto part = [&](size_t lo, size_t hi) {
            float *w = net.w.data(), *mm = m.data(), *vv = v.data();
            const float* gg = g.data();
            const uint8_t* dd = decay.data();
            for (size_t i = lo; i < hi; ++i) {
                const float x = gg[i] * gscale;
                mm[i] = b1 * mm[i] + (1 - b1) * x;
                vv[i] = b2 * vv[i] + (1 - b2) * x * x;
                w[i] -= a * mm[i] / (std::sqrt(vv[i] * c2) + 1e-8f) + w1 * float(dd[i]) * w[i];
            }
        };
        std::vector<std::thread> th;
        for (int k = 1; k < threads; ++k) th.emplace_back(part, n * size_t(k) / size_t(threads), n * size_t(k + 1) / size_t(threads));
        part(0, n / size_t(threads));
        for (std::thread& x : th) x.join();
        // LayerNorm 이득은 역전파에서 나누므로 0 에서 떨어뜨린다 (vit.h norm_back)
        const size_t d = size_t(net.cfg.d);
        auto guard = [&](size_t o) {
            for (size_t i = o; i < o + d; ++i) net.w[i] = std::max(net.w[i], 1e-2f);
        };
        guard(net.finLN);
        for (const Net::Layer& l : net.layer) { guard(l.ln1); guard(l.ln2); }
    }
};

// 가중치 감쇠 대상: 행렬만 (편향, LayerNorm, 토큰 편향 제외)
inline std::vector<uint8_t> decay_mask(const Net& n) {
    std::vector<uint8_t> k(n.w.size(), 1);
    const size_t d = size_t(n.cfg.d), m = size_t(n.cfg.mlp);
    auto off = [&](size_t o, size_t c) { std::fill_n(k.begin() + long(o), c, uint8_t(0)); };
    off(n.tokBias, size_t(slot_biases(n.cfg.kind)) * d);
    off(n.finLN, 2 * d);
    off(n.progressB, 3);
    if (n.cfg.registers) off(n.registerW, size_t(n.cfg.registers) * d);
    off(n.wdlB, 3);
    for (const Net::Layer& l : n.layer) { off(l.ln1, 2 * d); off(l.ln2, 2 * d); off(l.qkvB, 3 * d); off(l.outB, d); off(l.b1, m); off(l.b2, d); }
    return k;
}

// WDL 교차 엔트로피와 결과별 조건부 진척도 MSE. 알려진 정답만으로 각각 정규화한다.
class GradWorker {
public:
    int known = 0, correct = 0, distance_known = 0;
    double wdl_loss = 0, progress_loss = 0;

    double run(const Net& net, const std::vector<const train::PackedSample*>& batch, const std::vector<uint8_t>& flip, int threads,
               std::vector<float>& grad, double tau = 200, double wdl_weight = 1.0, double progress_weight = 1.0) {
        known = correct = distance_known = 0;
        wdl_loss = progress_loss = 0;
        for (const auto* sample : batch) {
            known += known_result(*sample);
            distance_known += known_progress(*sample);
        }
        const int B = int(batch.size()), T = std::max(1, std::min(threads, B));
        if (int(w_.size()) < T) w_.resize(size_t(T));
        std::vector<std::thread> th;
        auto job = [&](int k) {
            W& w = w_[size_t(k)];
            w.g.assign(net.w.size(), 0.0f);
            w.progress_loss = w.wdl_loss = 0;
            w.correct = 0;
            constexpr int CH = 32;
            w.f.resize(CH);
            for (int lo = B * k / T, hi = B * (k + 1) / T; lo < hi; lo += CH) {
                const int n = std::min(CH, hi - lo);
                const Features* p[CH];
                float probs[CH * 3], prog[CH * 3], dwdl[CH * 3] = {}, dprog[CH * 3] = {};
                for (int i = 0; i < n; ++i) {
                    extract(board_of(*batch[size_t(lo + i)]), w.f[size_t(i)], net.cfg.kind, net.cfg.tokens, flip[size_t(lo + i)] != 0);
                    p[i] = &w.f[size_t(i)];
                }
                w.pass.forward(net, p, n, nullptr, nullptr, nullptr, probs, prog);
                for (int i = 0; i < n; ++i) {
                    const auto& sample = *batch[size_t(lo + i)];
                    if (!known_result(sample)) continue;
                    const int label = 1 - sample.result;
                    w.wdl_loss += w.pass.wdl_nll(i, label);
                    const float* pp = probs + 3 * i;
                    w.correct += int(std::max_element(pp, pp + 3) - pp) == label;
                    for (int j = 0; j < 3; ++j)
                        dwdl[3 * i + j] = float(wdl_weight / known) * (pp[j] - float(j == label));
                    if (known_progress(sample)) {
                        const float e = prog[3 * i + label] - progress_target(sample.plies_to_end, tau);
                        w.progress_loss += double(e) * e;
                        dprog[3 * i + label] = float(2 * progress_weight / distance_known) * e;
                    }
                }
                w.pass.backward(net, p, nullptr, w.g.data(), dwdl, dprog);
            }
        };
        for (int k = 1; k < T; ++k) th.emplace_back(job, k);
        job(0);
        for (std::thread& t : th) t.join();
        progress_loss = w_[0].progress_loss; wdl_loss = w_[0].wdl_loss; correct = w_[0].correct;
        grad.swap(w_[0].g);
        for (int k = 1; k < T; ++k) {
            progress_loss += w_[size_t(k)].progress_loss;
            wdl_loss += w_[size_t(k)].wdl_loss;
            correct += w_[size_t(k)].correct;
            const float* s = w_[size_t(k)].g.data();
            for (size_t i = 0; i < grad.size(); ++i) grad[i] += s[i];
        }
        progress_loss /= std::max(1, distance_known);
        wdl_loss /= std::max(1, known);
        return wdl_weight * wdl_loss + progress_weight * progress_loss;
    }
private:
    struct W {
        Pass pass;
        std::vector<Features> f;
        std::vector<float> g;
        double progress_loss = 0, wdl_loss = 0;
        int correct = 0;
    };
    std::deque<W> w_;
};

// ---------------------------------------------------------------- 학습 실행: 전역 시간·단계별 optimizer 시간·재생 학습 잔량을 저장한다.
class ZeroRun {
public:
    explicit ZeroRun(std::string name) : dir_("runs/" + std::move(name)) {}
    ZeroConfig cfg;
    int gen = 0;
    std::shared_ptr<Net> net;

    std::string dir() const { return dir_; }
    std::string net_path() const { return dir_ + "/net.d4"; }
    std::string best_path() const { return dir_ + "/best.d4"; }
    bool pretraining_pending() const { return phase_ < 2; }
    int phase() const { return phase_; }
    uint64_t optimizer_steps() const { return adam_.t; }
    double optimizer_seconds() const { return opt_seconds_; }
    double phase_seconds(int p) const { return p < 2 ? phase_seconds_[size_t(p)] : self_seconds_; }

    bool create(const ZeroConfig& c, std::string* err) {
        if (util::file_exists(dir_ + "/state.bin")) { *err = "이미 있는 실행입니다: " + dir_; return false; }
        cfg = c;
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc)) return false;
        util::make_dirs(dir_ + "/nets");
        // 새 실행 당시의 퍼즐 원천도 상태와 함께 보존한다. 외부 TSV를 지정하면 동봉 자료 대신 사용한다.
        if (cfg.puzzle_pretrain_minutes > 0) {
            if (cfg.puzzle_import.empty() && util::file_exists("data/d4_tablebase.tsv"))
                cfg.puzzle_import = "data/d4_tablebase.tsv";
            if (!cfg.puzzle_import.empty() && cfg.puzzle_import != dir_ + "/puzzles.tsv") {
                std::vector<uint8_t> source;
                if (!util::read_file(cfg.puzzle_import, source) || source.empty()
                    || !util::atomic_save(dir_ + "/puzzle_source.tsv", source, false)) {
                    *err = "퍼즐 원천 파일 저장 실패: " + cfg.puzzle_import; return false;
                }
                cfg.puzzle_import = dir_ + "/puzzle_source.tsv";
            }
        }
        net = std::make_shared<Net>(nc);
        net->init(cfg.seed);
        adam_.reset(net->w.size());
        return cfg.save(dir_ + "/config.cfg") && save(err);
    }
    bool open(std::string* err) {
        std::vector<uint8_t> v;
        if (!cfg.load(dir_ + "/config.cfg") || !util::read_file(dir_ + "/state.bin", v) || v.size() < 8) {
            *err = "실행이 없거나 이전 구조입니다 (새 실행 이름 사용): " + dir_;
            return false;
        }
        util::BinReader tail(v.data() + v.size() - 4, 4);
        if (tail.u32() != util::crc32(v.data(), v.size() - 4)) { *err = "state.bin 이 손상되었습니다"; return false; }
        util::BinReader r(v);
        net = Net::read(r, err);
        if (!net) return false;
        char magic[4] = {};
        r.bytes(magic, 4);
        if (std::memcmp(magic, "ZRUN", 4) || r.u32() != 1) { *err = "이전 학습 상태 형식입니다"; return false; }
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc) || !(net->cfg == nc)) { *err = "설정과 저장된 망의 구조가 일치하지 않습니다"; return false; }
        gen = int(r.u32()); phase_ = int(r.u32());
        games_ = r.u64(); samples_ = r.u64(); capped_ = r.u64(); pending_steps_ = r.u64();
        seconds_ = double(r.u64()) / 1000000; opt_seconds_ = double(r.u64()) / 1000000;
        for (double& t : phase_seconds_) t = double(r.u64()) / 1000000;
        self_seconds_ = double(r.u64()) / 1000000;
        last_eval_self_ = double(r.u64()) / 1000000;
        last_keep_ = double(r.u64()) / 1000000;
        best_score_ = int(r.u32()) - 1; best_gen_ = int(r.u32());
        adam_.reset(net->w.size()); adam_.t = r.u64();
        r.f32_array(adam_.m.data(), adam_.m.size()); r.f32_array(adam_.v.data(), adam_.v.size());
        const uint64_t n = r.u64();
        if (!r.ok() || phase_ < 0 || phase_ > 2 || gen < 0 || best_score_ < -1 || best_score_ > 2 * cfg.eval_games
            || r.remaining() < 4 || n != (r.remaining() - 4) / train::PackedSample::BYTES
            || (r.remaining() - 4) % train::PackedSample::BYTES != 0 || (pending_steps_ && n == 0)) {
            *err = "state.bin 이 잘렸거나 상태 값이 잘못되었습니다"; return false;
        }
        buf_.clear();
        for (uint64_t i = 0; i < n; ++i) {
            uint8_t b[train::PackedSample::BYTES];
            r.bytes(b, sizeof(b));
            train::PackedSample s; s.read(b);
            if (!known_result(s) || !known_progress(s)) { *err = "재생 버퍼 정답 오류"; return false; }
            buf_.push_back(s);
        }
        if (best_score_ >= 0) {
            auto best = Net::load(best_path(), err);
            if (!best || !(best->cfg == net->cfg)) { *err = "최고 망 파일이 누락되었거나 구조가 다릅니다"; return false; }
        }
        return true;
    }
    bool save(std::string* err) const {
        util::BinWriter b;
        net->write(b);
        b.bytes("ZRUN", 4); b.u32(1);
        b.u32(uint32_t(gen)); b.u32(uint32_t(phase_));
        b.u64(games_); b.u64(samples_); b.u64(capped_); b.u64(pending_steps_);
        auto time = [&](double t) { b.u64(uint64_t(std::max(0.0, t) * 1000000)); };
        time(seconds_); time(opt_seconds_);
        for (double t : phase_seconds_) time(t);
        time(self_seconds_); time(last_eval_self_); time(last_keep_);
        b.u32(uint32_t(best_score_ + 1)); b.u32(uint32_t(best_gen_));
        b.u64(adam_.t); b.f32_array(adam_.m.data(), adam_.m.size()); b.f32_array(adam_.v.data(), adam_.v.size());
        b.u64(buf_.size());
        for (const train::PackedSample& s : buf_) {
            uint8_t o[train::PackedSample::BYTES]; s.write(o); b.bytes(o, sizeof(o));
        }
        b.u32(util::crc32(b.data()));
        // 평가 전에는 별도 파일로 현재 망을 제공하지만 최고로 검증되었다고 표시하지 않는다.
        if ((best_score_ < 0 && !net->save(best_path())) || !net->save(net_path()) || !util::atomic_save(dir_ + "/state.bin", b.data(), false)) {
            if (err) *err = "저장 실패: " + dir_;
            return false;
        }
        return true;
    }

    // maxSec 은 이번 호출의 추가 시간. 데이터 생성·평가도 전역 시간에 포함된다.
    // 시간이 다 되면 진행 중인 미완결 게임은 버리고, 완료한 optimizer step 과 남은 학습량을 저장한다.
    bool train(int threads, double maxSec, std::ostream& out, std::atomic<bool>* stop, std::string* err) {
        if (!std::isfinite(maxSec) || maxSec < 0) { *err = "학습 시간 오류"; return false; }
        if (maxSec == 0) maxSec = cfg.train_minutes * 60;
        util::Stopwatch total;
        const double sec0 = seconds_;
        auto elapsed = [&]() { return double(total.elapsed_us()) / 1000000; };
        auto expired = [&]() { return (stop && *stop) || elapsed() >= maxSec; };
        double lastSave = 0;
        auto checkpoint = [&](bool force) {
            seconds_ = sec0 + elapsed();
            if (!force && elapsed() - lastSave < 60 * cfg.save_minutes) return true;
            if (!save(err)) return false;
            lastSave = elapsed();
            return true;
        };
        const auto decay = decay_mask(*net);
        std::vector<float> grad;
        while (phase_ < 2 && !expired()) {
            const double target = 60 * (phase_ == 0 ? cfg.random_pretrain_minutes : cfg.puzzle_pretrain_minutes);
            if (phase_seconds_[size_t(phase_)] >= target) {
                ++phase_;
                if (!checkpoint(true)) return false;
                continue;
            }
            const PretrainKind kind = phase_ == 0 ? PretrainKind::RANDOM : PretrainKind::PUZZLE;
            const char* name = phase_ == 0 ? "random" : "puzzle";
            PretrainData data;
            const std::string path = dir_ + "/" + name + ".d4data";
            if (util::file_exists(path)) {
                if (!load_pretrain_data(path, kind, data, err)) return false;
            } else {
                PretrainConfig pc;
                pc.seed = cfg.seed ^ (phase_ == 0 ? 0xD04A1001ULL : 0xD04A1002ULL);
                pc.samples = phase_ == 0 ? cfg.random_samples : cfg.puzzle_samples;
                pc.validation = cfg.validation_samples;
                pc.max_plies = cfg.random_game_max_plies; pc.random_plies_min = cfg.random_plies_min; pc.random_plies_max = cfg.random_plies_max;
                pc.max_mate = cfg.pretrain_mate; pc.threads = threads; pc.puzzle_import = cfg.puzzle_import;
                if (!generate_pretrain_data(kind, pc, data, err, expired)) {
                    if (expired()) return checkpoint(true);
                    return false;
                }
                if (!save_pretrain_data(path, kind, data, err)) return false;
            }
            const uint64_t expected_seed = cfg.seed ^ (phase_ == 0 ? 0xD04A1001ULL : 0xD04A1002ULL);
            if (data.train.size() != size_t(phase_ == 0 ? cfg.random_samples : cfg.puzzle_samples)
                || data.validation.size() != size_t(cfg.validation_samples) || data.seed != expected_seed) {
                *err = "저장된 사전학습 자료 설정/시드 불일치"; return false;
            }
            out << "사전학습 " << name << ": " << data.train.size() << " 학습, " << data.validation.size() << " 검증, "
                << phase_seconds_[size_t(phase_)] / 60 << '/' << target / 60 << "분";
            if (phase_ == 0) out << ", 게임 " << data.games << ", 미확정 제외 " << data.capped;
            else out << ", 테이블/외부 퍼즐 " << data.imported << "개";
            out << "\n" << std::flush;
            double lastReport = phase_seconds_[size_t(phase_)];
            if (lastReport == 0 && !expired()) validation(data.validation, name, out, expired);
            while (!expired() && phase_seconds_[size_t(phase_)] < target) {
                const double before = opt_seconds_;
                if (!step(data.train, threads, decay, grad, err)) return false;
                phase_seconds_[size_t(phase_)] += opt_seconds_ - before;
                if (phase_seconds_[size_t(phase_)] - lastReport >= 300 || phase_seconds_[size_t(phase_)] >= target || expired()) {
                    log_pretrain(name, out);
                    if (!expired()) validation(data.validation, name, out, expired);
                    lastReport = phase_seconds_[size_t(phase_)];
                }
                if (!checkpoint(false)) return false;
            }
            if (phase_seconds_[size_t(phase_)] >= target) {
                ++phase_;
                out << name << " 사전학습 완료\n" << std::flush;
                if (!checkpoint(true)) return false;
            }
        }
        if (phase_ < 2 || expired()) return checkpoint(true);
        out << "자가 대국 학습 (시간 제한까지, 50% 표준+무작위 수 / 50% 무작위 기물)\n" << std::flush;
        const double self0 = self_seconds_, selfBegin = elapsed();
        auto self_time = [&]() { self_seconds_ = self0 + elapsed() - selfBegin; };
        while (!expired()) {
            if (!pending_steps_) {
                util::Stopwatch sw;
                std::vector<std::vector<train::PackedSample>> got(static_cast<size_t>(cfg.games_per_gen));
                std::vector<GameStats> stats(got.size());
                std::atomic<int> next{0};
                const std::shared_ptr<const Net> snap = net;
                auto play = [&]() {
                    Agent a(snap);
                    for (int i; !expired() && (i = next++) < cfg.games_per_gen;)
                        stats[size_t(i)] = play_selfplay_game(a, cfg, (cfg.seed * 1000003 + uint64_t(gen)) * 1000003 + uint64_t(i),
                                                            got[size_t(i)], int((games_ + uint64_t(i)) & 1), expired);
                };
                run_threads(threads, play);
                int w = 0, d = 0, l = 0, capped = 0, n = 0, material = 0;
                size_t fresh = 0; double plies = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const auto& g = stats[i];
                    if (!g.completed) continue;
                    ++n; material += g.from_random; plies += g.plies;
                    if (g.capped) ++capped; else (g.result > 0 ? w : g.result < 0 ? l : d)++;
                    for (const auto& s : got[i]) buf_.push_back(s);
                    fresh += got[i].size();
                }
                while (buf_.size() > size_t(cfg.buffer)) buf_.pop_front();
                if (n == 0) {
                    if (expired()) break;
                    ++gen;  // 불가능한 배치가 같은 시드에서 반복되지 않게 한다.
                    continue;
                }
                ++gen; games_ += uint64_t(n); samples_ += fresh; capped_ += uint64_t(capped);
                if (fresh) pending_steps_ = std::max<uint64_t>(1, uint64_t(double(fresh) * cfg.reuse / cfg.batch));
                self_time();
                std::ostringstream row;
                row << gen << ',' << games_ << ',' << samples_ << ',' << self_seconds_ << ',' << double(sw.elapsed_us()) / 1000000
                    << ',' << w << ',' << d << ',' << l << ',' << capped << ',' << material << ',' << n << ',' << plies / n << ',' << buf_.size() << ',' << pending_steps_;
                append("log.csv", "gen,games,samples,self_sec,play_sec,white_win,draw,black_win,capped,random_material,games_in_batch,avg_plies,buffer,pending_steps", row.str());
                out << "자가대국 " << gen << ": 백승 " << w << " 무 " << d << " 흑승 " << l << " 미확정 " << capped
                    << ", 정답 " << fresh << ", 남은 학습 " << pending_steps_ << " step\n" << std::flush;
            }
            double ce = 0, mse = 0; uint64_t known = 0, distance = 0, correct = 0, steps = 0;
            while (pending_steps_ && !expired()) {
                if (!step(buf_, threads, decay, grad, err)) return false;
                --pending_steps_; ++steps;
                ce += gw_.wdl_loss * gw_.known; mse += gw_.progress_loss * gw_.distance_known;
                known += gw_.known; distance += gw_.distance_known; correct += gw_.correct;
                self_time();
                if (!checkpoint(false)) return false;
            }
            if (steps) {
                std::ostringstream row;
                row << gen << ',' << adam_.t << ',' << opt_seconds_ << ',' << known << ',' << distance << ','
                    << ce / std::max<uint64_t>(1, known) << ',' << mse / std::max<uint64_t>(1, distance) << ',' << double(correct) / std::max<uint64_t>(1, known)
                    << ',' << zero_lr(cfg, opt_seconds_);
                append("wdl.csv", "gen,optimizer_step,optimizer_sec,known_wdl,known_progress,wdl_ce,progress_mse,wdl_accuracy,next_lr", row.str());
            }
            self_time();
            if (!expired() && !pending_steps_ && steps && cfg.eval_minutes > 0 &&
                (best_score_ < 0 || self_seconds_ - last_eval_self_ >= 60 * cfg.eval_minutes)) {
                if (!evaluate(threads, out, expired, err)) return false;
                self_time();
                if (!expired()) last_eval_self_ = self_seconds_;
                if (!checkpoint(true)) return false;
            }
            if (!expired() && cfg.keep_minutes > 0 && self_seconds_ - last_keep_ >= 60 * cfg.keep_minutes) {
                char f[80];
                std::snprintf(f, sizeof(f), "/nets/step_%012llu.d4", static_cast<unsigned long long>(adam_.t));
                if (!net->save(dir_ + f)) { *err = "중간 망 저장 실패"; return false; }
                last_keep_ = self_seconds_;
            }
            if (!checkpoint(false)) return false;
        }
        self_time();
        return checkpoint(true);
    }

    void status(std::ostream& out) const {
        static const char* names[] = {"random", "puzzle", "selfplay"};
        out << dir_ << ": 단계 " << names[phase_] << ", 세대 " << gen << ", 게임 " << games_ << " (미확정 " << capped_
            << "), 포지션 " << samples_ << ", 버퍼 " << buf_.size() << ", 학습 시간 " << std::fixed << std::setprecision(2) << seconds_ / 3600 << "시간\n"
            << "  사전학습 random " << phase_seconds_[0] / 60 << '/' << cfg.random_pretrain_minutes << "분, puzzle "
            << phase_seconds_[1] / 60 << '/' << cfg.puzzle_pretrain_minutes << "분, selfplay " << self_seconds_ / 60 << "분\n"
            << "  망 d" << net->cfg.d << " 층 " << net->cfg.layers << " 머리 " << net->cfg.heads << " mlp " << net->cfg.mlp
            << ", 매개변수 " << net->w.size() << "개, 토큰 " << TOKEN_KIND_KEY[net->cfg.kind] << ", 레지스터 " << net->cfg.registers << "\n"
            << "  optimizer step " << adam_.t << ", optimizer " << opt_seconds_ / 60 << "분, 다음 lr " << std::setprecision(8) << zero_lr(cfg, opt_seconds_)
            << ", 남은 재생 step " << pending_steps_ << "\n  최고: ";
        if (best_score_ >= 0) out << "세대 " << best_gen_ << ", 고정 HCE@d1 점수율 " << std::setprecision(2) << 50.0 * best_score_ / cfg.eval_games << '%';
        else out << "미평가 (최신 망 사본)";
        out << "\n";
    }

private:
    template <class F>
    static void run_threads(int n, F& f) {
        std::vector<std::thread> th;
        for (int i = 1; i < n; ++i) th.emplace_back([&f]() { f(); });
        f();
        for (auto& t : th) t.join();
    }
    void append(const char* file, const char* header, const std::string& row) const {
        const std::string p = dir_ + "/" + file;
        const bool fresh = !util::file_exists(p);
        std::ofstream o(p, std::ios::app);
        if (fresh) o << header << "\n";
        o << row << "\n";
    }
    template <class Container>
    bool step(const Container& data, int threads, const std::vector<uint8_t>& decay, std::vector<float>& grad, std::string* err) {
        util::Stopwatch sw;
        util::Rng rng(cfg.seed ^ (0x5EED0000ULL + adam_.t * 7919));
        std::vector<const train::PackedSample*> b(static_cast<size_t>(cfg.batch));
        std::vector<uint8_t> flip(b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = &data[rng.uniform(data.size())];
            flip[i] = cfg.mirror && !b[i]->castling() && (rng.next() & 1);
        }
        const double loss = gw_.run(*net, b, flip, threads, grad, cfg.progress_tau, cfg.wdl_weight, cfg.progress_weight);
        double g2 = 0;
        for (float g : grad) g2 += double(g) * g;
        const double norm = std::sqrt(g2);
        if (!std::isfinite(norm) || !std::isfinite(loss)) { *err = "기울기가 발산했습니다"; return false; }
        adam_.step(*net, grad, float(norm > 1 ? 1 / norm : 1), zero_lr(cfg, opt_seconds_), cfg.wd, decay, threads);
        opt_seconds_ += std::max(1e-6, double(sw.elapsed_us()) / 1000000);
        return true;
    }
    void log_pretrain(const char* name, std::ostream& out) const {
        std::ostringstream row;
        row << name << ',' << adam_.t << ',' << opt_seconds_ << ',' << phase_seconds_[size_t(phase_)] << ',' << gw_.known << ',' << gw_.distance_known
            << ',' << gw_.wdl_loss << ',' << gw_.progress_loss << ',' << double(gw_.correct) / std::max(1, gw_.known) << ',' << zero_lr(cfg, opt_seconds_);
        append("pretrain.csv", "phase,step,optimizer_sec,phase_sec,known_wdl,known_progress,wdl_ce,progress_mse,wdl_accuracy,next_lr", row.str());
        out << name << " 사전학습 step " << adam_.t << ", WDL CE " << gw_.wdl_loss << ", 진척도 MSE " << gw_.progress_loss << "\n" << std::flush;
    }
    void validation(const std::vector<train::PackedSample>& data, const char* name, std::ostream& out, const std::function<bool()>& stop) const {
        double mse = 0, ce = 0;
        int correct = 0, known = 0, dist = 0;
        Pass pass;
        constexpr int CH = 32;
        std::vector<Features> f(CH);
        for (size_t lo = 0; lo < data.size(); lo += CH) {
            if (stop && stop()) return;  // 부분 검증은 전체 검증으로 기록하지 않는다.
            const int n = int(std::min<size_t>(CH, data.size() - lo));
            const Features* p[CH];
            float probs[CH * 3], prog[CH * 3];
            for (int i = 0; i < n; ++i) {
                extract(board_of(data[lo + size_t(i)]), f[size_t(i)], net->cfg.kind, net->cfg.tokens);
                p[i] = &f[size_t(i)];
            }
            pass.forward(*net, p, n, nullptr, nullptr, nullptr, probs, prog);
            for (int i = 0; i < n; ++i) {
                const auto& x = data[lo + size_t(i)];
                if (!known_result(x)) continue;
                ++known;
                const int label = 1 - x.result;
                ce += pass.wdl_nll(i, label);
                const float* pp = probs + 3 * i;
                correct += int(std::max_element(pp, pp + 3) - pp) == label;
                if (known_progress(x)) {
                    ++dist;
                    const double e = prog[3 * i + label] - progress_target(x.plies_to_end, cfg.progress_tau);
                    mse += e * e;
                }
            }
        }
        std::ostringstream row;
        row << name << ',' << adam_.t << ',' << known << ',' << dist << ',' << ce / std::max(1, known) << ','
            << mse / std::max(1, dist) << ',' << double(correct) / std::max(1, known);
        append("validation.csv", "phase,step,known_wdl,known_progress,wdl_ce,progress_mse,wdl_accuracy", row.str());
        out << "  " << name << " 검증: WDL CE " << ce / std::max(1, known) << ", 진척도 MSE " << mse / std::max(1, dist)
            << ", 정확도 " << double(correct) / std::max(1, known) << "\n" << std::flush;
    }
    // 학습 정답은 사용하지 않고 동일한 고정 상대·오프닝과 색 반전 짝 대국으로 최고 모델을 선택한다.
    bool evaluate(int threads, std::ostream& out, const std::function<bool()>& stop, std::string* err) {
        ZeroMatchConfig m;
        std::string e;
        m.a.kind = PlayerSpec::ZERO; m.a.net = net;
        if (!parse_player("hce@d1", m.b, &e)) { *err = e; return false; }
        m.games = cfg.eval_games; m.conc = threads; m.seed = 777;
        const game::SprtState s = run_zero_match(m, {}, stop);
        if (s.games() != cfg.eval_games) return true; // 시간 제한에 잘린 평가는 최고 선정에 사용하지 않는다.
        const int score = 2 * s.w + s.d;
        const bool best = score > best_score_;
        if (best) {
            if (!net->save(best_path())) { *err = "최고 망 저장 실패"; return false; }
            best_score_ = score; best_gen_ = gen;
        }
        std::ostringstream row;
        row << gen << ",hce@d1," << s.w << ',' << s.d << ',' << s.l << ',' << best;
        append("eval.csv", "gen,opponent,win,draw,loss,best", row.str());
        out << "  평가 대 HCE@d1: +" << s.w << " =" << s.d << " -" << s.l << (best ? " (최고 갱신)" : "") << "\n" << std::flush;
        return true;
    }

    std::string dir_;
    int phase_ = 0, best_score_ = -1, best_gen_ = 0;
    uint64_t games_ = 0, samples_ = 0, capped_ = 0, pending_steps_ = 0;
    double seconds_ = 0, opt_seconds_ = 0, self_seconds_ = 0, last_eval_self_ = 0, last_keep_ = 0;
    std::array<double, 2> phase_seconds_{};
    ZeroAdam adam_;
    std::deque<train::PackedSample> buf_;
    GradWorker gw_;
};

}  // namespace dolus::zero
