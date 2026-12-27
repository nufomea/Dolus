// ======================================================================
// Dolus TAE — src/zero/trainer.h
// 책임: 평가 자기대국 → 고정 평가망의 탐색 퍼즐 학습 → 고정 탐색망의 평가 교정.
// 단계 길이·스케줄은 optimizer step, 실행 종료·저장은 벽시계 시간으로 관리한다.
// 규칙 증명과 실제 종국만 목표로 사용하며 두 optimizer와 현재 단계·데이터를 저장한다.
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
#include "puzzle_policy.h"
#include "policy.h"
#include "../game/random_pos.h"
#include "../util/kvconfig.h"
#include "../util/timer.h"

namespace dolus::zero {

struct ZeroConfig {
    // 망
    int eval_hidden1 = 256, eval_hidden2 = 128;
    std::string tokens_off;
    // 자기대국: 게임 수는 한 번의 수집 묶음일 뿐 종료 조건이 아니다.
    int games_per_gen = 128, max_plies = 300, random_plies_min = 2, random_plies_max = 10;
    double temp = 0.03;
    int search_nodes = 128, search_depth = 16, search_time_ms = 0;
    int selfplay_steps = 2000, search_steps = 500, correction_steps = 1000, search_batch = 8;
    double search_lr = 3e-4;
    bool mcts_cache = true;
    double mcts_lambda = 0.05, mcts_cpuct = 1.5, mcts_kappa = 0.1, mcts_gap = 0.1;
    // 종국 거리: max(0, 1-remaining_plies/100), 종국은 1.
    double wdl_weight = 1.0, progress_weight = 1.0, policy_weight = 1.0;
    // 시간은 분 단위. train 호출마다 train_minutes 만큼 추가로 수행한다.
    double train_minutes = 900;
    int puzzle_samples = 16384, validation_samples = 192;
    int pretrain_mate = 2, puzzle_policy_nodes = 8000;
    std::string puzzle_import;
    // 옵티마이저 step 기준 순환 학습률
    int batch = 256, buffer = 300000;
    double reuse = 3, lr = 5e-4, lr_min = 5e-5, wd = 0.01;
    int warmup_steps = 500, lr_cycle_steps = 12000;
    double lr_cycle_decay = 0.9;
    bool mirror = true;
    // 시간 기반 평가, 저장. gen 은 기록용 카운터만.
    double eval_minutes = 30, save_minutes = 5, keep_minutes = 60;
    int eval_games = 100;
    uint64_t seed = 1;

    template <class F>
    void each(F&& f) {
        f("eval_hidden1", eval_hidden1); f("eval_hidden2", eval_hidden2); f("tokens_off", tokens_off);
        f("games_per_gen", games_per_gen); f("max_plies", max_plies); f("random_plies_min", random_plies_min); f("random_plies_max", random_plies_max);
        f("temp", temp); f("search_nodes", search_nodes); f("search_depth", search_depth); f("search_time_ms", search_time_ms);
        f("selfplay_steps", selfplay_steps); f("search_steps", search_steps); f("correction_steps", correction_steps); f("search_batch", search_batch); f("search_lr", search_lr); f("mcts_cache", mcts_cache); f("mcts_lambda", mcts_lambda);
        f("mcts_cpuct", mcts_cpuct); f("mcts_kappa", mcts_kappa); f("mcts_gap", mcts_gap);
        f("wdl_weight", wdl_weight); f("progress_weight", progress_weight); f("policy_weight", policy_weight);
        f("train_minutes", train_minutes);
        f("puzzle_samples", puzzle_samples); f("validation_samples", validation_samples);
        f("puzzle_policy_nodes", puzzle_policy_nodes); f("pretrain_mate", pretrain_mate); f("puzzle_import", puzzle_import);
        f("batch", batch); f("buffer", buffer); f("reuse", reuse); f("lr", lr); f("lr_min", lr_min); f("wd", wd);
        f("warmup_steps", warmup_steps); f("lr_cycle_steps", lr_cycle_steps); f("lr_cycle_decay", lr_cycle_decay);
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
        return k=="eval_hidden1"||k=="eval_hidden2"||k=="tokens_off"||k=="seed"||k=="puzzle_import"
            ||k=="puzzle_samples"||k=="validation_samples"||k=="pretrain_mate"||k=="puzzle_policy_nodes"
            ||k=="selfplay_steps"||k=="search_steps"||k=="correction_steps"||k=="search_batch"
            ||k=="eval_games"||k=="buffer"||k=="warmup_steps"||k=="lr_cycle_steps";
    }
    bool set(const std::string& key, const std::string& val) {
        bool ok = false;
        each([&](const char* k, auto& v) { if (key == k) ok = parse(val, v); });
        return ok;
    }
    bool load(const std::string& path) {
        util::KvConfig kv;
        if (!kv.load(path) || !kv.has("eval_hidden1") || !kv.has("selfplay_steps") || !kv.has("search_nodes")) return false;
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
        return kv.save(path, "Dolus TAE 교차 학습 설정 (docs/DOLUS4.md)");
    }
    bool valid(std::string* why) const {
        auto bad = [&](const char* m) { if (why) *why = m; return false; };
        NetConfig n;
        if (!net_config(n) || !n.valid()) return bad("망 구조 값 오류");
        if (games_per_gen < 1 || games_per_gen > 100000 || max_plies < 1 || max_plies > 60000
            || random_plies_min < 0 || random_plies_max < random_plies_min || random_plies_max > 500 || !search_config().valid() || search_nodes > 100000 || selfplay_steps < 1 || search_steps < 1 || correction_steps < 1 || search_batch < 1 || search_batch > 256
            || !std::isfinite(temp) || temp < 0 || !std::isfinite(mcts_lambda) || mcts_lambda < 0 || mcts_lambda > 1
            || !std::isfinite(mcts_cpuct) || mcts_cpuct <= 0 || !std::isfinite(mcts_kappa) || mcts_kappa < 0
            || !std::isfinite(mcts_gap) || mcts_gap < 0 || mcts_gap > 2) return bad("자기대국 값 오류");
        for (double x : {wdl_weight, progress_weight, policy_weight, train_minutes, reuse, lr, search_lr,
                        lr_min, wd, lr_cycle_decay, eval_minutes, save_minutes, keep_minutes})
            if (!std::isfinite(x) || x < 0) return bad("유한한 0 이상의 설정이 필요합니다");
        if (search_lr <= 0 || wdl_weight <= 0 || progress_weight <= 0 || policy_weight <= 0 || train_minutes <= 0 || batch < 1 || buffer < batch || reuse <= 0
            || lr <= 0 || lr_min <= 0 || lr_min > lr || lr_cycle_steps <= 0 || warmup_steps < 0 || warmup_steps >= lr_cycle_steps
            || lr_cycle_decay <= 0 || lr_cycle_decay > 1 || save_minutes <= 0 || eval_games < 2 || eval_games % 2)
            return bad("학습/시간/평가 설정 오류");
        if (puzzle_samples < 3 || puzzle_samples > 100000
            || validation_samples < 3 || validation_samples > 10000 || puzzle_policy_nodes < 1 || puzzle_policy_nodes > 2000000
            || pretrain_mate < 1 || pretrain_mate > 3) return bad("사전학습 자료 설정 오류");
        return true;
    }
    bool net_config(NetConfig& n) const {
        n.d=eval_hidden1; n.mlp=eval_hidden2; n.tokens=FEATURE_MASK; n.kind=TK_PIECE;
        std::stringstream ss(tokens_off);
        for (std::string k; std::getline(ss, k, ',');) {
            if (k.empty()) continue;
            const int t = token_from_key(k);
            if (t < 0) return false;
            n.tokens &= ~(1u << t);
        }
        return n.tokens != 0;
    }
    SearchConfig search_config() const {
        SearchConfig sc;
        sc.nodes=search_nodes; sc.depth=search_depth; sc.time_ms=search_time_ms;
        sc.lambda = mcts_lambda; sc.cpuct = mcts_cpuct; sc.kappa = mcts_kappa; sc.score_gap = mcts_gap;
        sc.temperature = temp; sc.use_cache = mcts_cache;
        return sc;
    }
private:
    template <class F>
    static bool num(const std::string& s, F&& f) {
        try { size_t p = 0; f(&p); return p == s.size() && !s.empty(); } catch (...) { return false; }
    }
};

inline double zero_lr(const ZeroConfig& c, double optimizer_step) {
    const double cycle = c.lr_cycle_steps, warm = c.warmup_steps;
    const double turn = std::floor(optimizer_step / cycle), elapsed = std::fmod(optimizer_step, cycle);
    const double peak = c.lr_min + (c.lr - c.lr_min) * std::max(0.25, std::pow(c.lr_cycle_decay, turn));
    if (warm > 0 && elapsed < warm) return c.lr_min + (peak - c.lr_min) * elapsed / warm;
    const double p = (elapsed - warm) / (cycle - warm);
    return c.lr_min + (peak - c.lr_min) * 0.5 * (1 + std::cos(3.141592653589793 * p));
}
inline float progress_target(uint16_t remaining) { return std::max(0.f, 1.f-float(remaining)/100.f); }
inline bool known_result(const train::PackedSample& s) { return s.result >= -1 && s.result <= 1; }
inline bool known_progress(const train::PackedSample& s) { return known_result(s) && s.plies_to_end != UINT16_MAX; }

// ---------------------------------------------------------------- 희소 정책 정답과 자기대국 한 판
struct ZeroSample {
    train::PackedSample sample;
    PolicyTarget policy;
};

// 정답의 원래 보드에서 합법수 목록을 만들고, 좌우 반전은 수와 특징에 같이 적용한다.
// 반복 상태는 합법수 집합에 영향을 주지 않는다. 캐슬링 권리가 있으면 반전하지 않는다.
inline bool sample_legal_moves(const train::PackedSample& s, bool flip, std::vector<Move>& moves) {
    moves.clear();
    Position pos; StateInfo si;
    if (!train::unpack(s, pos, si)) return false;
    for (const ExtMove& e : MoveList<LEGAL>(pos)) moves.push_back(flip ? mirror_move(e.move) : e.move);
    return true;
}

inline bool valid_policy(const train::PackedSample& s, const PolicyTarget& target) {
    if (target.empty()) return true; // 증명/정답이 없으면 Policy 손실만 마스킹한다.
    if (target.size() > MAX_MOVES) return false;
    std::vector<Move> legal;
    if (!sample_legal_moves(s, false, legal)) return false;
    double sum = 0;
    for (const auto& [m, p] : target) {
        const auto it = std::find(legal.begin(), legal.end(), m);
        if (it == legal.end() || policy_index(m) < 0 || !std::isfinite(p) || p <= 0 || p > 1) return false;
        legal.erase(it);  // 중복된 수는 거부한다.
        sum += p;
    }
    return std::abs(sum - 1) < 1e-4;
}
inline void write_policy(util::BinWriter& b, const PolicyTarget& target) {
    b.u16(uint16_t(target.size()));
    for (const auto& [m, p] : target) { b.u16(uint16_t(m)); b.f32(p); }
}
inline bool read_policy(util::BinReader& r, const train::PackedSample& s, PolicyTarget& target) {
    const unsigned n = r.u16();
    if (!r.ok() || n > MAX_MOVES || r.remaining() < 6 * size_t(n)) return false;
    target.resize(n);
    for (auto& [m, p] : target) { m = Move(r.u16()); p = r.f32(); }
    return r.ok() && valid_policy(s, target);
}

struct GameStats {
    int plies = 0, result = 0;  // result: 백 기준
    bool mate = false, from_random = false, completed = false, capped = false;
};
inline GameStats play_selfplay_game(Agent& agent, const ZeroConfig& c, uint64_t seed, std::vector<ZeroSample>& out,
                                     int material_start = -1, const std::function<bool()>& stop = {}, bool retain_unlabelled = false) {
    util::Rng rng(seed);
    std::deque<StateInfo> st;
    Position pos;
    GameStats gs;
    gs.from_random = material_start < 0 ? rng.real01() < 0.6 : material_start != 0;
    if (!pretrain_start_position(rng, pos, st, gs.from_random, c.random_plies_min, c.random_plies_max)) return gs;
    const size_t first = out.size();
    agent.new_game();
    while (gs.plies < c.max_plies) {
        if (stop && stop()) { out.resize(first); return gs; }
        train::PackedSample s = train::pack(pos);
        s.trap = pos.state()->repetition != 0;
        s.ply = uint16_t(gs.plies);
        const int i = agent.choose(pos, &rng, c.temp, nullptr, stop);
        if (i < 0 || (stop && stop())) { out.resize(first); return gs; }
        PolicyTarget target = agent.policy_target();
        target.erase(std::remove_if(target.begin(), target.end(), [](const auto& p) { return p.second == 0; }), target.end());
        if (target.empty() || !valid_policy(s, target)) { out.resize(first); return gs; }
        out.push_back({s, std::move(target)});
        const Move move = agent.scores()[size_t(i)].move;
        st.emplace_back();
        pos.do_move(move, st.back());
        ++gs.plies;
        // 탐색으로 승패가 증명되어도 실제 종국 전에는 대국을 계속한다.
        float score = 0;
        if (terminal_after(pos, score)) {
            gs.mate = score > 0;
            gs.result = gs.mate ? (pos.side_to_move() == WHITE ? -1 : 1) : 0;
            gs.completed = true;
            break;
        }
    }
    if (!gs.completed) {
        // 수 제한·시간 제한은 실제 무승부가 아니다. 지도 자료는 완결 대국만 사용한다.
        gs.completed = gs.capped = true;
        if (!retain_unlabelled) out.resize(first);
        else for (size_t i = first; i < out.size(); ++i) { out[i].sample.result = 2; out[i].sample.plies_to_end = UINT16_MAX; }
        return gs;
    }
    for (size_t i = first; i < out.size(); ++i) {
        auto& s = out[i].sample;
        s.result = int8_t(s.stm() == WHITE ? gs.result : -gs.result);
        s.plies_to_end = uint16_t(gs.plies - int(i - first));
    }
    return gs;
}

// 해석/통계의 기존 API. 통계는 잘린 포지션도 사용할 수 있지만 학습 버퍼에는 넣지 않는다.
inline GameStats play_selfplay_game(Agent& agent, const ZeroConfig& c, uint64_t seed, std::vector<train::PackedSample>& out,
                                     int material_start = -1, const std::function<bool()>& stop = {}, bool retain_unlabelled = false) {
    std::vector<ZeroSample> rows;
    const auto result = play_selfplay_game(agent, c, seed, rows, material_start, stop, retain_unlabelled);
    for (auto& row : rows) out.push_back(row.sample);
    return result;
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
    template<class Model> void step(Model& net, const std::vector<float>& g, float gscale, double lr, double wd, const std::vector<uint8_t>& decay, int threads) {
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

    }
};

// 가중치 감쇠 대상: 행렬만 (편향, RMSNorm, 토큰 편향 제외)
inline std::vector<uint8_t> decay_mask(const Net& n) {
    std::vector<uint8_t> k(n.w.size(), 1);
    auto off = [&](size_t o,size_t count){std::fill_n(k.begin()+long(o),count,uint8_t(0));};
    off(n.accB,n.cfg.d);off(n.hiddenB,n.cfg.mlp);off(n.wdlB,3);off(n.progressB,1);off(n.policyB,POLICY_CHANNELS);off(n.moveB,POLICY_NB);
    return k;
}

// 희소 정책 정답을 반전된 합법수 목록과 같은 순서로 맞춘다.
inline bool dense_policy(const ZeroSample& row, bool flip, std::vector<Move>& legal, std::vector<float>& target) {
    legal.clear(); target.clear();
    if (row.policy.empty()) return true;
    if (!sample_legal_moves(row.sample, flip, legal)) return false;
    target.assign(legal.size(), 0.f);
    double sum = 0.0;
    for (const auto& [m, p] : row.policy) {
        const auto it = std::find(legal.begin(), legal.end(), flip ? mirror_move(m) : m);
        if (it == legal.end() || !std::isfinite(p) || p <= 0 || p > 1 || target[size_t(it - legal.begin())] != 0) return false;
        target[size_t(it - legal.begin())] = p;
        sum += p;
    }
    return std::abs(sum - 1.0) < 1e-4;
}

// WDL·합법수 Policy 교차 엔트로피 및 결과별 조건부 진척도 MSE.
// 각 손실은 정답이 알려진 자료 수로 독립적으로 정규화한다.
class GradWorker {
public:
    int known = 0, correct = 0, distance_known = 0, policy_known = 0;
    double wdl_loss = 0, progress_loss = 0, policy_loss = 0;

    // 기존 WDL·진척도 마스킹 테스트에서는 Policy 없이 손실을 검사한다.
    double run(const Net& net, const std::vector<const train::PackedSample*>& batch, const std::vector<uint8_t>& flip, int threads,
               std::vector<float>& grad, double wdl_weight = 1.0, double progress_weight = 1.0) {
        std::vector<ZeroSample> rows;
        rows.reserve(batch.size());
        for (const auto* sample : batch) rows.push_back({*sample, {}});
        std::vector<const ZeroSample*> ptr;
        for (const auto& row : rows) ptr.push_back(&row);
        return run(net, ptr, flip, threads, grad, wdl_weight, progress_weight);
    }
    double run(const Net& net, const std::vector<const ZeroSample*>& batch, const std::vector<uint8_t>& flip, int threads,
               std::vector<float>& grad, double wdl_weight = 1.0, double progress_weight = 1.0, double policy_weight = 1.0) {
        known = correct = distance_known = policy_known = 0;
        policy_loss = wdl_loss = progress_loss = 0;
        for (const auto* row : batch) {
            known += known_result(row->sample);
            distance_known += known_progress(row->sample);
            policy_known += !row->policy.empty();
        }
        const int B = int(batch.size()), T = std::max(1, std::min(threads, B));
        if (!B) { grad.assign(net.w.size(), 0.0f); return 0.0; }
        if (int(w_.size()) < T) w_.resize(size_t(T));
        std::vector<std::thread> th;
        auto job = [&](int k) {
            W& w = w_[size_t(k)];
            w.g.assign(net.w.size(), 0.0f);
            w.progress_loss = w.wdl_loss = w.policy_loss = 0;
            w.correct = 0;
            w.valid = true;
            constexpr int CH = 32;
            w.f.resize(CH);
            for (int lo = B * k / T, hi = B * (k + 1) / T; lo < hi; lo += CH) {
                const int n = std::min(CH, hi - lo);
                const Features* p[CH];
                std::vector<Move> legal[CH];
                std::vector<float> dpol[CH];
                float probs[CH * 3], prog[CH * 3], dwdl[CH * 3] = {}, dprog[CH * 3] = {};
                for (int i = 0; i < n; ++i) {
                    const auto& row = *batch[size_t(lo + i)];
                    const bool mirrored = flip[size_t(lo + i)] != 0;
                    extract(board_of(row.sample), w.f[size_t(i)], net.cfg.kind, net.cfg.tokens, mirrored);
                    p[i] = &w.f[size_t(i)];
                    if (!dense_policy(row, mirrored, legal[i], dpol[i])) { w.valid = false; return; }
                }
                w.pass.forward(net, p, n, nullptr, nullptr, nullptr, probs, prog, legal);
                for (int i = 0; i < n; ++i) {
                    const auto& sample = batch[size_t(lo + i)]->sample;
                    if (!dpol[i].empty()) {
                        const auto& pp = w.pass.policy_prob(i);
                        if (pp.size() != dpol[i].size()) { w.valid = false; return; }
                        for (size_t j = 0; j < pp.size(); ++j) {
                            const float target = dpol[i][j];
                            if (target > 0) w.policy_loss += target * w.pass.policy_nll(i, int(j));
                            dpol[i][j] = float(policy_weight / policy_known) * (pp[j] - target);
                        }
                    }
                    if (!known_result(sample)) continue;
                    const int label = 1 - sample.result;
                    w.wdl_loss += w.pass.wdl_nll(i, label);
                    const float* pp = probs + 3 * i;
                    w.correct += int(std::max_element(pp, pp + 3) - pp) == label;
                    for (int j = 0; j < 3; ++j)
                        dwdl[3 * i + j] = float(wdl_weight / known) * (pp[j] - float(j == label));
                    if (known_progress(sample)) {
                        const float e = prog[3 * i + label] - progress_target(sample.plies_to_end);
                        w.progress_loss += double(e) * e;
                        dprog[3 * i + label] = float(2 * progress_weight / distance_known) * e;
                    }
                }
                w.pass.backward(net, p, nullptr, w.g.data(), dwdl, dprog, dpol);
            }
        };
        for (int k = 1; k < T; ++k) th.emplace_back(job, k);
        job(0);
        for (std::thread& t : th) t.join();
        for (int k = 0; k < T; ++k) if (!w_[size_t(k)].valid) return std::numeric_limits<double>::quiet_NaN();
        progress_loss = w_[0].progress_loss; wdl_loss = w_[0].wdl_loss; policy_loss = w_[0].policy_loss; correct = w_[0].correct;
        grad.swap(w_[0].g);
        for (int k = 1; k < T; ++k) {
            progress_loss += w_[size_t(k)].progress_loss;
            wdl_loss += w_[size_t(k)].wdl_loss;
            policy_loss += w_[size_t(k)].policy_loss;
            correct += w_[size_t(k)].correct;
            const float* s = w_[size_t(k)].g.data();
            for (size_t i = 0; i < grad.size(); ++i) grad[i] += s[i];
        }
        progress_loss /= std::max(1, distance_known);
        wdl_loss /= std::max(1, known);
        policy_loss /= std::max(1, policy_known);
        return wdl_weight * wdl_loss + progress_weight * progress_loss + policy_weight * policy_loss;
    }
private:
    struct W {
        Pass pass;
        std::vector<Features> f;
        std::vector<float> g;
        double progress_loss = 0, wdl_loss = 0, policy_loss = 0;
        int correct = 0;
        bool valid = true;
    };
    std::deque<W> w_;
};

// 퍼즐 정책 정답 생성은 optimizer 반복마다 재증명하지 않는다. 데이터 파일 CRC와
// 노드 예산에 결합된 별도 CRC 캐시를 사용하고, 각 청크까지 완료한 접두부를 저장한다.
// 취소된 청크는 버려 미증명(정답 없음)과 취소를 구별한다.
inline bool prepare_puzzle_policy(const std::string& data_path, const std::string& cache_path, const PretrainData& data,
                                  int budget, int threads, const std::function<bool()>& stop,
                                  std::vector<ZeroSample>& train_rows, std::vector<ZeroSample>& val_rows, std::string* err) {
    std::vector<uint8_t> raw;
    if (!util::read_file(data_path, raw)) { *err = "퍼즐 데이터 읽기 실패"; return false; }
    const uint32_t crc = util::crc32(raw);
    std::vector<PolicyTarget> targets;
    const size_t count = data.train.size() + data.validation.size();
    auto sample = [&](size_t i) -> const train::PackedSample& { return i < data.train.size() ? data.train[i] : data.validation[i - data.train.size()]; };
    if (util::file_exists(cache_path)) {
        if (!util::read_file(cache_path, raw) || raw.size() < 32) { *err = "퍼즐 정책 캐시 읽기 실패"; return false; }
        util::BinReader tail(raw.data() + raw.size() - 4, 4);
        if (tail.u32() != util::crc32(raw.data(), raw.size() - 4)) { *err = "퍼즐 정책 캐시 CRC 오류"; return false; }
        util::BinReader r(raw.data(), raw.size() - 4);
        char magic[4] = {}; r.bytes(magic, 4);
        const auto version = r.u32(), fingerprint = r.u32(), saved_budget = r.u32();
        const uint64_t n = r.u64(), prefix = r.u64();
        if (!r.ok() || std::memcmp(magic, "D4PC", 4) || version != 1 || fingerprint != crc || saved_budget != uint32_t(budget)
            || n != count || prefix > count || prefix > r.remaining() / 2) { *err = "퍼즐 정책 캐시와 데이터가 일치하지 않습니다"; return false; }
        targets.resize(size_t(prefix));
        for (size_t i = 0; i < targets.size(); ++i) {
            if (stop && stop()) return false;
            if (!read_policy(r, sample(i), targets[i])) { *err = "퍼즐 정책 캐시의 정답 오류"; return false; }
        }
        if (!r.ok() || r.remaining()) { *err = "퍼즐 정책 캐시 길이 오류"; return false; }
    }
    auto save_prefix = [&]() {
        util::BinWriter b;
        b.bytes("D4PC", 4); b.u32(1); b.u32(crc); b.u32(uint32_t(budget)); b.u64(count); b.u64(targets.size());
        for (const auto& t : targets) write_policy(b, t);
        b.u32(util::crc32(b.data()));
        if (!util::atomic_save(cache_path, b.data(), false)) { *err = "퍼즐 정책 캐시 저장 실패"; return false; }
        return true;
    };
    constexpr size_t CH = 256;
    while (targets.size() < count) {
        if (stop && stop()) return false;
        const size_t lo = targets.size(), hi = std::min(count, lo + CH);
        targets.resize(hi);
        std::atomic<size_t> next{lo};
        auto work = [&]() {
            for (size_t i; !(stop && stop()) && (i = next++) < hi;)
                targets[i] = puzzle_policy(sample(i), budget, stop);
        };
        std::vector<std::thread> pool;
        for (int k = 1; k < threads; ++k) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        if (stop && stop()) { targets.resize(lo); return false; }
        for (size_t i = lo; i < hi; ++i) {
            if (!valid_policy(sample(i), targets[i])) { *err = "생성된 퍼즐 정책 정답 오류"; return false; }
        }
        if (!save_prefix()) return false;
    }
    train_rows.clear(); val_rows.clear();
    train_rows.reserve(data.train.size()); val_rows.reserve(data.validation.size());
    for (size_t i = 0; i < count; ++i)
        (i < data.train.size() ? train_rows : val_rows).push_back({sample(i), std::move(targets[i])});
    return true;
}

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
    uint64_t cycle() const {return cycle_;}
    uint64_t phase_steps() const {return phase_steps_;}
    uint64_t search_optimizer_steps() const {return search_adam_.t;}
    int phase() const { return phase_; }
    uint64_t optimizer_steps() const { return adam_.t; }
    double optimizer_seconds() const { return opt_seconds_; }


    bool create(const ZeroConfig& c, std::string* err) {
        if (util::file_exists(dir_ + "/state.bin")) { *err = "이미 있는 실행입니다: " + dir_; return false; }
        cfg = c;
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc)) return false;
        util::make_dirs(dir_ + "/nets");
        // 새 실행 당시의 퍼즐 원천도 상태와 함께 보존한다. 외부 TSV를 지정하면 동봉 자료 대신 사용한다.
        {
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
        adam_.reset(net->w.size()); search_adam_.reset(net->search.w.size());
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
        util::BinReader r(v.data(), v.size() - 4);
        net = Net::read(r, err);
        if (!net) return false;
        char magic[4] = {};
        r.bytes(magic, 4);
        if (std::memcmp(magic, "ZRUN", 4) || r.u32() != 3) { *err = "이전 학습 상태 형식입니다"; return false; }
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc) || !(net->cfg == nc)) { *err = "설정과 저장된 망의 구조가 일치하지 않습니다"; return false; }
        gen=int(r.u32()); phase_=int(r.u32()); cycle_=r.u64(); phase_steps_=r.u64();
        games_ = r.u64(); samples_ = r.u64(); capped_ = r.u64(); pending_steps_ = r.u64();
        seconds_ = double(r.u64()) / 1000000; opt_seconds_ = double(r.u64()) / 1000000;
        search_seconds_=double(r.u64())/1000000;
        self_seconds_ = double(r.u64()) / 1000000;
        last_eval_self_ = double(r.u64()) / 1000000;
        last_keep_ = double(r.u64()) / 1000000;
        best_score_ = int(r.u32()) - 1; best_gen_ = int(r.u32());
        adam_.reset(net->w.size()); adam_.t = r.u64();
        r.f32_array(adam_.m.data(), adam_.m.size()); r.f32_array(adam_.v.data(), adam_.v.size());
        search_adam_.reset(net->search.w.size()); search_adam_.t=r.u64(); r.f32_array(search_adam_.m.data(),search_adam_.m.size());r.f32_array(search_adam_.v.data(),search_adam_.v.size());
        const uint64_t n = r.u64();
        if (!r.ok() || phase_ < 0 || phase_ > 2 || gen < 0 || best_score_ < -1 || best_score_ > 2 * cfg.eval_games
            || n > r.remaining() / (train::PackedSample::BYTES + 2) || (pending_steps_ && n == 0)) {
            *err = "state.bin 이 잘렸거나 상태 값이 잘못되었습니다"; return false;
        }
        buf_.clear();
        for (uint64_t i = 0; i < n; ++i) {
            uint8_t b[train::PackedSample::BYTES];
            r.bytes(b, sizeof(b));
            ZeroSample row; row.sample.read(b);
            const auto& s = row.sample;
            const int count = popcount(s.occupancy);
            bool pieces_ok = count >= 2 && count <= 32;
            for (int j = 0; pieces_ok && j < count; ++j)
                pieces_ok = int(type_of(s.piece_at_index(j))) >= int(PAWN) && int(type_of(s.piece_at_index(j))) <= int(KING);
            if (!r.ok() || !pieces_ok || s.ep_file > 7 || !known_progress(s) || s.plies_to_end == 0
                || !read_policy(r, s, row.policy) || row.policy.empty()) { *err = "재생 버퍼 정답 오류"; return false; }
            buf_.push_back(std::move(row));
        }
        const uint64_t corrections=r.u64();
        if(corrections>uint64_t(cfg.buffer)||corrections>r.remaining()/(train::PackedSample::BYTES+2)){*err="교정 자료 수 오류";return false;}
        corrected_.clear();
        for(uint64_t i=0;i<corrections;++i){
            uint8_t b[train::PackedSample::BYTES];r.bytes(b,sizeof(b));ZeroSample x;x.sample.read(b);
            if(!r.ok()||!known_result(x.sample)||!read_policy(r,x.sample,x.policy)||x.policy.empty()){*err="교정 자료 오류";return false;}
            corrected_.push_back(std::move(x));
        }
        if(net->search.steps!=search_adam_.t||phase_steps_>uint64_t(phase_==0?cfg.selfplay_steps:phase_==1?cfg.search_steps:cfg.correction_steps)
           ||(phase_==2&&corrected_.empty())){*err="교차 학습 상태 오류";return false;}
        if (!r.ok() || r.remaining()) { *err = "재생 버퍼 길이 오류"; return false; }
        if (best_score_ >= 0) {
            auto best = Net::load(best_path(), err);
            if (!best || !(best->cfg == net->cfg)) { *err = "최고 망 파일이 누락되었거나 구조가 다릅니다"; return false; }
        }
        return true;
    }
    bool save(std::string* err) const {
        util::BinWriter b;
        net->write(b);
        b.bytes("ZRUN", 4); b.u32(3);
        b.u32(uint32_t(gen)); b.u32(uint32_t(phase_)); b.u64(cycle_); b.u64(phase_steps_);
        b.u64(games_); b.u64(samples_); b.u64(capped_); b.u64(pending_steps_);
        auto time = [&](double t) { b.u64(uint64_t(std::max(0.0, t) * 1000000)); };
        time(seconds_); time(opt_seconds_);
        time(search_seconds_);
        time(self_seconds_); time(last_eval_self_); time(last_keep_);
        b.u32(uint32_t(best_score_ + 1)); b.u32(uint32_t(best_gen_));
        b.u64(adam_.t); b.f32_array(adam_.m.data(), adam_.m.size()); b.f32_array(adam_.v.data(), adam_.v.size());
        b.u64(search_adam_.t);b.f32_array(search_adam_.m.data(),search_adam_.m.size());b.f32_array(search_adam_.v.data(),search_adam_.v.size());
        b.u64(buf_.size());
        for (const ZeroSample& row : buf_) {
            uint8_t o[train::PackedSample::BYTES]; row.sample.write(o); b.bytes(o, sizeof(o));
            write_policy(b, row.policy);
        }
        b.u64(corrected_.size());
        for(const auto& row:corrected_){uint8_t o[train::PackedSample::BYTES];row.sample.write(o);b.bytes(o,sizeof(o));write_policy(b,row.policy);}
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
        std::vector<ZeroSample> train_rows,val_rows;
        while (!expired()) {
            if(phase_==1) {
                if(train_rows.empty()&&!load_puzzles(threads,expired,train_rows,val_rows,err)){
                    if (expired()) return checkpoint(true);
                    return false;
                }
                if(phase_steps_==0&&corrected_.empty()) out<<"TAE 사이클 "<<cycle_<<" 탐색망 퍼즐 학습: 평가망 고정, 정답 "<<train_rows.size()<<"개\n"<<std::flush;
                if(phase_steps_<uint64_t(cfg.search_steps)){
                    util::Stopwatch sw;
                    if(!train_search(train_rows,threads,expired,out,err)){
                        if (expired()) return checkpoint(true);
                        return false;
                    }
                    ++phase_steps_;search_seconds_+=double(sw.elapsed_us())/1000000;
                    if(!checkpoint(false))return false;
                }
                if(phase_steps_>=uint64_t(cfg.search_steps)){
                    if(corrected_.empty()){*err="검색망 학습 중 증명된 교정 자료를 얻지 못했습니다";return false;}
                    if(!expired())validate_search(val_rows,expired,out);
                    phase_=2;phase_steps_=0;
                    out<<"TAE 탐색망 단계 완료: 교정 자료 "<<corrected_.size()<<"개\n"<<std::flush;
                    if(!checkpoint(true))return false;
                }
                continue;
            }
            if(phase_==2){
                if(!step(corrected_,threads,decay,grad,err))return false;
                ++phase_steps_;
                if(phase_steps_%100==0||phase_steps_==uint64_t(cfg.correction_steps))log_eval_step("correction",out);
                if(phase_steps_>=uint64_t(cfg.correction_steps)){
                    // 검증은 학습 자료에 쓰지 않는다. 다음 사이클에는 이전 교정 버퍼를 쓰지 않는다.
                    if (train_rows.empty() && !expired() && !load_puzzles(threads,expired,train_rows,val_rows,err) && !expired()) return false;
                    if(!val_rows.empty()&&!expired())validation(val_rows,"correction",out,expired);
                    ++cycle_;phase_=0;phase_steps_=0;corrected_.clear();pending_steps_=0;
                    out<<"TAE 교차 학습 사이클 완료: "<<cycle_<<"\n"<<std::flush;
                    if(!checkpoint(true))return false;
                }
                if(!checkpoint(false))return false;
                continue;
            }
            if(phase_steps_>=uint64_t(cfg.selfplay_steps)){
                phase_=1;phase_steps_=0;pending_steps_=0;
                out<<"TAE 자가대국 단계 완료: 탐색망 학습으로 전환\n"<<std::flush;
                if (!checkpoint(true)) return false;
                continue;
            }
            util::Stopwatch selfClock;
            if (!pending_steps_) {
                util::Stopwatch sw;
                std::vector<std::vector<ZeroSample>> got(static_cast<size_t>(cfg.games_per_gen));
                std::vector<GameStats> stats(got.size());
                std::atomic<int> next{0};
                const std::shared_ptr<const Net> snap = net;
                auto play = [&]() {
                    Agent a(snap, cfg.search_config());
                    for (int i; !expired() && (i = next++) < cfg.games_per_gen;)
                        stats[size_t(i)] = play_selfplay_game(a, cfg, (cfg.seed * 1000003 + uint64_t(gen)) * 1000003 + uint64_t(i),
                                                            got[size_t(i)], int((games_ + uint64_t(i)) % 5 < 3), expired);
                };
                run_threads(threads, play);
                int w = 0, d = 0, l = 0, capped = 0, n = 0, material = 0;
                size_t fresh = 0; double plies = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const auto& g = stats[i];
                    if (!g.completed) continue;
                    ++n; material += g.from_random; plies += g.plies;
                    if (g.capped) ++capped; else (g.result > 0 ? w : g.result < 0 ? l : d)++;
                    for (auto& s : got[i]) buf_.push_back(std::move(s));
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
                std::ostringstream row;
                row << gen << ',' << games_ << ',' << samples_ << ',' << self_seconds_ << ',' << double(sw.elapsed_us()) / 1000000
                    << ',' << w << ',' << d << ',' << l << ',' << capped << ',' << material << ',' << n << ',' << plies / n << ',' << buf_.size() << ',' << pending_steps_;
                append("log.csv", "gen,games,samples,self_sec,play_sec,white_win,draw,black_win,capped,random_material,games_in_batch,avg_plies,buffer,pending_steps", row.str());
                out << "자가대국 " << gen << ": 백승 " << w << " 무 " << d << " 흑승 " << l << " 미확정 " << capped
                    << ", 정답 " << fresh << ", 남은 학습 " << pending_steps_ << " step\n" << std::flush;
            }
            double ce = 0, mse = 0, pe = 0; uint64_t known = 0, distance = 0, policy = 0, correct = 0, steps = 0;
            while (pending_steps_ && !expired() && phase_steps_<uint64_t(cfg.selfplay_steps)) {
                if (!step(buf_, threads, decay, grad, err)) return false;
                --pending_steps_; ++steps; ++phase_steps_;
                ce += gw_.wdl_loss * gw_.known; mse += gw_.progress_loss * gw_.distance_known;
                known += gw_.known; distance += gw_.distance_known; correct += gw_.correct;
                pe += gw_.policy_loss * gw_.policy_known; policy += gw_.policy_known;
                if (!checkpoint(false)) return false;
            }
            if (steps) {
                std::ostringstream row;
                row << gen << ',' << adam_.t << ',' << opt_seconds_ << ',' << known << ',' << distance << ','
                    << ce / std::max<uint64_t>(1, known) << ',' << mse / std::max<uint64_t>(1, distance) << ',' << double(correct) / std::max<uint64_t>(1, known)
                    << ',' << zero_lr(cfg, adam_.t) << ',' << policy << ',' << pe / std::max<uint64_t>(1, policy);
                append("wdl.csv", "gen,optimizer_step,optimizer_sec,known_wdl,known_progress,wdl_ce,progress_mse,wdl_accuracy,next_lr,known_policy,policy_ce", row.str());
            }
            self_seconds_+=double(selfClock.elapsed_us())/1000000;
            if (!expired() && (!pending_steps_||phase_steps_>=uint64_t(cfg.selfplay_steps)) && steps && cfg.eval_minutes > 0 &&
                (best_score_ < 0 || self_seconds_ - last_eval_self_ >= 60 * cfg.eval_minutes)) {
                if (!evaluate(threads, out, expired, err)) return false;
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
        return checkpoint(true);
    }

    void status(std::ostream& out) const {
        static const char* names[]={"selfplay","search_puzzle","correction"};
        const int goal=phase_==0?cfg.selfplay_steps:phase_==1?cfg.search_steps:cfg.correction_steps;
        out<<dir_<<": TAE 사이클 "<<cycle_<<", 단계 "<<names[phase_]<<" "<<phase_steps_<<"/"<<goal
           <<", 세대 "<<gen<<", 게임 "<<games_<<" (미확정 "<<capped_<<"), 포지션 "<<samples_<<", 버퍼 "<<buf_.size()
           <<", 학습 시간 "<<std::fixed<<std::setprecision(2)<<seconds_/3600<<"시간\n"
           <<"  평가망 "<<net->cfg.d<<"→"<<net->cfg.mlp<<" ("<<net->w.size()<<"개), 탐색망 32→8 ("<<net->search.w.size()<<"개)\n"
           <<"  노드 "<<cfg.search_nodes<<", 깊이 "<<cfg.search_depth<<", 시간 ms "<<cfg.search_time_ms<<", T "<<cfg.temp<<"\n"
           <<"  평가 optimizer step "<<adam_.t<<", 탐색 optimizer step "<<search_adam_.t<<", 교정 자료 "<<corrected_.size()
           <<", 다음 lr "<<std::setprecision(8)<<zero_lr(cfg,adam_.t)<<", 남은 재생 step "<<pending_steps_<<"\n  최고: ";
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
        std::vector<const ZeroSample*> b(static_cast<size_t>(cfg.batch));
        std::vector<uint8_t> flip(b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = &data[rng.uniform(data.size())];
            flip[i] = cfg.mirror && !b[i]->sample.castling() && (rng.next() & 1);
        }
        const double loss = gw_.run(*net, b, flip, threads, grad, cfg.wdl_weight, cfg.progress_weight, cfg.policy_weight);
        double g2 = 0;
        for (float g : grad) g2 += double(g) * g;
        const double norm = std::sqrt(g2);
        if (!std::isfinite(norm) || !std::isfinite(loss)) { *err = "기울기가 발산했습니다"; return false; }
        adam_.step(*net, grad, float(norm > 1 ? 1 / norm : 1), zero_lr(cfg, adam_.t), cfg.wd, decay, threads);
        opt_seconds_ += std::max(1e-6, double(sw.elapsed_us()) / 1000000);
        return true;
    }
    void log_eval_step(const char* phase,std::ostream& out) const {
        std::ostringstream row;row<<cycle_<<','<<phase<<','<<phase_steps_<<','<<adam_.t<<','<<gw_.wdl_loss<<','<<gw_.progress_loss<<','<<gw_.policy_loss<<','<<zero_lr(cfg,adam_.t);
        append("correction.csv","cycle,phase,phase_step,eval_step,wdl_ce,progress_mse,policy_ce,next_lr",row.str());
        out<<"  "<<phase<<" step "<<phase_steps_<<", WDL CE "<<gw_.wdl_loss<<", Progress MSE "<<gw_.progress_loss<<", Policy CE "<<gw_.policy_loss<<"\n"<<std::flush;
    }
    bool load_puzzles(int threads,const std::function<bool()>& stop,std::vector<ZeroSample>& rows,std::vector<ZeroSample>& val,std::string* err) {
        const auto kind=PretrainKind::PUZZLE;PretrainData data;
        const std::string path=dir_+"/puzzle.d4data";const uint64_t seed=cfg.seed^0xD04A1002ULL;
        if(util::file_exists(path)){if(!load_pretrain_data(path,kind,data,err))return false;}
        else{
            PretrainConfig pc;pc.seed=seed;pc.samples=cfg.puzzle_samples;pc.validation=cfg.validation_samples;pc.max_mate=cfg.pretrain_mate;pc.threads=threads;pc.puzzle_import=cfg.puzzle_import;
            if(!generate_pretrain_data(kind,pc,data,err,stop)||!save_pretrain_data(path,kind,data,err))return false;
        }
        if(data.train.size()!=size_t(cfg.puzzle_samples)||data.validation.size()!=size_t(cfg.validation_samples)||data.seed!=seed){*err="퍼즐 자료 설정 불일치";return false;}
        if(!prepare_puzzle_policy(path,dir_+"/puzzle.policy",data,cfg.puzzle_policy_nodes,threads,stop,rows,val,err))return false;
        rows.erase(std::remove_if(rows.begin(),rows.end(),[](const auto& x){return x.policy.empty();}),rows.end());
        if(rows.empty()){*err="증명된 최선수 퍼즐이 없습니다";return false;}
        return true;
    }
    static bool best_move(const ZeroSample& row,Move m){return std::any_of(row.policy.begin(),row.policy.end(),[&](const auto& x){return x.first==m;});}
    static Move chosen_move(Agent& a){int i=a.pick();return i<0?MOVE_NONE:a.scores()[size_t(i)].move;}
    bool train_search(const std::vector<ZeroSample>& rows,int threads,const std::function<bool()>& stop,std::ostream& out,std::string* err) {
        // 평가망은 읽기 전용이다. 퍼즐의 증명된 최선수로 최종 선택을 채점하고 동일 예산 PUCT를 기준선으로 사용한다.
        const std::shared_ptr<const Net> frozen=net;
        SearchConfig sc=cfg.search_config(),bc=sc;bc.learned=false;
        struct Work {
            bool complete=false;
            int hit=0,base=0,initial=0;
            size_t puzzle=0;
            std::vector<float> grad=std::vector<float>(SearchNet::COUNT);
            std::string trace;
        };
        std::vector<Work> jobs(static_cast<size_t>(cfg.search_batch));
        std::atomic<int> next{0};
        auto work=[&](){
            Agent learner(frozen,sc), baseline(frozen,bc);
            for(int i;!(stop&&stop())&&(i=next++)<cfg.search_batch;){
                Work& job=jobs[size_t(i)];
                util::Rng rng(cfg.seed^(0x544145ULL+search_adam_.t*7919+uint64_t(i)*1000003));
                job.puzzle=rng.uniform(rows.size());const auto& row=rows[job.puzzle];Position pos;StateInfo si;
                if(!train::unpack(row.sample,pos,si))return;
                baseline.new_game();learner.new_game();
                baseline.evaluate(pos,nullptr,stop);if(stop&&stop())return;
                job.base=best_move(row,chosen_move(baseline));
                std::vector<SearchChoice> trace;learner.evaluate(pos,nullptr,stop,&rng,&trace);if(stop&&stop())return;
                const Move final=chosen_move(learner);job.hit=best_move(row,final);
                Move initial=MOVE_NONE;float prior=-1;
                for(const auto& m:learner.scores())if(m.prior>prior){prior=m.prior;initial=m.move;}
                job.initial=best_move(row,initial);
                // 동일 예산 기준선 대비 최종 정답 적중에 대한 정책 기울기.
                const float adv=float(job.hit-job.base);
                for(const auto& c:trace){
                    const float weight=1.f/float(std::max<size_t>(1,trace.size())*cfg.search_batch);
                    int optimal=0;
                    if(c.depth==0&&!job.hit)for(Move m:c.moves)optimal+=best_move(row,m);
                    for(size_t k=0;k<c.input.size();++k){
                        float dy=2*weight*adv*(c.prob[k]-float(k==c.chosen));
                        // 최종 선택 실패시 해당 루트의 증명 최선수로 탐색 방향을 교정한다.
                        if(optimal)dy+=.5f*weight*(c.prob[k]-(best_move(row,c.moves[k])?1.f/optimal:0.f));
                        if(dy!=0)net->search.backward(c.input[k],dy,job.grad);
                    }
                }
                std::ostringstream tr;
                tr<<cycle_<<','<<search_adam_.t+1<<','<<job.puzzle<<','<<uint16_t(initial)<<','<<uint16_t(final)<<','<<job.initial<<','<<job.hit<<','<<job.base<<','<<learner.nodes()<<','<<learner.max_depth();
                const auto& v0=learner.root_estimate();
                for(double p:v0.p)tr<<','<<p;
                tr<<','<<(v0.pt[0]+v0.pt[1]+v0.pt[2])<<','<<int(row.sample.result)<<','<<row.sample.plies_to_end;
                bool found=false;for(const auto& m:learner.scores())if(m.move==final){
                    tr<<','<<m.hasWDL;for(float p:m.wdl)tr<<','<<p;
                    tr<<','<<m.wdl[0]*m.progress[0]+m.wdl[1]*m.progress[1]+m.wdl[2]*m.progress[2];found=true;break;
                }
                if(!found)tr<<",0,0,0,0,0";
                job.trace=tr.str();job.complete=true;
            }
        };
        run_threads(std::min(threads,cfg.search_batch),work);
        std::vector<float> grad(SearchNet::COUNT,0.f);int hits=0,base_hits=0,initial_hits=0;
        for(const Work& job:jobs){
            if(!job.complete){if(!(stop&&stop()))*err="퍼즐 탐색/복원 실패";return false;}
            hits+=job.hit;base_hits+=job.base;initial_hits+=job.initial;
            for(size_t k=0;k<grad.size();++k)grad[k]+=job.grad[k];
        }
        double g2=0;for(float g:grad)g2+=double(g)*g;
        if(!std::isfinite(g2)){*err="탐색망 기울기 발산";return false;}
        std::vector<uint8_t> decay(SearchNet::COUNT,1);
        std::fill_n(decay.begin()+SearchNet::B1,SEARCH_H1,0);std::fill_n(decay.begin()+SearchNet::B2,SEARCH_H2,0);decay[SearchNet::B3]=0;
        const double lr=zero_lr(cfg,search_adam_.t)*cfg.search_lr/cfg.lr;
        search_adam_.step(net->search,grad,float(g2>1?1/std::sqrt(g2):1),lr,cfg.wd,decay,1);
        net->search.steps=search_adam_.t;
        for(const Work& job:jobs){
            // 이 단계에서 실제로 탐색한 퍼즐만 교정 자료로 저장한다. 실패 사례는 중복 표집한다.
            corrected_.push_back(rows[job.puzzle]);if(!job.initial||!job.hit)corrected_.push_back(rows[job.puzzle]);
            append("search_trace.csv","cycle,step,puzzle_index,prior_move,final_move,prior_correct,final_correct,puct_correct,nodes,depth,initial_win,initial_draw,initial_loss,initial_progress,exact_wdl,exact_remaining_plies,final_known,final_win,final_draw,final_loss,final_progress",job.trace);
        }
        while(corrected_.size()>size_t(cfg.buffer))corrected_.pop_front();
        std::ostringstream result;result<<cycle_<<','<<search_adam_.t<<','<<cfg.search_batch<<','<<initial_hits<<','<<hits<<','<<base_hits<<','<<std::sqrt(g2)<<','<<corrected_.size()<<','<<lr;
        append("search.csv","cycle,search_step,puzzles,prior_correct,search_correct,puct_correct,grad_norm,correction_rows,next_lr",result.str());
        if((phase_steps_+1)%50==0||phase_steps_+1==uint64_t(cfg.search_steps))out<<"  탐색 step "<<phase_steps_+1<<": 최선수 "<<hits<<"/"<<cfg.search_batch<<", PUCT "<<base_hits<<", 최초 "<<initial_hits<<"\n"<<std::flush;
        return true;
    }
    void validate_search(const std::vector<ZeroSample>& rows,const std::function<bool()>& stop,std::ostream& out) {
        SearchConfig sc=cfg.search_config(),bc=sc;bc.learned=false;Agent a(net,sc),b(net,bc);
        int n=0,hits=0,base=0;uint64_t an=0,bn=0;
        for(const auto& row:rows){if(row.policy.empty())continue;if(stop&&stop())return;Position pos;StateInfo si;if(!train::unpack(row.sample,pos,si))continue;
            a.new_game();b.new_game();a.evaluate(pos,nullptr,stop);b.evaluate(pos,nullptr,stop);if(stop&&stop())return;
            ++n;hits+=best_move(row,chosen_move(a));base+=best_move(row,chosen_move(b));an+=a.nodes();bn+=b.nodes();
        }
        std::ostringstream row;row<<cycle_<<','<<search_adam_.t<<','<<n<<','<<hits<<','<<base<<','<<an<<','<<bn;
        append("search_validation.csv","cycle,step,proved_puzzles,tae_correct,puct_correct,tae_nodes,puct_nodes",row.str());
        out<<"  탐색 검증: TAE "<<hits<<"/"<<n<<", PUCT "<<base<<"/"<<n<<"\n"<<std::flush;
    }
    void validation(const std::vector<ZeroSample>& data, const char* name, std::ostream& out, const std::function<bool()>& stop) const {
        double mse = 0, ce = 0, pe = 0;
        int correct = 0, known = 0, dist = 0, policy = 0;
        Pass pass;
        constexpr int CH = 32;
        std::vector<Features> f(CH);
        for (size_t lo = 0; lo < data.size(); lo += CH) {
            if (stop && stop()) return;  // 부분 검증은 전체 검증으로 기록하지 않는다.
            const int n = int(std::min<size_t>(CH, data.size() - lo));
            const Features* p[CH];
            float probs[CH * 3], prog[CH * 3];
            std::vector<Move> legal[CH];
            std::vector<float> target[CH];
            for (int i = 0; i < n; ++i) {
                const auto& row = data[lo + size_t(i)];
                extract(board_of(row.sample), f[size_t(i)], net->cfg.kind, net->cfg.tokens);
                p[i] = &f[size_t(i)];
                if (!dense_policy(row, false, legal[i], target[i])) return;
            }
            pass.forward(*net, p, n, nullptr, nullptr, nullptr, probs, prog, legal);
            for (int i = 0; i < n; ++i) {
                if (!target[i].empty()) {
                    ++policy;
                    for (size_t j = 0; j < target[i].size(); ++j)
                        if (target[i][j] > 0) pe += target[i][j] * pass.policy_nll(i, int(j));
                }
                const auto& x = data[lo + size_t(i)].sample;
                if (!known_result(x)) continue;
                ++known;
                const int label = 1 - x.result;
                ce += pass.wdl_nll(i, label);
                const float* pp = probs + 3 * i;
                correct += int(std::max_element(pp, pp + 3) - pp) == label;
                if (known_progress(x)) {
                    ++dist;
                    const double e = prog[3 * i + label] - progress_target(x.plies_to_end);
                    mse += e * e;
                }
            }
        }
        std::ostringstream row;
        row << name << ',' << adam_.t << ',' << known << ',' << dist << ',' << ce / std::max(1, known) << ','
            << mse / std::max(1, dist) << ',' << double(correct) / std::max(1, known) << ',' << policy << ',' << pe / std::max(1, policy);
        append("validation.csv", "phase,step,known_wdl,known_progress,wdl_ce,progress_mse,wdl_accuracy,known_policy,policy_ce", row.str());
        out << "  " << name << " 검증: WDL CE " << ce / std::max(1, known) << ", 진척도 MSE " << mse / std::max(1, dist)
            << ", 정확도 " << double(correct) / std::max(1, known) << ", Policy CE " << pe / std::max(1, policy) << " (" << policy << ")\n" << std::flush;
    }
    // 학습 정답은 사용하지 않고 동일한 고정 상대·오프닝과 색 반전 짝 대국으로 최고 모델을 선택한다.
    bool evaluate(int threads, std::ostream& out, const std::function<bool()>& stop, std::string* err) {
        ZeroMatchConfig m;
        std::string e;
        m.a.kind = PlayerSpec::ZERO; m.a.net = net; m.a.search = cfg.search_config();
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
    double search_seconds_ = 0;
    uint64_t cycle_=0,phase_steps_=0;
    ZeroAdam search_adam_;
    std::deque<ZeroSample> corrected_;
    ZeroAdam adam_;
    std::deque<ZeroSample> buf_;
    GradWorker gw_;
};

}  // namespace dolus::zero
