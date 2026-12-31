// ======================================================================
// Dolus TAE — src/zero/trainer.h
// 책임: 평가망 선학습 → 가중치 고정 → 전용 탐색망만 반복 학습.
// 단계 길이·스케줄은 optimizer step, 실행 종료·저장은 벽시계 시간으로 관리한다.
// 규칙 증명과 실제 종국만 목표로 사용하며 두 optimizer와 현재 단계·데이터를 저장한다.
// ======================================================================
#pragma once

#include <deque>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include "zero_match.h"
#include "deep_teacher.h"
#include "pretrain_data.h"
#include "puzzle_policy.h"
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
    std::string eval_source; // 비어 있으면 평가 전용, 지정하면 새 탐색망의 고정 평가 원본
    int epochs = 1, search_steps = 500, search_percent = 10, search_batch = 8;
    double search_lr = 3e-4;
    bool mcts_cache = true;
    double mcts_lambda = 0.05, mcts_cpuct = 1.5, mcts_kappa = 0.1, mcts_gap = 0.1;
    // 종국 거리: max(0, 1-remaining_plies/100), 종국은 1.
    double wdl_weight = 1.0, progress_weight = 1.0;
    // 시간은 분 단위. train 호출마다 train_minutes 만큼 추가로 수행한다.
    double train_minutes = 900;
    bool puzzles = false;
    int puzzle_samples = 16384, validation_samples = 1024;
    int pretrain_mate = 2, puzzle_policy_nodes = 8000;
    std::string puzzle_import;
    // 옵티마이저 step 기준 순환 학습률
    int batch = 256, buffer = 300000;
    double lr = 5e-4, lr_min = 5e-5, lr_mid = 1.25e-4, wd = 0.01;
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
        f("epochs", epochs); f("eval_source", eval_source); f("search_steps", search_steps); f("search_percent", search_percent); f("search_batch", search_batch); f("search_lr", search_lr); f("mcts_cache", mcts_cache); f("mcts_lambda", mcts_lambda);
        f("mcts_cpuct", mcts_cpuct); f("mcts_kappa", mcts_kappa); f("mcts_gap", mcts_gap);
        f("wdl_weight", wdl_weight); f("progress_weight", progress_weight);
        f("train_minutes", train_minutes);
        f("puzzles", puzzles);
        f("puzzle_samples", puzzle_samples); f("validation_samples", validation_samples);
        f("puzzle_policy_nodes", puzzle_policy_nodes); f("pretrain_mate", pretrain_mate); f("puzzle_import", puzzle_import);
        f("batch", batch); f("buffer", buffer); f("lr", lr); f("lr_min", lr_min); f("lr_mid", lr_mid); f("wd", wd);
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
            ||k=="puzzles"||k=="puzzle_samples"||k=="validation_samples"||k=="pretrain_mate"||k=="puzzle_policy_nodes"
            ||k=="eval_source"||k=="epochs"||k=="search_steps"||k=="search_percent"||k=="search_batch"
            ||k=="eval_games"||k=="buffer"||k=="batch"||k=="warmup_steps"||k=="lr_cycle_steps";
    }
    bool set(const std::string& key, const std::string& val) {
        bool ok = false;
        each([&](const char* k, auto& v) { if (key == k) ok = parse(val, v); });
        return ok;
    }
    bool load(const std::string& path) {
        util::KvConfig kv;
        if (!kv.load(path) || !kv.has("eval_hidden1") || !kv.has("epochs") || !kv.has("search_nodes")) return false;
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
        return kv.save(path, "Dolus TAE 평가망 선학습 설정 (docs/DOLUS4.md)");
    }
    bool valid(std::string* why) const {
        auto bad = [&](const char* m) { if (why) *why = m; return false; };
        NetConfig n;
        if (!net_config(n) || !n.valid()) return bad("망 구조 값 오류");
        if (games_per_gen < 1 || games_per_gen > 100000 || max_plies < 1 || max_plies > 60000
            || random_plies_min < 0 || random_plies_max < random_plies_min || random_plies_max > 500 || !search_config().valid() || search_nodes > 100000 || epochs < 1 || search_steps < 1 || search_percent < 0 || search_percent > 100 || search_batch < 1 || search_batch > 256
            || !std::isfinite(temp) || temp < 0 || !std::isfinite(mcts_lambda) || mcts_lambda < 0 || mcts_lambda > 1
            || !std::isfinite(mcts_cpuct) || mcts_cpuct <= 0 || !std::isfinite(mcts_kappa) || mcts_kappa < 0
            || !std::isfinite(mcts_gap) || mcts_gap < 0 || mcts_gap > 2) return bad("자기대국 값 오류");
        for (double x : {wdl_weight, progress_weight, train_minutes, lr, search_lr,
                        lr_min, lr_mid, wd, lr_cycle_decay, eval_minutes, save_minutes, keep_minutes})
            if (!std::isfinite(x) || x < 0) return bad("유한한 0 이상의 설정이 필요합니다");
        if (search_lr <= 0 || wdl_weight <= 0 || progress_weight <= 0 || train_minutes <= 0 || batch < 1 || buffer < batch
            || lr <= 0 || lr_min <= 0 || lr_min > lr_mid || lr_mid > lr || lr_cycle_steps <= 0 || warmup_steps < 0 || warmup_steps >= lr_cycle_steps
            || lr_cycle_decay <= 0 || lr_cycle_decay > 1 || save_minutes <= 0 || eval_games < 2 || eval_games % 2)
            return bad("학습/시간/평가 설정 오류");
        if (!puzzles && !puzzle_import.empty()) return bad("외부 퍼즐은 puzzles=1일 때만 사용할 수 있습니다");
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
    const double peak = std::max(c.lr_mid, c.lr * std::pow(c.lr_cycle_decay,turn));
    if (warm > 0 && elapsed < warm) return c.lr_min + (peak - c.lr_min) * 0.5 * (1 - std::cos(3.141592653589793 * elapsed / warm));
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
    // 실제 종국은 차례 기준으로 집계한다. 퍼즐과 개별 표본은 집계 전 원래 정답을 쓴다.
    std::array<uint32_t,3> counts{};
    uint64_t progress_sum = 0;
    uint64_t observations() const { return uint64_t(counts[0]) + counts[1] + counts[2]; }
    void record(const train::PackedSample& s) {
        ++counts[1 - s.result];
        progress_sum += 100 - std::min<int>(100, s.plies_to_end);
    }
    std::array<double,3> target() const {
        const double n = double(observations());
        if (n) return {counts[0]/n, counts[1]/n, counts[2]/n};
        std::array<double,3> y{};
        if (known_result(sample)) y[1 - sample.result] = 1;
        return y;
    }
    float progress() const {
        return observations() ? float(progress_sum / (100.0 * observations())) : progress_target(sample.plies_to_end);
    }
};

// 수순 번호나 종국 정답은 키에서 제외한다. 해시가 충돌해도 전체 키를 비교한다.
inline std::string position_key(const train::PackedSample& s) {
    std::string key(reinterpret_cast<const char*>(&s.occupancy), sizeof(s.occupancy));
    key.append(reinterpret_cast<const char*>(s.pieces), sizeof(s.pieces));
    key.push_back(char(s.flags & ~(train::SF_HAS_HCE | train::SF_NOISY)));
    key.push_back(char(s.has_ep() ? s.ep_file : 0));
    key.push_back(char(s.rule50));
    key.push_back(char(s.trap != 0));
    return key;
}

// 정답의 원래 보드에서 합법수 목록을 만들고, 좌우 반전은 수와 특징에 같이 적용한다.
// 반복 상태는 합법수 집합에 영향을 주지 않는다. 캐슬링 권리가 있으면 반전하지 않는다.
inline bool sample_legal_moves(const train::PackedSample& s, std::vector<Move>& moves) {
    moves.clear();
    Position pos; StateInfo si;
    if (!train::unpack(s, pos, si)) return false;
    for (const ExtMove& e : MoveList<LEGAL>(pos)) moves.push_back(e.move);
    return true;
}

inline bool valid_policy(const train::PackedSample& s, const PolicyTarget& target) {
    if (target.empty()) return true;
    if (target.size() > MAX_MOVES) return false;
    std::vector<Move> legal;
    if (!sample_legal_moves(s, legal)) return false;
    double sum = 0;
    for (const auto& [m, p] : target) {
        const auto it = std::find(legal.begin(), legal.end(), m);
        if (it == legal.end() || !std::isfinite(p) || p <= 0 || p > 1) return false;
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

// 확정 승리는 우선한다. 그 외에는 90% 최고 승률(동률 무작위), 10% 균등 탐색.
inline int rollout_pick(const std::vector<MoveScore>& moves, util::Rng& rng) {
    std::vector<int> pool, top, wins;
    float best = -1;
    for (int i=0;i<int(moves.size());++i) {
        const auto& m = moves[i];
        if (m.proof == ProofStatus::WIN) wins.push_back(i);
        if (m.proof == ProofStatus::LOSS) continue;
        pool.push_back(i);
        if (m.wdl[0] > best) { best = m.wdl[0]; top.clear(); }
        if (m.wdl[0] == best) top.push_back(i);
    }
    if (!wins.empty()) return wins[rng.uniform(wins.size())];
    if (pool.empty()) return moves.empty() ? -1 : int(rng.uniform(moves.size()));
    const auto& choices = rng.real01() < .1 ? pool : top;
    return choices[rng.uniform(choices.size())];
}

// 학습 전용 채점. 선택을 마친 뒤에만 호출한다. 상대가 고를 수 있는 모든 즉시 응수
// 중 원래 플레이어의 승률이 가장 낮은 값을 쓴다. 무승부와 패배는 모두 승률 0이다.
inline bool audit_move(Position& pos, const MoveScore& move, Agent& replies,
                       const std::function<bool()>& stop, double& win, int& cost) {
    if (move.proof != ProofStatus::UNKNOWN) {
        win = move.proof == ProofStatus::WIN ? 1.0 : 0.0;
        return true;
    }
    StateInfo si;
    pos.do_move(move.move,si);
    replies.new_game();
    const auto& responses = replies.evaluate(pos,nullptr,stop);
    pos.undo_move(move.move);
    cost += replies.nodes();
    if (stop && stop()) return false;
    if (replies.proof() != ProofStatus::UNKNOWN) {
        win = replies.proof() == ProofStatus::LOSS ? 1.0 : 0.0;
        return true;
    }
    if (responses.empty()) return false;
    win = 1;
    for (const auto& r : responses) {
        if (!r.hasWDL) return false;
        win = std::min(win,double(r.wdl[WDL_LOSS]));
    }
    return true;
}

// 반박 수는 상대 노드에서만 지도한다. 자식이 하나뿐이면 순위를 바꿀 수 없다.
inline bool teach_reply(const SearchNet& net, const SearchChoice& node, Move reply,
                        float scale, std::vector<float>& grad) {
    if (node.moves.size() < 2 || std::find(node.moves.begin(),node.moves.end(),reply)==node.moves.end())
        return false;
    std::vector<float> scores;
    for (const auto& x : node.input) scores.push_back(net.forward(x));
    const float mx = *std::max_element(scores.begin(),scores.end());
    double total = 0;
    for (float& x : scores) total += (x = std::exp(x-mx));
    for (size_t i=0;i<scores.size();++i)
        net.backward(node.input[i],scale*(float(scores[i]/total)-float(node.moves[i]==reply)),grad);
    return true;
}

// 실전과 동일한 트리에서 더 좋은 수의 최종 순위를 직접 올린다.
// 미방문이면 첫 확장 지도도 함께 적용해 다음 탐색에서 선택 가능하게 한다.
inline void teach_choice(const SearchNet& net, const MoveScore& target, const MoveScore& chosen,
                         float scale, std::vector<float>& grad) {
    const float dy = scale * sigmoid(chosen.rank - target.rank);
    net.backward(target.decision,-dy,grad);
    net.backward(chosen.decision,dy,grad);
}


struct PuzzleGuard {
    int best = -1, declines = 0;
    static constexpr int patience = 5;
    bool stopped() const { return declines >= patience; }
    void observe(int hits, int total) {
        // 3%p까지 허용한다. 중단 후에도 같은 검증셋에서 회복하면 즉시 재개한다.
        if ((best - hits) * 100 > 3 * total) declines = std::min(patience, declines + 1);
        else declines = 0;
        best = std::max(best, hits);
    }
};

inline bool puzzle_slot(uint64_t index) { return index % 10 == 9; }

struct GameStats {
    int plies = 0, result = 0;  // result: 백 기준
    bool mate = false, from_random = false, completed = false, capped = false;
};
inline GameStats play_selfplay_game(Agent& agent, const ZeroConfig& c, uint64_t seed, std::vector<ZeroSample>& out,
                                     int material_start = -1, const std::function<bool()>& stop = {}, bool retain_unlabelled = false, bool rollout = false) {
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
        const int i = rollout ? rollout_pick(agent.evaluate(pos, nullptr, stop), rng) : agent.choose(pos, &rng, c.temp, nullptr, stop);
        if (i < 0 || (stop && stop())) { out.resize(first); return gs; }
        out.push_back({s, {}});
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
    off(n.accB,n.cfg.d);off(n.hiddenB,n.cfg.mlp);off(n.wdlB,3);off(n.progressB,1);
    return k;
}

// 각 손실은 정답이 알려진 자료 수로 독립적으로 정규화한다.
class GradWorker {
public:
    int known = 0, distance_known = 0;
    double correct = 0;
    double wdl_loss = 0, progress_loss = 0;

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
               std::vector<float>& grad, double wdl_weight = 1.0, double progress_weight = 1.0) {
        known = correct = distance_known = 0;
        wdl_loss = progress_loss = 0;
        for (const auto* row : batch) {
            known += known_result(row->sample);
            distance_known += known_progress(row->sample);
        }
        const int B = int(batch.size()), T = std::max(1, std::min(threads, B));
        if (!B) { grad.assign(net.w.size(), 0.0f); return 0.0; }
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
                    const auto& row = *batch[size_t(lo + i)];
                    const bool mirrored = flip[size_t(lo + i)] != 0;
                    extract(board_of(row.sample), w.f[size_t(i)], net.cfg.kind, net.cfg.tokens, mirrored);
                    p[i] = &w.f[size_t(i)];
                }
                w.pass.forward(net, p, n, nullptr, nullptr, nullptr, probs, prog);
                for (int i = 0; i < n; ++i) {
                    const auto& sample = batch[size_t(lo + i)]->sample;
                    if (!known_result(sample)) continue;
                    const auto& row = *batch[size_t(lo + i)];
                    const auto y = row.target();
                    const float* pp = probs + 3 * i;
                    w.correct += y[std::max_element(pp, pp + 3) - pp];
                    for (int j = 0; j < 3; ++j) {
                        w.wdl_loss += y[j] * w.pass.wdl_nll(i, j);
                        dwdl[3 * i + j] = float(wdl_weight / known * (pp[j] - y[j]));
                    }
                    if (known_progress(sample)) {
                        // Progress는 세 클래스가 공유하는 단일 sigmoid다.
                        const float e = prog[3 * i] - row.progress();
                        w.progress_loss += double(e) * e;
                        dprog[3 * i] = float(2 * progress_weight / distance_known) * e;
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
        double correct = 0;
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
        std::shared_ptr<Net> source;
        if (frozen()) {
            source = Net::load(cfg.eval_source,err);
            if (!source) return false;
            cfg.eval_hidden1 = source->cfg.d;
            cfg.eval_hidden2 = source->cfg.mlp;
            cfg.tokens_off.clear();
            for (int t=0;t<TOKEN_NB;++t) if (!(source->cfg.tokens & (1u<<t))) {
                if (!cfg.tokens_off.empty()) cfg.tokens_off += ",";
                cfg.tokens_off += token_key(t);
            }
        }
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc)) return false;
        util::make_dirs(dir_ + "/nets");
        // 새 실행 당시의 퍼즐 원천도 상태와 함께 보존한다. 외부 TSV를 지정하면 동봉 자료 대신 사용한다.
        if (cfg.puzzles) {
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
        if (source) {
            // 평가 가중치만 복사한다. 기존 탐색망과 AdamW 상태는 가져오지 않는다.
            net->w = source->w;
            net->search.init(cfg.seed ^ (uint64_t(eval_id())<<32) ^ 0x46524f5aULL);
        }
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
        if (std::memcmp(magic, "ZRUN", 4) || r.u32() != 9) { *err = "이전 학습 상태 형식입니다"; return false; }
        NetConfig nc;
        if (!cfg.valid(err) || !cfg.net_config(nc) || !(net->cfg == nc)) { *err = "설정과 저장된 망의 구조가 일치하지 않습니다"; return false; }
        if (r.u32() != uint32_t(frozen()) || r.u32() != source_id() || r.u32() != eval_id() || r.u32() != uint32_t(cfg.buffer)
            || r.u32() != uint32_t(cfg.batch) || r.u32() != uint32_t(cfg.epochs)
            || r.u32() != uint32_t(cfg.search_batch) || r.u64() != search_goal()) {
            *err = "저장된 학습 계획과 설정이 다릅니다"; return false;
        }
        best_step_ = r.u64();
        gen=int(r.u32()); phase_=int(r.u32()); cycle_=r.u64(); phase_steps_=r.u64();
        games_ = r.u64(); samples_ = r.u64(); capped_ = r.u64(); search_cursor_ = r.u64();
        seconds_ = double(r.u64()) / 1000000; opt_seconds_ = double(r.u64()) / 1000000;
        search_seconds_=double(r.u64())/1000000;
        self_seconds_ = double(r.u64()) / 1000000;
        last_eval_search_ = double(r.u64()) / 1000000;
        last_keep_ = double(r.u64()) / 1000000;
        has_best_ = r.u32() != 0; best_gen_ = int(r.u32());
        adam_.reset(net->w.size()); adam_.t = r.u64();
        r.f32_array(adam_.m.data(), adam_.m.size()); r.f32_array(adam_.v.data(), adam_.v.size());
        search_adam_.reset(net->search.w.size()); search_adam_.t=r.u64(); r.f32_array(search_adam_.m.data(),search_adam_.m.size());r.f32_array(search_adam_.v.data(),search_adam_.v.size());
        const uint64_t n = r.u64();
        if (!r.ok() || phase_ < 0 || phase_ > 2 || gen < 0
            || n > r.remaining() / (train::PackedSample::BYTES + 20) || n > uint64_t(cfg.buffer)) {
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
            if (!r.ok() || !pieces_ok || s.ep_file > 7 || !known_progress(s) || s.plies_to_end == 0) { *err = "재생 버퍼 정답 오류"; return false; }
            for (auto& c : row.counts) c = r.u32();
            row.progress_sum = r.u64();
            if (!r.ok() || !row.observations() || row.progress_sum > 99 * row.observations()) {
                *err = "포지션 누적 정답 오류"; return false;
            }
            buf_.push_back(std::move(row));
        }
        guard_.best = int(r.u32()) - 1;
        guard_.declines = int(r.u32());
        validated_ = r.u64();
        slots_ = r.u64();
        gate_pending_ = r.u32() != 0;
        gate_.w = int(r.u32()); gate_.d = int(r.u32()); gate_.l = int(r.u32());
        if (guard_.best < -1 || guard_.best > cfg.validation_samples || guard_.declines < 0 || guard_.declines > PuzzleGuard::patience
            || validated_ > search_adam_.t || (phase_ != 0 && buf_.size() != size_t(cfg.buffer))
            || (phase_ == 0 && phase_steps_ != buf_.size())
            || (gate_pending_ && phase_ != 2) || best_step_ > search_adam_.t
            || (phase_ == 1 && frozen()) || (phase_ == 2 && !frozen())
            || (!frozen() && (search_adam_.t || has_best_))
            || (frozen() && adam_.t != 0)
            || (frozen() && search_adam_.t != cycle_*search_goal()
                                             + (phase_ == 2 ? phase_steps_ : 0))
            || slots_ != search_adam_.t * cfg.search_batch
            || gate_.w < 0 || gate_.d < 0 || gate_.l < 0 || uint64_t(gate_.w)+gate_.d+gate_.l > uint64_t(cfg.eval_games)
            || net->search.steps != search_adam_.t
            || phase_steps_ > goal()) {
            *err = "단계별 학습 상태 오류"; return false;
        }
        if (!r.ok() || r.remaining()) { *err = "재생 버퍼 길이 오류"; return false; }
        if (has_best_) {
            auto best = Net::load(best_path(), err);
            if (!best || !(best->cfg == net->cfg) || best->w != net->w || best->search.steps != best_step_) { *err = "최고 망이 누락되었거나 평가망 또는 탐색 스텝이 다릅니다"; return false; }
        }
        return true;
    }
    bool save(std::string* err) const {
        util::BinWriter b;
        net->write(b);
        b.bytes("ZRUN", 4); b.u32(9);
        b.u32(frozen()); b.u32(source_id()); b.u32(eval_id()); b.u32(uint32_t(cfg.buffer));
        b.u32(uint32_t(cfg.batch)); b.u32(uint32_t(cfg.epochs));
        b.u32(uint32_t(cfg.search_batch)); b.u64(search_goal()); b.u64(best_step_);
        b.u32(uint32_t(gen)); b.u32(uint32_t(phase_)); b.u64(cycle_); b.u64(phase_steps_);
        b.u64(games_); b.u64(samples_); b.u64(capped_); b.u64(search_cursor_);
        auto time = [&](double t) { b.u64(uint64_t(std::max(0.0, t) * 1000000)); };
        time(seconds_); time(opt_seconds_);
        time(search_seconds_);
        time(self_seconds_); time(last_eval_search_); time(last_keep_);
        b.u32(uint32_t(has_best_)); b.u32(uint32_t(best_gen_));
        b.u64(adam_.t); b.f32_array(adam_.m.data(), adam_.m.size()); b.f32_array(adam_.v.data(), adam_.v.size());
        b.u64(search_adam_.t);b.f32_array(search_adam_.m.data(),search_adam_.m.size());b.f32_array(search_adam_.v.data(),search_adam_.v.size());
        b.u64(buf_.size());
        for (const ZeroSample& row : buf_) {
            uint8_t o[train::PackedSample::BYTES]; row.sample.write(o); b.bytes(o, sizeof(o));
            for (auto c : row.counts) b.u32(c);
            b.u64(row.progress_sum);
        }
        b.u32(guard_.best + 1); b.u32(guard_.declines);
        b.u64(validated_); b.u64(slots_);
        b.u32(gate_pending_); b.u32(gate_.w); b.u32(gate_.d); b.u32(gate_.l);
        b.u32(util::crc32(b.data()));
        // 평가 전에는 별도 파일로 현재 망을 제공하지만 최고로 검증되었다고 표시하지 않는다.
        if ((!has_best_ && !net->save(best_path())) || !net->save(net_path()) || !util::atomic_save(dir_ + "/state.bin", b.data(), false)) {
            if (err) *err = "저장 실패: " + dir_;
            return false;
        }
        return true;
    }

    // maxSec 은 이번 호출의 추가 시간. 데이터 생성·평가도 전역 시간에 포함된다.
    // 미완결 대국은 버리고 수집분, 섞인 순서와 각 망의 학습 위치를 보존한다.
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
        std::unordered_map<std::string,size_t> positions;
        if (phase_ == 0) {
            for (size_t i = 0; i < buf_.size(); ++i)
                if (!positions.emplace(position_key(buf_[i].sample), i).second) {
                    *err = "중복된 저장 포지션"; return false;
                }
        }
        while (!expired()) {
            if (phase_ == 2) {
                if (cfg.puzzles && train_rows.empty() && !load_puzzles(threads,expired,train_rows,val_rows,err)) {
                    if (expired()) return checkpoint(true);
                    return false;
                }
                // 학습과 검증 사이에 중단되면 같은 가중치로 검증부터 재개한다.
                const bool finished = phase_steps_ == search_goal();
                if (cfg.puzzles && (guard_.best < 0 || validated_ != search_adam_.t) && (finished || phase_steps_ % 100 == 0)) {
                    if (!validate_search(val_rows,expired,out,err)) return expired() ? checkpoint(true) : false;
                    validated_ = search_adam_.t;
                    if (!checkpoint(true)) return false;
                }
                // 긴 탐색 전용 단계에서도 수집 시간과 무관하게 같은 평가망끼리 비교한다.
                if (gate_pending_ || (cfg.eval_minutes > 0 &&
                    (!has_best_ || search_seconds_ - last_eval_search_ >= 60 * cfg.eval_minutes))) {
                    if (!evaluate(threads,out,expired,err)) return false;
                    if (gate_pending_) return checkpoint(true);
                    last_eval_search_ = search_seconds_;
                    if (!checkpoint(true)) return false;
                }
                if (finished) {
                    ++cycle_; phase_ = 0; phase_steps_ = search_cursor_ = 0;
                    buf_.clear();
                    out << "TAE 사이클 완료: " << cycle_ << "\n" << std::flush;
                    if (!checkpoint(true)) return false;
                } else {
                    util::Stopwatch sw;
                    if (!train_search(train_rows,threads,expired,out,err)) return expired() ? checkpoint(true) : false;
                    ++phase_steps_;
                    search_seconds_ += double(sw.elapsed_us()) / 1000000;
                    if (!checkpoint(false)) return false;
                }
                continue;
            }
            util::Stopwatch selfClock;
            if (phase_ == 0) {
                util::Stopwatch sw;
                const int count = std::min(cfg.games_per_gen, int(cfg.buffer - buf_.size()));
                std::vector<std::vector<ZeroSample>> got(static_cast<size_t>(count));
                std::vector<GameStats> stats(got.size());
                std::atomic<int> next{0};
                const std::shared_ptr<const Net> snap = net;
                auto play = [&]() {
                    auto sc = cfg.search_config();
                    Agent full(snap, sc);
                    sc.depth = 1; sc.nodes = sc.time_ms = 0; sc.learned = false;
                    Agent shallow(snap, sc);
                    for (int i; !expired() && (i = next++) < count;) {
                        const uint64_t id = games_ + uint64_t(i);
                        const bool rollout = !frozen() || (id * 37 + 53) % 100 >= uint64_t(cfg.search_percent);
                        stats[i] = play_selfplay_game(rollout ? shallow : full, cfg,
                            (cfg.seed * 1000003 + uint64_t(gen)) * 1000003 + uint64_t(i),
                            got[i], int(id % 5 < 3), expired, false, rollout);
                    }
                };
                run_threads(threads, play);
                int w = 0, d = 0, l = 0, capped = 0, n = 0, material = 0;
                size_t fresh = 0, merged = 0; double plies = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const auto& g = stats[i];
                    if (!g.completed) continue;
                    ++n; material += g.from_random; plies += g.plies;
                    if (g.capped) ++capped; else (g.result > 0 ? w : g.result < 0 ? l : d)++;
                    for (auto& row : got[i]) {
                        const auto key = position_key(row.sample);
                        auto found = positions.find(key);
                        if (found != positions.end()) {
                            buf_[found->second].record(row.sample);
                            ++merged;
                        } else if (buf_.size() < size_t(cfg.buffer)) {
                            positions.emplace(key, buf_.size());
                            row.record(row.sample);
                            buf_.push_back(std::move(row));
                            ++fresh;
                        }
                    }
                }
                if (n == 0) {
                    if (expired()) break;
                    ++gen;  // 불가능한 배치가 같은 시드에서 반복되지 않게 한다.
                    continue;
                }
                ++gen; games_ += uint64_t(n); samples_ += fresh; capped_ += uint64_t(capped);
                phase_steps_ = buf_.size();
                std::ostringstream row;
                row << cycle_ << ',' << gen << ',' << games_ << ',' << samples_ << ',' << double(sw.elapsed_us()) / 1000000
                    << ',' << w << ',' << d << ',' << l << ',' << capped << ',' << material << ',' << n << ',' << plies / n << ',' << buf_.size() << ',' << merged;
                append("log.csv", "cycle,gen,games,samples,play_sec,white_win,draw,black_win,capped,random_material,games_in_batch,avg_plies,buffer,merged", row.str());
                out << "자가대국 수집 " << buf_.size() << "/" << cfg.buffer << "\n";
                if (phase_steps_ == goal()) {
                    positions.clear();
                    shuffle_rows();
                    phase_ = frozen() ? 2 : 1;
                    phase_steps_ = 0;
                    out << "수집 완료: " << (phase_ == 1 ? "평가망" : "전용 탐색망") << " 학습 시작\n" << std::flush;
                }
            } else {
                if (!step(buf_, threads, decay, grad, err)) return false;
                ++phase_steps_;
                if (phase_steps_ % 100 == 0 || phase_steps_ % batches() == 0) {
                    std::ostringstream row;
                    row << cycle_ << ',' << adam_.t << ',' << opt_seconds_ << ',' << gw_.wdl_loss << ',' << gw_.progress_loss
                        << ',' << double(gw_.correct) / std::max(1, gw_.known) << ',' << zero_lr(cfg, adam_.t);
                    append("wdl.csv", "cycle,optimizer_step,optimizer_sec,wdl_ce,progress_mse,wdl_accuracy,next_lr", row.str());
                }
                if (phase_steps_ % batches() == 0) shuffle_rows();
                if (phase_steps_ == goal()) {
                    phase_steps_ = 0;
                    ++cycle_;
                    phase_ = 0;
                    buf_.clear();
                    out << "평가망 버퍼 완료 " << cycle_ << "\n" << std::flush;
                }
            }
            self_seconds_+=double(selfClock.elapsed_us())/1000000;
            if (!expired() && cfg.keep_minutes > 0 && self_seconds_ - last_keep_ >= 60 * cfg.keep_minutes) {
                char f[80];
                std::snprintf(f, sizeof(f), "/nets/step_%012llu.d4", static_cast<unsigned long long>(frozen() ? search_adam_.t : adam_.t));
                if (!net->save(dir_ + f)) { *err = "중간 망 저장 실패"; return false; }
                last_keep_ = self_seconds_;
            }
            if (!checkpoint(phase_steps_ == 0)) return false;
        }
        return checkpoint(true);
    }

    void status(std::ostream& out) const {
        static const char* names[] = {"collect","train_eval","train_search"};
        out<<dir_<<": TAE 사이클 "<<cycle_<<", 단계 "<<names[phase_]<<" "<<phase_steps_<<"/"<<goal()
           <<", 세대 "<<gen<<", 게임 "<<games_<<" (미확정 "<<capped_<<"), 포지션 "<<samples_<<", 버퍼 "<<buf_.size()
           <<", 학습 시간 "<<std::fixed<<std::setprecision(2)<<seconds_/3600<<"시간\n"
           <<"  평가망 "<<net->cfg.d<<"→"<<net->cfg.mlp<<" ("<<net->w.size()<<"개), 탐색망 64→32 ("<<net->search.w.size()<<"개)\n"
           <<"  노드 "<<cfg.search_nodes<<", 깊이 "<<cfg.search_depth<<", 시간 ms "<<cfg.search_time_ms<<", T "<<cfg.temp<<"\n"
           <<"  학습 대상 "<<(frozen() ? "탐색망, 고정 평가망 " + cfg.eval_source : "평가망")
           <<", 평가 가중치 CRC "<<eval_id()<<", 누적 탐색 표본 "<<slots_<<"\n"
           <<"  평가 optimizer step "<<adam_.t<<", 탐색 optimizer step "<<search_adam_.t<<", 퍼즐 "<<(!cfg.puzzles ? "꺼짐" : guard_.stopped() ? "중단" : "학습")
           <<", 다음 lr "<<std::setprecision(8)<<(frozen()?zero_lr(cfg,search_adam_.t)*cfg.search_lr/cfg.lr:zero_lr(cfg,adam_.t))<<", 탐색 자가대국 표본 수 "<<search_cursor_<<"\n  최고: ";
        if (has_best_) out << "세대 " << best_gen_ << ", 탐색 step " << best_step_ << " (SPRT 기준망)";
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
    uint64_t batches() const { return (uint64_t(cfg.buffer) + cfg.batch - 1) / cfg.batch; }
    bool frozen() const { return !cfg.eval_source.empty(); }
    uint32_t source_id() const { return util::crc32(cfg.eval_source.data(),cfg.eval_source.size()); }
    uint32_t eval_id() const { return util::crc32(net->w.data(),net->w.size()*sizeof(float)); }
    uint64_t search_goal() const { return uint64_t(cfg.search_steps); }
    uint64_t goal() const {
        return phase_ == 0 ? uint64_t(cfg.buffer) : phase_ == 1 ? batches() * cfg.epochs : search_goal();
    }
    // Fisher–Yates. 순서 자체를 저장하므로 재개 시 다시 섞지 않는다.
    void shuffle_rows() {
        util::Rng rng(cfg.seed ^ (cycle_ * 1000003 + adam_.t * 7919 + phase_));
        for (size_t n = buf_.size(); n > 1; --n) std::swap(buf_[n-1], buf_[rng.uniform(n)]);
    }
    template <class Container>
    bool step(const Container& data, int threads, const std::vector<uint8_t>& decay, std::vector<float>& grad, std::string* err) {
        util::Stopwatch sw;
        util::Rng rng(cfg.seed ^ (0x5EED0000ULL + adam_.t * 7919));
        const size_t start = (phase_steps_ % batches()) * cfg.batch;
        std::vector<const ZeroSample*> b(std::min(size_t(cfg.batch), data.size() - start));
        std::vector<uint8_t> flip(b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = &data[start+i];
            flip[i] = cfg.mirror && !b[i]->sample.castling() && (rng.next() & 1);
        }
        const double loss = gw_.run(*net, b, flip, threads, grad, cfg.wdl_weight, cfg.progress_weight);
        double g2 = 0;
        for (float g : grad) g2 += double(g) * g;
        const double norm = std::sqrt(g2);
        if (!std::isfinite(norm) || !std::isfinite(loss)) { *err = "기울기가 발산했습니다"; return false; }
        adam_.step(*net, grad, float(norm > 1 ? 1 / norm : 1), zero_lr(cfg, adam_.t), cfg.wd, decay, threads);
        opt_seconds_ += std::max(1e-6, double(sw.elapsed_us()) / 1000000);
        return true;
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
        for (auto* set : {&rows, &val})
            set->erase(std::remove_if(set->begin(), set->end(), [](const auto& x){ return x.policy.empty(); }), set->end());
        if (val.empty()) { *err = "채점 가능한 검증 퍼즐이 없습니다"; return false; }
        if(rows.empty()){*err="증명된 최선수 퍼즐이 없습니다";return false;}
        return true;
    }
    static bool best_move(const ZeroSample& row,Move m){return std::any_of(row.policy.begin(),row.policy.end(),[&](const auto& x){return x.first==m;});}
    static Move chosen_move(Agent& a){int i=a.pick();return i<0?MOVE_NONE:a.scores()[size_t(i)].move;}
    bool train_search(const std::vector<ZeroSample>& rows,int threads,const std::function<bool()>& stop,std::ostream& out,std::string* err) {
        const std::shared_ptr<const Net> frozen = net;
        struct Work {
            bool complete = false, puzzle = false;
            int hit = 0;
            double reward = 0;
            std::vector<float> grad = std::vector<float>(SearchNet::COUNT);
            std::string trace, pvs, deep, signal;
        };
        std::vector<Work> jobs(static_cast<size_t>(cfg.search_batch));
        std::atomic<int> next{0};
        // 스레드 실행 순서와 관계없이 자가대국 표본을 섞인 순서로 읽는다.
        std::vector<size_t> indices(jobs.size());
        uint64_t cursor = search_cursor_;
        for (size_t i = 0; i < jobs.size(); ++i)
            if (!cfg.puzzles || guard_.stopped() || !puzzle_slot(slots_ + i)) indices[i] = cursor++ % buf_.size();
        auto work = [&]() {
            Agent learner(frozen, cfg.search_config()), greedy(frozen, cfg.search_config());
            SearchConfig audit;
            audit.learned = false; audit.depth = 1; audit.nodes = audit.time_ms = 0;
            Agent replies(frozen,audit);
            DeepTeacher teacher;
            DeepTeacher verifier;
            for (int i; !(stop && stop()) && (i = next++) < cfg.search_batch;) {
                Work& job = jobs[size_t(i)];
                util::Rng rng(cfg.seed ^ (0x544145ULL + search_adam_.t * 7919 + uint64_t(i) * 1000003));
                job.puzzle = cfg.puzzles && !guard_.stopped() && puzzle_slot(slots_ + i);
                const size_t index = job.puzzle ? rng.uniform(rows.size()) : indices[i];
                const auto& row = job.puzzle ? rows[index] : buf_[index];
                Position pos; StateInfo si;
                if (!train::unpack(row.sample, pos, si)) return;
                learner.new_game();
                std::vector<SearchChoice> trace;
                learner.evaluate(pos, nullptr, stop, &rng, &trace);
                if (stop && stop()) return;
                const auto proof = learner.proof();
                const int selected = learner.pick();
                if (selected < 0) return;
                const auto& action = learner.scores()[selected];
                const Move final = action.move;
                job.hit = job.puzzle && best_move(row, final);
                // 같은 예산에서 실전 선택을 독립적으로 구한다. 두 탐색은 서로의 트리를 공유하지 않는다.
                greedy.new_game();
                SearchChoice defense;
                greedy.evaluate(pos,nullptr,stop,nullptr,nullptr,&defense);
                const int base = greedy.pick();
                if (base < 0 || (stop && stop())) return;
                const auto& reference = greedy.scores()[base];
                double win = 0, baseline = 0;
                int audit_nodes = 0;
                if (!audit_move(pos,action,replies,stop,win,audit_nodes)) return;
                if (reference.move == final) {
                    // 같은 수라면 어느 쪽이든 발견한 확정 증명을 공유해 동일하게 채점한다.
                    if (reference.proof != ProofStatus::UNKNOWN)
                        win = reference.proof == ProofStatus::WIN ? 1.0 : 0.0;
                    baseline = win;
                } else if (!audit_move(pos,reference,replies,stop,baseline,audit_nodes)) return;
                job.reward = win - baseline;
                int better = -1;
                if (!job.puzzle && proof == ProofStatus::UNKNOWN && greedy.proof() == ProofStatus::UNKNOWN) {
                    const int leader = defense.moves.empty() ? -1 : int(defense.chosen);
                    if (!teacher.find(pos,*frozen,greedy.scores(),base,leader,{},std::numeric_limits<int>::max(),stop,2,leader)) return;
                    const DeepTeacher* active = &teacher;
                    const auto& moves = greedy.scores();
                    int target = teacher.best;
                    // 섞인 표본 20개마다 한 번, 교정 후보는 추가 한 번 검사한다.
                    // 저장한 슬롯을 사용하므로 스레드 수와 재개 시점에 무관하다.
                    const auto slot = (slots_ + i) % 20;
                    if (slot == 0 || (slot == 10 && target != base)) {
                        const bool done = verifier.find(pos,*frozen,moves,base,target,teacher.replies,16384,stop,4,leader);
                        if (stop && stop()) return;
                        std::ostringstream log;
                        log << index << ',' << verifier.nodes << ',' << verifier.evaluations << ','
                            << verifier.hits << ',' << done << ',' << uint16_t(moves[target].move) << ',';
                        if (done) {
                            log << uint16_t(moves[verifier.best].move) << ',' << (target != verifier.best)
                                << ',' << verifier.value;
                            active = &verifier;
                            target = verifier.best;
                        } else log << ",,"; // 중단한 깊이 4의 부분 결과는 폐기한다.
                        job.deep = log.str();
                    }
                    bool taught = false;
                    if (leader >= 0 && active->leaderWin < moves[leader].initialWin)
                        taught = teach_reply(frozen->search,defense,active->replies[leader],
                                             1.f/cfg.search_batch,job.grad);
                    std::ostringstream detail;
                    detail << index << ',' << (active == &teacher ? 2 : 4) << ',' << active->qnodes << ','
                           << (leader < 0 ? 0 : uint16_t(moves[leader].move)) << ','
                           << (leader < 0 ? -1.f : moves[leader].initialWin) << ',' << active->leaderWin << ','
                           << (leader < 0 ? 0 : uint16_t(active->replies[leader])) << ',' << taught << ','
                           << uint16_t(moves[target].move) << ',' << active->value << ',' << active->baseWin;
                    job.signal = detail.str();
                    job.pvs = std::to_string(teacher.nodes) + "," + std::to_string(teacher.value) + ","
                        + std::to_string(uint16_t(moves[teacher.best].move)) + ","
                        + std::to_string(teacher.best != base);
                    // 이미 실전에서 대안을 선택한 경우에도 깊이 1 선두보다 나은 근거를 보존한다.
                    if (leader >= 0 && leader != base && active->value > active->leaderWin) {
                        better = target;
                        teach_choice(frozen->search,moves[target],moves[leader],1.f/cfg.search_batch,job.grad);
                    }
                    if (target != base) {
                        better = target;
                        teach_choice(frozen->search,greedy.scores()[better],reference,
                                     1.f / cfg.search_batch,job.grad);
                    }
                }
                auto optimal = [&](Move m) {
                    if (proof == ProofStatus::WIN) {
                        for (const auto& e : learner.scores()) if (e.move == m) return e.proof == ProofStatus::WIN;
                        return false;
                    }
                    return job.puzzle && best_move(row, m);
                };
                const float weight = 2.f / (std::max<size_t>(1, trace.size()) * cfg.search_batch);
                bool first_root = true;
                for (const auto& c : trace) {
                    if (better >= 0 && first_root && !c.depth && !c.supervised) {
                        first_root = false;
                        const Move target = greedy.scores()[better].move;
                        if (std::find(c.moves.begin(),c.moves.end(),target) != c.moves.end())
                            for (size_t k = 0; k < c.input.size(); ++k)
                                frozen->search.backward(c.input[k], 2.f * (c.prob[k] - float(c.moves[k] == target))
                                                        / cfg.search_batch,job.grad);
                    }
                    const int count = c.depth == 0 ? int(std::count_if(c.moves.begin(), c.moves.end(), optimal)) : 0;
                    for (size_t k = 0; k < c.input.size(); ++k) {
                        const float delta = c.prob[k] - float(k == c.chosen);
                        float dy = c.supervised ? 0.f : float(job.reward) * delta;
                        if (count) dy += c.prob[k] - (optimal(c.moves[k]) ? 1.f / count : 0.f);
                        else if (c.mate) dy += delta;
                        if (dy != 0) frozen->search.backward(c.input[k], weight * dy, job.grad);
                    }
                }
                std::ostringstream tr;
                tr << cycle_ << ',' << search_adam_.t+1 << ',' << job.puzzle << ',' << index << ','
                   << int(proof) << ',' << win << ',' << baseline << ',' << audit_nodes << ','
                   << greedy.nodes() << ',' << uint16_t(reference.move) << ','
                   << job.reward << ',' << learner.nodes() << ',' << uint16_t(final);
                job.trace = tr.str();
                job.complete = true;
            }
        };
        run_threads(std::min(threads,cfg.search_batch),work);
        std::vector<float> grad(SearchNet::COUNT,0.f);int hits=0, puzzles=0; double reward=0;
        for(const Work& job:jobs){
            if(!job.complete){if(!(stop&&stop()))*err="퍼즐 탐색/복원 실패";return false;}
            hits += job.hit; puzzles += job.puzzle; reward += job.reward;
            for(size_t k=0;k<grad.size();++k)grad[k]+=job.grad[k];
        }
        double g2=0;for(float g:grad)g2+=double(g)*g;
        if(!std::isfinite(g2)){*err="탐색망 기울기 발산";return false;}
        std::vector<uint8_t> decay(SearchNet::COUNT,1);
        std::fill_n(decay.begin()+SearchNet::B1,SEARCH_H1,0);std::fill_n(decay.begin()+SearchNet::B2,SEARCH_H2,0);decay[SearchNet::B3]=0;
        const double lr=zero_lr(cfg,search_adam_.t)*cfg.search_lr/cfg.lr;
        search_adam_.step(net->search,grad,float(g2>1?1/std::sqrt(g2):1),lr,cfg.wd,decay,1);
        net->search.steps=search_adam_.t;
        search_cursor_ = cursor;
        slots_ += jobs.size();
        for (const Work& job : jobs) {
            if (!job.signal.empty())
                append("signals.csv","cycle,step,index,depth,qnodes,leader,initial,verified,reply,taught,target,win,base_win",
                       std::to_string(cycle_) + "," + std::to_string(search_adam_.t) + "," + job.signal);
            if (!job.deep.empty())
                append("pvs4.csv","cycle,step,index,nodes,evals,tt_hits,complete,move2,move4,changed,win4",
                       std::to_string(cycle_) + "," + std::to_string(search_adam_.t) + "," + job.deep);
            if (!job.pvs.empty())
                append("pvs.csv","cycle,step,nodes,best_win,best_move,corrected",
                       std::to_string(cycle_) + "," + std::to_string(search_adam_.t) + "," + job.pvs);
            append("search_trace.csv","cycle,step,puzzle,index,proof,worst_win,baseline_win,audit_nodes,baseline_nodes,baseline_move,reward,nodes,move",job.trace);
        }
        std::ostringstream result;
        result << cycle_ << ',' << search_adam_.t << ',' << jobs.size()-puzzles << ',' << puzzles << ',' << hits
               << ',' << reward/jobs.size() << ',' << std::sqrt(g2) << ',' << lr;
        append("search.csv","cycle,step,selfplay,puzzles,puzzle_hits,mean_reward,grad_norm,lr",result.str());
        if ((phase_steps_+1)%50 == 0) out << "탐색 step " << phase_steps_+1 << ", 평균 보상 " << reward/jobs.size() << "\n";
        return true;
    }
    bool validate_search(const std::vector<ZeroSample>& rows, const std::function<bool()>& stop, std::ostream& out, std::string* err) {
        SearchConfig sc=cfg.search_config(),bc=sc;bc.learned=false;Agent a(net,sc),b(net,bc);
        int n=0,hits=0,base=0;uint64_t an=0,bn=0;
        for (const auto& row : rows) {
            if (row.policy.empty()) continue;
            if (stop && stop()) return false;
            Position pos; StateInfo si;
            if (!train::unpack(row.sample,pos,si)) { *err = "검증 퍼즐 복원 실패"; return false; }
            a.new_game(); b.new_game();
            a.evaluate(pos,nullptr,stop); b.evaluate(pos,nullptr,stop);
            if (stop && stop()) return false;
            ++n;
            hits += best_move(row,chosen_move(a)); base += best_move(row,chosen_move(b));
            an += a.nodes(); bn += b.nodes();
        }
        if (!n) { *err = "증명된 검증 퍼즐이 없습니다"; return false; }
        const bool was_stopped = guard_.stopped();
        guard_.observe(hits,n);
        std::ostringstream row;
        row << cycle_ << ',' << search_adam_.t << ',' << n << ',' << hits << ',' << base << ',' << an << ',' << bn
            << ',' << guard_.declines << ',' << guard_.stopped();
        append("search_validation.csv","cycle,step,proved_puzzles,tae_correct,puct_correct,tae_nodes,puct_nodes,declines,stopped",row.str());
        out << "탐색 검증: TAE " << hits << "/" << n << ", PUCT " << base << "/" << n
            << (guard_.stopped() ? " (퍼즐 학습 중단)" : was_stopped ? " (퍼즐 학습 재개)" : "") << "\n" << std::flush;
        return true;
    }

    bool evaluate(int threads, std::ostream& out, const std::function<bool()>& stop, std::string* err) {
        if (!has_best_) {
            if (!net->save(best_path())) { *err = "초기 기준망 저장 실패"; return false; }
            has_best_ = true; best_gen_ = gen; best_step_ = search_adam_.t;
            return true;
        }
        ZeroMatchConfig m;
        m.a.kind = m.b.kind = PlayerSpec::ZERO;
        m.a.net = net; m.b.net = Net::load(best_path(),err);
        if (!m.b.net || m.b.net->w != net->w) { *err = "SPRT 기준 평가망 불일치"; return false; }
        m.a.search = m.b.search = cfg.search_config();
        m.games = 2; m.conc = 1;
        gate_pending_ = false;
        gate_.elo1 = 20;
        // 완결된 흑백 쌍만 순서대로 누적한다. 중단된 쌍은 같은 시드로 재시작한다.
        while (gate_.games() < cfg.eval_games && !gate_.decide()) {
            int n = std::min(threads, (cfg.eval_games - gate_.games()) / 2);
            std::vector<game::SprtState> pairs(static_cast<size_t>(n));
            std::atomic<int> next{0};
            auto play = [&]() {
                auto pair = m;
                const int i = next++;
                pair.seed = cfg.seed + search_adam_.t * 1000003 + gate_.games()/2 + i;
                pairs[i] = run_zero_match(pair, {}, stop);
            };
            run_threads(n,play);
            for (const auto& pair : pairs) {
                if (pair.games() != 2) { gate_pending_ = true; return true; }
                gate_.w += pair.w; gate_.l += pair.l; gate_.d += pair.d;
                if (gate_.decide()) break;
            }
        }
        const int decision = gate_.decide();
        if (decision > 0) {
            if (!net->save(best_path())) { *err = "최고 망 저장 실패"; return false; }
            best_gen_ = gen; best_step_ = search_adam_.t;
        }
        std::ostringstream row;
        row << gen << ',' << gate_.w << ',' << gate_.d << ',' << gate_.l << ',' << gate_.llr() << ',' << decision << ',' << search_adam_.t;
        append("eval.csv","gen,win,draw,loss,llr,decision,search_step",row.str());
        out << "SPRT " << row.str() << "\n";
        gate_ = {};
        return true;
    }

    std::string dir_;
    int phase_ = 0, best_gen_ = 0;
    bool has_best_ = false;
    uint64_t games_ = 0, samples_ = 0, capped_ = 0, search_cursor_ = 0;
    double seconds_ = 0, opt_seconds_ = 0, self_seconds_ = 0, last_eval_search_ = 0, last_keep_ = 0;
    double search_seconds_ = 0;
    uint64_t cycle_=0,phase_steps_=0,best_step_=0;
    ZeroAdam search_adam_;
    PuzzleGuard guard_;
    uint64_t validated_ = 0, slots_ = 0;
    game::SprtState gate_;
    bool gate_pending_ = false;
    ZeroAdam adam_;
    std::deque<ZeroSample> buf_;
    GradWorker gw_;
};

}  // namespace dolus::zero
