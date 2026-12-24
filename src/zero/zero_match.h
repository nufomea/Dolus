// ======================================================================
// Dolus 4 (예비) — src/zero/zero_match.h
// ======================================================================
// 책임: Dolus 4 망과 다른 선수(무작위, Dolus 3)의 대국.
//
// 선수 표기: random | zero:<망.d4>[@<1|2>[x<반복>][t<수당 ms>]] | hce<제한> | nnue:<망.nnue><제한>
//   zero 는 보통 한 수 앞만 본다. @2 = 두 수 앞, @2t200 = 두 수 앞을 수당 200 ms 까지
//   제한: @d<깊이> | @t<수당 ms> | @n<노드>   (예: hce@d1, nnue:nets/dolus.nnue@t1500). 없으면 @d1
//   주의: Dolus 3 은 깊이 1 이어도 정지 탐색(QS)과 체크 연장을 하므로 "한 수 앞만"보다 더 본다.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "agent.h"
#include "../game/match.h"

namespace dolus::zero {

struct PlayerSpec {
    enum Kind { RANDOM, ZERO, ENGINE } kind = RANDOM;
    std::string name = "random";
    std::shared_ptr<const Net> net;
    Lookahead look;
    std::shared_ptr<const eval::Network> nnue;
    search::EngineOptions opt;
    search::SearchLimits limits;
};

inline bool parse_player(const std::string& s, PlayerSpec& p, std::string* err) {
    p = PlayerSpec();
    p.name = s;
    if (s == "random") return true;
    if (s.rfind("zero:", 0) == 0) {
        p.kind = PlayerSpec::ZERO;
        std::string f = s.substr(5);
        if (!Lookahead::split(f, p.look)) {
            if (err) *err = "앞보기는 @<1|2>[x<반복>][t<ms>], t 는 @2 에만: " + s;
            return false;
        }
        p.net = Net::load(f, err);
        return p.net != nullptr;
    }
    p.kind = PlayerSpec::ENGINE;
    const size_t at = s.rfind('@');
    const std::string base = s.substr(0, at);
    p.limits.depth = 1;
    if (at != std::string::npos) {
        long long v = 0;
        try { v = std::stoll(s.substr(std::min(s.size(), at + 2))); } catch (...) {}
        const char k = at + 1 < s.size() ? s[at + 1] : 0;
        if (v <= 0 || (k != 'd' && k != 't' && k != 'n')) {
            if (err) *err = "제한은 @d<깊이>, @t<ms>, @n<노드>: " + s;
            return false;
        }
        p.limits.depth = k == 'd' ? int(v) : 0;
        if (k == 't') p.limits.time_ms = v;
        if (k == 'n') p.limits.nodes = uint64_t(v);
    }
    p.opt.hash_mb = 16;
    if (base == "hce") {
        p.opt.eval_mode = eval::EvalMode::HCE;
        return true;
    }
    if (base.rfind("nnue:", 0) == 0) {
        p.nnue = std::shared_ptr<const eval::Network>(eval::load_network(base.substr(5), err));
        p.opt.eval_mode = eval::EvalMode::NNUE;
        return p.nnue != nullptr;
    }
    if (err) *err = "선수 표기: random | zero:<망.d4> | hce@d1 | nnue:<망.nnue>@t1500 (받은 값 " + s + ")";
    return false;
}

class Player {
public:
    explicit Player(const PlayerSpec& s) : s_(s) {
        if (s.kind == PlayerSpec::ZERO) agent_ = std::make_unique<Agent>(s.net);
        if (s.kind == PlayerSpec::ENGINE) {
            engine_ = std::make_unique<search::Engine>();
            engine_->set_options(s.opt);
            if (s.nnue) engine_->set_fixed_network(s.nnue);
        }
    }
    void new_game() {
        if (engine_) engine_->new_game();
    }
    Move move(game::Game& g, util::Rng& rng) {
        if (agent_) {
            const int i = agent_->decide(g.pos(), s_.look);
            return i < 0 ? MOVE_NONE : agent_->scores()[size_t(i)].move;
        }
        if (engine_) return engine_->go(g.start_fen(), g.moves(), s_.limits).best;
        MoveList<LEGAL> list(g.pos());
        return list.begin()[rng.uniform(list.size())].move;
    }

private:
    PlayerSpec s_;
    std::unique_ptr<Agent> agent_;
    std::unique_ptr<search::Engine> engine_;
};

struct ZeroMatchConfig {
    PlayerSpec a, b;
    int games = 100, conc = 1, opening_plies = 8, max_plies = 300;
    uint64_t seed = 1;
    bool sprt = false;
    game::SprtState params;
    double* ms_per_move = nullptr;  // 있으면 [0] = A, [1] = B 의 수당 평균 시간
};

// A 대 B: 같은 무작위 오프닝을 색을 바꿔 두 판씩. 결과는 A 기준
inline game::SprtState run_zero_match(const ZeroMatchConfig& cfg, const std::function<void(const game::SprtState&)>& onGame = {}) {
    const int pairs = (cfg.games + 1) / 2;
    std::atomic<int> next{0};
    std::atomic<bool> done{false};
    std::mutex mtx;
    game::SprtState st = cfg.params;
    st.w = st.d = st.l = 0;
    std::atomic<long long> us[2] = {{0}, {0}}, cnt[2] = {{0}, {0}};
    auto worker = [&]() {
        Player a(cfg.a), b(cfg.b);
        for (int p; !done && (p = next++) < pairs;) {
            const game::Opening op = game::pair_opening(cfg.seed, p, cfg.opening_plies, false);
            for (int side = 0; side < 2 && !done; ++side) {
                util::Rng rng(cfg.seed * 7919 + uint64_t(p) * 2 + uint64_t(side));
                game::Game g;
                for (Move m : op.moves) g.play(m);
                a.new_game();
                b.new_game();
                while (!g.over()) {
                    if (int(g.ply_count()) >= cfg.max_plies) {
                        g.adjudicate(game::GameResult::DRAW, game::Termination::MAX_PLIES);
                        break;
                    }
                    const bool white = g.pos().side_to_move() == WHITE;
                    Player& pl = white == (side == 0) ? a : b;
                    const int who = white == (side == 0) ? 0 : 1;
                    const auto t0 = std::chrono::steady_clock::now();
                    const Move mv = pl.move(g, rng);
                    us[who] += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
                    ++cnt[who];
                    if (!g.play(mv)) g.adjudicate(white ? game::GameResult::BLACK_WIN : game::GameResult::WHITE_WIN);
                }
                std::lock_guard<std::mutex> lk(mtx);
                if (done) break;
                if (g.result() == game::GameResult::DRAW) ++st.d;
                else ++((g.result() == game::GameResult::WHITE_WIN) == (side == 0) ? st.w : st.l);
                if (onGame) onGame(st);
                if (cfg.sprt && st.decide() != 0) done = true;
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < std::max(1, std::min(cfg.conc, pairs)); ++i) th.emplace_back(worker);
    worker();
    for (std::thread& t : th) t.join();
    if (cfg.ms_per_move)
        for (int i = 0; i < 2; ++i) cfg.ms_per_move[i] = double(us[i]) / 1000 / double(std::max(1LL, cnt[i].load()));
    return st;
}

}  // namespace dolus::zero
