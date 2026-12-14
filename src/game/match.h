// ======================================================================
// Dolus 3.0 — src/game/match.h
// ======================================================================
// 책임: 엔진 대 엔진 대국과 SPRT.
//
// 포함할 내용:
//   - struct MatchConfig { 엔진 A/B 옵션·고정 망, SearchLimits, games, 시작 포지션(무작위 쌍, 색 교대; 표준 또는 Chess960), adjudication }
//   - struct Adjudication / class Adjudicator (점수 기반 조기 판정: 승패·무승부, 양쪽 수 기준)
//   - pair_opening(seed, pair, plies, chess960), play_engine_game(white, black, fen, opening, limits, maxPlies, adj, ...)
//   - struct SprtState { elo0, elo1, alpha, beta; W/D/L; double llr(); Decision decide() }
//   - MatchResult run_match(const MatchConfig&, std::function<void(const MatchProgress&)> on_progress, std::atomic<bool>* stop)
//   - 게임 단위 병렬 (워커별 Engine, threads=1)
//
// 사용처: train/train_loop.h(게이트), test/test_runner.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "game.h"
#include "notation.h"
#include "random_pos.h"
#include "../search/engine.h"
#include "../util/rng.h"

namespace dolus::game {

using namespace core;

// ---------------------------------------------------------------- SPRT (삼항 근사, logistic Elo)
struct SprtState {
    double elo0 = 0.0, elo1 = 10.0, alpha = 0.05, beta = 0.05;
    int w = 0, d = 0, l = 0;  // A 기준

    int games() const { return w + d + l; }
    static double expected(double elo) { return 1.0 / (1.0 + std::pow(10.0, -elo / 400.0)); }
    double lower() const { return std::log(beta / (1.0 - alpha)); }
    double upper() const { return std::log((1.0 - beta) / alpha); }
    // 일반화 SPRT 근사: LLR ≈ N·(s1−s0)·(2·s̄ − s0 − s1) / (2·var)
    double llr() const {
        const double n = games();
        if (n == 0 || w + l == 0 || (w == 0 && d == 0) || (l == 0 && d == 0)) return 0.0;
        const double s = (w + 0.5 * d) / n;
        const double var = (w * (1 - s) * (1 - s) + d * (0.5 - s) * (0.5 - s) + l * s * s) / n;
        if (var <= 0) return 0.0;
        const double s0 = expected(elo0), s1 = expected(elo1);
        return n * (s1 - s0) * (2 * s - s0 - s1) / (2 * var);
    }
    // +1: H1 채택(A 가 elo1 이상 강함), -1: H0 채택, 0: 계속
    int decide() const {
        const double x = llr();
        return x >= upper() ? 1 : x <= lower() ? -1 : 0;
    }
    // 점수율로 본 Elo 차이 (A − B)
    double elo() const {
        const double n = games();
        if (n == 0) return 0.0;
        const double s = std::clamp((w + 0.5 * d) / n, 1e-3, 1 - 1e-3);
        return -400.0 * std::log10(1.0 / s - 1.0);
    }
    // Elo 95% 신뢰 구간 반폭 (삼항 분산, 정규 근사). 게임이 없거나 분산이 0 이면 0
    double elo_error95() const {
        const double n = games();
        if (n < 2) return 0.0;
        const double s = (w + 0.5 * d) / n;
        const double var = (w * (1 - s) * (1 - s) + d * (0.5 - s) * (0.5 - s) + l * s * s) / n;
        if (var <= 0) return 0.0;
        auto e = [](double x) {
            x = std::clamp(x, 1e-3, 1 - 1e-3);
            return -400.0 * std::log10(1.0 / x - 1.0);
        };
        const double h = 1.959964 * std::sqrt(var / n);
        return 0.5 * (e(s + h) - e(s - h));
    }
};

// ---------------------------------------------------------------- 조기 판정 (DESIGN §6.4)
// 점수는 "그 수를 둔 쪽이 탐색한 루트 점수"를 백 기준으로 바꿔 매 ply 넣는다.
//   승패: 최근 2·win_moves ply(양쪽이 각각 win_moves 번)의 점수가 모두 같은 부호로 |score| > win_score
//   무승부: 게임 ply ≥ draw_min_ply 인 점수만 세어, 최근 2·draw_moves ply 가 모두 |score| < draw_score
struct Adjudication {
    bool enabled = false;
    int win_score = 1500, win_moves = 5;
    int draw_score = 10, draw_moves = 10, draw_min_ply = 80;
};

class Adjudicator {
public:
    explicit Adjudicator(const Adjudication& a) : a_(a) {}
    // whiteScore: 백 기준 점수, ply: 그 점수를 낸 탐색 시점의 게임 ply (이번 게임에서 둔 수의 개수).
    // 반환: 판정 결과 (ONGOING = 계속)
    GameResult push(int whiteScore, int ply) {
        if (!a_.enabled) return GameResult::ONGOING;
        if (whiteScore > a_.win_score) winRun_ = winRun_ > 0 ? winRun_ + 1 : 1;
        else if (whiteScore < -a_.win_score) winRun_ = winRun_ < 0 ? winRun_ - 1 : -1;
        else winRun_ = 0;
        if (ply >= a_.draw_min_ply && std::abs(whiteScore) < a_.draw_score) ++drawRun_;
        else drawRun_ = 0;
        if (winRun_ >= 2 * a_.win_moves) return GameResult::WHITE_WIN;
        if (-winRun_ >= 2 * a_.win_moves) return GameResult::BLACK_WIN;
        if (drawRun_ >= 2 * a_.draw_moves) return GameResult::DRAW;
        return GameResult::ONGOING;
    }

private:
    Adjudication a_;
    int winRun_ = 0, drawRun_ = 0;
};

struct MatchConfig {
    std::string nameA = "A", nameB = "B";
    search::EngineOptions a, b;
    std::shared_ptr<const eval::Network> net_a, net_b;  // 지정하면 그 엔진의 NNUE 망을 고정 (망 비교)
    search::SearchLimits limits;  // 수당 제한 (양쪽 같음)
    int games = 100;              // 최대 게임 수 (짝수로 올림: 오프닝마다 색을 바꿔 두 판)
    int opening_plies = 8;        // 무작위 합법수로 만드는 오프닝 길이
    bool chess960 = false;        // 켜면 Chess960 배치(960개 중 무작위)에서 오프닝을 만든다
    Adjudication adj;             // 조기 판정 (기본 끔)
    int max_plies = 300;          // 넘으면 무승부
    int concurrency = 1;          // 동시에 두는 게임 수 (게임마다 쓰레드 1개)
    uint64_t seed = 1;
    bool sprt = false;            // 켜면 판정이 나는 즉시 멈춤
    SprtState sprt_params;
};

struct MatchProgress {
    SprtState state;
    int pairs_done = 0;
    std::string last_game;  // "A-B 1-0 (체크메이트, 87수)"
};

// 결정적 무작위 오프닝: 시작 포지션에서 합법수를 무작위로 둔다. 게임이 끝나면 다시 만든다.
inline std::vector<Move> random_opening(uint64_t seed, int plies) {
    util::Rng rng(seed);
    for (int attempt = 0; attempt < 100; ++attempt) {
        Game g;
        std::vector<Move> moves;
        for (int i = 0; i < plies && !g.over(); ++i) {
            MoveList<LEGAL> list(g.pos());
            const Move m = list.begin()[rng.uniform(list.size())].move;
            g.play(m);
            moves.push_back(m);
        }
        if (!g.over() && has_legal_move(g.pos())) return moves;
    }
    return {};
}

// 쌍 p 의 시작 포지션 (FEN + 오프닝 수). 결정적.
//   chess960 = false: 표준 시작 + 무작위 plies 수 (오프닝 수 목록으로)
//   chess960 = true : 960 배치 + 무작위 plies 수 (그 결과 FEN, 수 목록은 비움)
struct Opening {
    std::string fen = StartFEN;
    std::vector<Move> moves;
};
inline Opening pair_opening(uint64_t seed, int pair, int plies, bool chess960) {
    Opening o;
    const uint64_t s = seed * 1000003ULL + uint64_t(pair);
    if (chess960) {
        util::Rng rng(s ^ 0x960960960ULL);
        if (chess960_opening_fen(rng, plies, o.fen)) return o;
        o.fen = StartFEN;
    }
    o.moves = random_opening(s, plies);
    return o;
}

// 한 판: white/black 엔진, 시작 FEN + 오프닝 이후 끝까지. 반환: 백 기준 결과
inline GameResult play_engine_game(search::Engine& white, search::Engine& black, const std::string& fen,
                                   const std::vector<Move>& opening, const search::SearchLimits& limits, int maxPlies,
                                   const Adjudication& adj, Termination* term = nullptr, int* plies = nullptr) {
    Game g;
    if (!g.start(fen)) g.start(StartFEN);
    for (Move m : opening) g.play(m);
    white.new_game();
    black.new_game();
    Adjudicator judge(adj);
    int played = 0;
    while (!g.over()) {
        if (int(g.ply_count()) >= maxPlies) {
            g.adjudicate(GameResult::DRAW, Termination::MAX_PLIES);
            break;
        }
        const Color stm = g.pos().side_to_move();
        search::Engine& e = stm == WHITE ? white : black;
        const search::SearchResult r = e.go(g.start_fen(), g.moves(), limits);
        if (!r.ok || r.best == MOVE_NONE || !g.play(r.best)) {  // 엔진 오류는 패배 처리
            g.adjudicate(stm == WHITE ? GameResult::BLACK_WIN : GameResult::WHITE_WIN);
            break;
        }
        const GameResult j = judge.push(stm == WHITE ? r.score_stm : -r.score_stm, played++);
        if (j != GameResult::ONGOING && !g.over()) {
            g.adjudicate(j, Termination::ADJUDICATION);
            break;
        }
    }
    if (term) *term = g.termination();
    if (plies) *plies = int(g.ply_count());
    return g.result();
}

// 기존 호출 형태 (표준 시작 + 오프닝 수, 조기 판정 없음)
inline GameResult play_engine_game(search::Engine& white, search::Engine& black, const std::vector<Move>& opening,
                                   const search::SearchLimits& limits, int maxPlies, Termination* term = nullptr,
                                   int* plies = nullptr) {
    return play_engine_game(white, black, StartFEN, opening, limits, maxPlies, Adjudication{}, term, plies);
}

// A 대 B. 오프닝마다 A 백 / A 흑 두 판. 게임 단위 병렬.
inline SprtState run_match(const MatchConfig& cfg, const std::function<void(const MatchProgress&)>& onProgress = {},
                           std::atomic<bool>* stop = nullptr) {
    const int pairs = (cfg.games + 1) / 2;
    std::atomic<int> nextPair{0};
    std::atomic<bool> done{false};
    std::mutex mtx;
    MatchProgress prog;
    prog.state = cfg.sprt_params;
    prog.state.w = prog.state.d = prog.state.l = 0;

    auto worker = [&]() {
        auto ea = std::make_unique<search::Engine>();
        auto eb = std::make_unique<search::Engine>();
        ea->set_options(cfg.a);
        eb->set_options(cfg.b);
        if (cfg.net_a) ea->set_fixed_network(cfg.net_a);
        if (cfg.net_b) eb->set_fixed_network(cfg.net_b);
        while (!done && !(stop && *stop)) {
            const int p = nextPair++;
            if (p >= pairs) break;
            const Opening op = pair_opening(cfg.seed, p, cfg.opening_plies, cfg.chess960);
            for (int side = 0; side < 2 && !done; ++side) {
                const bool aWhite = side == 0;
                Termination t = Termination::NONE;
                int plies = 0;
                const GameResult r = aWhite ? play_engine_game(*ea, *eb, op.fen, op.moves, cfg.limits, cfg.max_plies, cfg.adj, &t, &plies)
                                            : play_engine_game(*eb, *ea, op.fen, op.moves, cfg.limits, cfg.max_plies, cfg.adj, &t, &plies);
                std::lock_guard<std::mutex> lk(mtx);
                if (done) break;  // SPRT 판정 이후에 끝난 게임은 집계하지 않는다 (판정 시점 결과 고정)
                const bool whiteWon = r == GameResult::WHITE_WIN, blackWon = r == GameResult::BLACK_WIN;
                if ((whiteWon && aWhite) || (blackWon && !aWhite)) ++prog.state.w;
                else if (whiteWon || blackWon) ++prog.state.l;
                else ++prog.state.d;
                prog.last_game = (aWhite ? cfg.nameA + "-" + cfg.nameB : cfg.nameB + "-" + cfg.nameA) + " "
                               + (whiteWon ? "1-0" : blackWon ? "0-1" : "1/2-1/2") + " (" + termination_name(t) + ", "
                               + std::to_string(plies) + " ply)";
                if (side == 1) ++prog.pairs_done;
                if (onProgress) onProgress(prog);
                if (cfg.sprt && prog.state.decide() != 0) done = true;
            }
        }
    };

    const int n = std::max(1, std::min(cfg.concurrency, pairs));
    std::vector<std::thread> threads;
    for (int i = 1; i < n; ++i) threads.emplace_back(worker);
    worker();
    for (std::thread& t : threads) t.join();
    return prog.state;
}

}  // namespace dolus::game
