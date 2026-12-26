// ======================================================================
// Dolus 3 — src/game/review.h
// ======================================================================
// 책임: 기보 평가 (review). 모든 포지션을 깊이 기준으로 평가하고, 수마다 기호를 붙여 JSON·PGN 으로 낸다.
//
// 포함할 내용:
//   - enum class MoveMark { NONE, FORCED, BLUNDER, BRILLIANT, ONLY, DUBIOUS, MISS, MISTAKE } (우선순위 순)
//   - struct ReviewConfig (깊이·기준값), struct MarkInput, MoveMark classify_move(MarkInput, ReviewConfig)
//   - bool is_sacrifice(Position&, Move, Value margin) (착수 뒤 상대가 잡을 수 있는 내 기물의 교환 손익)
//   - struct ReviewPosition / ReviewMove / GameReview, GameReview review_game(PgnGame, Engine& deep, Engine& shallow, cfg, progress)
//   - std::string review_json(...), std::string review_pgn(...), eval_text(Value white)
//
// 기준 (docs/REVIEW.md): 점수는 둔 쪽 기준, 1점 = 100cp.
//   손해 L = 최선수 값 − 둔 수 값 (최선수를 뒀으면 0). 깊은 탐색 = cfg.depth, 낮은 탐색 = cfg.shallow.
//   >  강제수: 합법수가 하나뿐
//   ?? 블런더: L ≥ 2
//   !! 탁월수: 희생이면서 L ≤ 0.5, 또는 낮은 탐색에서 손해 ≥ 0.5 였는데 깊은 탐색의 최선수 (메이트가 끼면 이 둘째 조건은 쓰지 않음)
//   !  유일수: 최선수이고 2번째로 좋은 수보다 1 이상 높음 (되잡기·손해 없는 잡기는 제외)
//   !? 애매한 수: 낮은 탐색에서 L ≤ 0.25 였는데 깊은 탐색에서 0.25 ≤ L ≤ 1 로 커짐
//   ?! 놓친 수: L ≥ 0.5 이고 착수 뒤 평가가 내 이전 차례 평가와 0.5 미만 차이
//   ?  실수: L ≥ 1
//   메이트가 새로 생기거나 없어질 때만 메이트 규칙, 메이트가 이어지면 ??·?·?!·!? 는 붙이지 않는다.
//
// 사용처: cli/review_cli.h, test/unit_tests.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../core/movegen.h"
#include "../search/engine.h"
#include "../util/timer.h"
#include "../util/version.h"
#include "game.h"
#include "notation.h"
#include "pgn.h"

namespace dolus::game {

using namespace core;

// 우선순위 순서 (앞이 높다)
enum class MoveMark { NONE, FORCED, BLUNDER, BRILLIANT, ONLY, DUBIOUS, MISS, MISTAKE };

inline const char* mark_symbol(MoveMark m) {
    switch (m) {
    case MoveMark::FORCED: return ">";
    case MoveMark::BLUNDER: return "??";
    case MoveMark::BRILLIANT: return "!!";
    case MoveMark::ONLY: return "!";
    case MoveMark::DUBIOUS: return "!?";
    case MoveMark::MISS: return "?!";
    case MoveMark::MISTAKE: return "?";
    default: return "";
    }
}
inline const char* mark_name(MoveMark m) {
    switch (m) {
    case MoveMark::FORCED: return "강제수";
    case MoveMark::BLUNDER: return "블런더";
    case MoveMark::BRILLIANT: return "탁월수";
    case MoveMark::ONLY: return "유일수";
    case MoveMark::DUBIOUS: return "애매한 수";
    case MoveMark::MISS: return "놓친 수";
    case MoveMark::MISTAKE: return "실수";
    default: return "";
    }
}
// PGN NAG. 유일수 = $7 (forced move: all others lose quickly), 강제수 = $8 (singular move: no reasonable alternatives)
inline int mark_nag(MoveMark m) {
    switch (m) {
    case MoveMark::FORCED: return 8;
    case MoveMark::BLUNDER: return 4;
    case MoveMark::BRILLIANT: return 3;
    case MoveMark::ONLY: return 7;
    case MoveMark::DUBIOUS: return 5;
    case MoveMark::MISS: return 6;
    case MoveMark::MISTAKE: return 2;
    default: return 0;
    }
}
inline MoveMark stronger(MoveMark a, MoveMark b) {
    if (a == MoveMark::NONE) return b;
    if (b == MoveMark::NONE) return a;
    return int(a) < int(b) ? a : b;
}

struct ReviewConfig {
    int depth = 20;    // 깊은 탐색 (모든 포지션)
    int shallow = 6;   // 낮은 탐색
    // 기준값 (cp)
    Value blunder = 200, mistake = 100, miss = 50, miss_same = 50;
    Value dubious_shallow = 25, dubious_lo = 25, dubious_hi = 100;
    Value brilliant_sac = 50, brilliant_deep = 50, only_gap = 100;
    Value sacrifice = 50;  // 교환 손익이 −이 값보다 나쁘면 희생
    // 메이트 규칙 (수 단위, 반수 아님)
    int own_mate_blunder = 3;   // 내 메이트를 놓침: N ≤ 이 값이면 블런더
    int own_mate_none = 8;      // N ≥ 이 값이면 일반 기준만 (해당 없으면 기호 없음). 그 사이는 블런더 아니면 실수
    int found_mate = 8;         // 새로 N ≥ 이 값 메이트를 만들면 탁월수
    int allow_mate_blunder = 4; // 상대에게 메이트 허용: N ≤ 이 값이면 블런더
    int allow_mate_mistake = 8; // N ≤ 이 값이면 실수, 그보다 길면 기호 없음
};

inline bool is_mate_score(Value v) { return std::abs(v) >= MATE_IN_MAX_PLY && std::abs(v) <= VALUE_MATE; }
// 차례 기준 점수 → 메이트까지 수 (차례인 쪽이 메이트하면 양수, 당하면 음수). UCI 'score mate' 와 같다
inline int mate_moves(Value v) {
    const int plies = VALUE_MATE - std::abs(v);
    return v > 0 ? (plies + 1) / 2 : -(plies / 2);
}

// 한 수를 판정하는 데 필요한 값 (모두 둔 쪽 기준 cp)
struct MarkInput {
    int legal = 2;                // 착수 전 합법수 개수
    Value before = 0;             // 착수 전 포지션의 깊은 평가 = 최선수 값
    Value after = 0;              // 둔 수의 깊은 값 (착수 후 포지션 평가의 부호 반대)
    bool played_best = false;     // 둔 수 == 깊은 탐색의 최선수
    Value shallow_best = 0;       // 낮은 탐색의 최선수 값
    Value shallow_played = 0;     // 낮은 탐색에서 둔 수의 값
    bool has_prev = false;        // 내 이전 차례 평가가 있는가
    Value prev_mine = 0;          // 내 이전 차례(상대가 두기 전) 포지션 평가
    bool sacrifice = false;
    bool has_second = false;      // 2번째로 좋은 수 값을 구했는가 (최선수를 뒀을 때)
    Value second = 0;
    bool capture_trade = false;   // 되잡기 또는 손해 없는 잡기(SEE ≥ 0: 공짜 기물·같은 교환) → 유일수를 붙이지 않음
    // 내 메이트를 놓쳤을 때: 메이트가 없는 수 중 최선수와 비교
    bool has_ref = false;
    Value ref = 0, ref_shallow = 0;
    bool played_ref_best = false;
};

namespace review_detail {

// 메이트가 끼지 않은 일반 기준. deepBrilliant = "깊게 보면 좋은 수" 탁월수 조건을 쓸지
inline MoveMark general(Value best, Value played, bool playedBest, Value sBest, Value sPlayed, const MarkInput& in,
                        const ReviewConfig& c, bool deepBrilliant, bool allowOnly) {
    const Value L = playedBest ? 0 : std::max<Value>(0, best - played);
    const Value L6 = std::max<Value>(0, sBest - sPlayed);
    if (L >= c.blunder) return MoveMark::BLUNDER;
    if (in.sacrifice && L <= c.brilliant_sac) return MoveMark::BRILLIANT;
    // 낮게 보면 안 좋은데 깊게 보면 좋은 수: 낮은 탐색에서는 그 깊이의 최선수보다 0.5 이상 낮았는데 깊은 탐색에서는 최선수
    if (deepBrilliant && playedBest && !is_mate_score(sPlayed) && !is_mate_score(sBest) && L6 >= c.brilliant_deep)
        return MoveMark::BRILLIANT;
    if (allowOnly && playedBest && in.has_second && !in.capture_trade && best - in.second >= c.only_gap)
        return MoveMark::ONLY;
    if (L6 <= c.dubious_shallow && L >= c.dubious_lo && L <= c.dubious_hi && L > L6) return MoveMark::DUBIOUS;
    if (L >= c.miss && in.has_prev && std::abs(played - in.prev_mine) < c.miss_same) return MoveMark::MISS;
    if (L >= c.mistake) return MoveMark::MISTAKE;
    return MoveMark::NONE;
}

}  // namespace review_detail

inline MoveMark classify_move(const MarkInput& in, const ReviewConfig& c) {
    if (in.legal <= 1) return MoveMark::FORCED;
    const bool winBefore = in.before >= MATE_IN_MAX_PLY, winAfter = in.after >= MATE_IN_MAX_PLY;
    const bool lossBefore = in.before <= -MATE_IN_MAX_PLY, lossAfter = in.after <= -MATE_IN_MAX_PLY;
    if (!winBefore && !winAfter && !lossBefore && !lossAfter)
        return review_detail::general(in.before, in.after, in.played_best, in.shallow_best, in.shallow_played, in, c,
                                      true, true);

    // ---- 메이트가 낀 경우
    MoveMark m = MoveMark::NONE;
    if (winBefore && !winAfter) {  // 내 메이트를 놓침
        const int n = mate_moves(in.before);
        if (n <= c.own_mate_blunder) m = MoveMark::BLUNDER;
        else if (in.has_ref) {
            const MoveMark g = review_detail::general(in.ref, in.after, in.played_ref_best, in.ref_shallow,
                                                      in.shallow_played, in, c, !lossAfter, false);
            if (n < c.own_mate_none) m = g == MoveMark::BLUNDER ? MoveMark::BLUNDER : MoveMark::MISTAKE;
            else m = g;
        } else if (n < c.own_mate_none) m = MoveMark::MISTAKE;
    }
    if (!lossBefore && lossAfter) {  // 상대에게 메이트 허용 (착수 후 상대가 메이트까지 n 수)
        const int n = mate_moves(-in.after);
        m = stronger(m, n <= c.allow_mate_blunder ? MoveMark::BLUNDER
                        : n <= c.allow_mate_mistake ? MoveMark::MISTAKE : MoveMark::NONE);
    }
    if (!winBefore && winAfter) {  // 메이트를 새로 만듦 (착수 후 상대가 메이트당하기까지 n 수)
        const int n = -mate_moves(-in.after);
        if (n >= c.found_mate) m = stronger(m, MoveMark::BRILLIANT);
    }
    // 이어지는 메이트·그 밖: 손해 기호는 없고 희생 탁월수·유일수만
    const Value L = in.played_best ? 0 : std::max<Value>(0, in.before - in.after);
    if (in.sacrifice && L <= c.brilliant_sac) m = stronger(m, MoveMark::BRILLIANT);
    if (in.played_best && in.has_second && !in.capture_trade && in.before - in.second >= c.only_gap)
        m = stronger(m, MoveMark::ONLY);
    return m;
}

// SEE 값 (교환을 끝까지 했을 때 잡는 쪽의 이득). see_ge 를 이분 탐색한다
inline Value see_value(const Position& pos, Move m) {
    if (is_ep(m)) return PieceValue[PAWN];
    if (is_promotion(m)) {
        const Piece cap = pos.piece_on(to_sq(m));
        return (cap != NO_PIECE ? PieceValue[type_of(cap)] : 0) + PieceValue[promotion_type(m)] - PieceValue[PAWN];
    }
    Value lo = -2 * PieceValue[QUEEN], hi = 2 * PieceValue[QUEEN];  // see_ge(lo) 참, see_ge(hi+1) 거짓
    if (!pos.see_ge(m, lo)) return lo;
    while (lo < hi) {
        const Value mid = lo + (hi - lo + 1) / 2;
        if (pos.see_ge(m, mid)) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// 차례인 쪽이 지금 폰이 아닌 기물을 잡아서 얻을 수 있는 최대 교환 이득 (폰만 걸린 경우는 희생으로 보지 않음)
inline Value piece_capture_threat(const Position& pos) {
    Value t = 0;
    for (const ExtMove& em : MoveList<LEGAL>(pos)) {
        if (!is_capture(em.move) || is_ep(em.move)) continue;
        const Piece victim = pos.piece_on(to_sq(em.move));
        if (victim == NO_PIECE || type_of(victim) == PAWN) continue;
        t = std::max(t, see_value(pos, em.move));
    }
    return t;
}

// 희생: 이 수로 얻은 기물 점수 − 착수 직후 상대가 폰이 아닌 기물을 잡아 얻을 수 있는 최대 교환 이득 < −margin.
// 이미 걸려 있던 기물을 내버려 두고 다른 수를 둔 경우도 희생으로 본다. 폰만 내주는 경우는 희생이 아니다.
inline bool is_sacrifice(Position& pos, Move m, Value margin) {
    Value gain = 0;
    if (is_ep(m)) gain = PieceValue[PAWN];
    else if (is_capture(m) && pos.piece_on(to_sq(m)) != NO_PIECE) gain = PieceValue[type_of(pos.piece_on(to_sq(m)))];
    if (is_promotion(m)) gain += PieceValue[promotion_type(m)] - PieceValue[PAWN];
    StateInfo st;
    pos.do_move(m, st);
    const Value threat = piece_capture_threat(pos);
    pos.undo_move(m);
    return gain - threat < -margin;
}

// ---------------------------------------------------------------- 평가치 문자열
// 백 기준 점수 문자열: +0.25, -1.30, M8(백이 8수 메이트), -M8(흑이 메이트), 끝난 메이트는 #
inline std::string eval_text(Value white) {
    if (is_mate_score(white)) {
        const int m = mate_moves(white);
        if (m == 0) return "#";
        return std::string(m > 0 ? "M" : "-M") + std::to_string(std::abs(m));
    }
    char b[32];
    std::snprintf(b, sizeof b, "%+.2f", white / 100.0);
    return b;
}

// ---------------------------------------------------------------- 결과 구조
struct ReviewPosition {
    std::string fen;
    Value score = 0;            // 차례 기준
    Color stm = WHITE;
    bool terminal = false;      // 탐색하지 않은 끝난 포지션 (메이트·스테일메이트·무승부 규칙)
    int depth = 0;
    Move best = MOVE_NONE;
    std::vector<Move> pv;
    std::string best_san, pv_san;
    std::vector<std::string> pv_list;
    Value white() const { return stm == WHITE ? score : -score; }
};

struct ReviewMove {
    int ply = 0;                // 1부터
    Color mover = WHITE;
    Move move = MOVE_NONE;
    std::string san, uci;
    MoveMark mark = MoveMark::NONE;
    bool sacrifice = false;
    bool played_best = false;
    Value loss = 0;             // 손해 (cp, 둔 쪽 기준, 메이트가 끼면 0)
    MarkInput input;            // 판정에 쓴 값 (디버깅·JSON)
    Move second = MOVE_NONE;    // 2번째로 좋은 수 (최선수를 뒀을 때만 구함)
    std::string second_san;
};

struct GameReview {
    PgnGame game;
    std::vector<ReviewPosition> pos;  // pos[0] = 시작, pos[k] = k 수 뒤
    std::vector<ReviewMove> moves;
    ReviewConfig cfg;
    double seconds = 0;
};

using ReviewProgress = std::function<void(const std::string&)>;

namespace review_detail {

inline search::SearchLimits depth_limits(int depth, std::vector<Move> exclude = {}) {
    search::SearchLimits l;
    l.depth = depth;
    l.exclude_root = std::move(exclude);
    return l;
}

inline std::vector<Move> prefix(const std::vector<Move>& v, size_t n) { return std::vector<Move>(v.begin(), v.begin() + n); }

}  // namespace review_detail

// 한 판 평가. deep: 깊은 탐색용 (TT 유지), shallow: 낮은 탐색용 (포지션마다 TT 비움 → 깊은 결과가 섞이지 않게)
inline GameReview review_game(const PgnGame& g, search::Engine& deep, search::Engine& shallow, const ReviewConfig& cfg,
                              const ReviewProgress& progress = {}) {
    using namespace review_detail;
    GameReview R;
    R.game = g;
    R.cfg = cfg;
    if (!g.error.empty() && g.moves.empty()) return R;
    util::Stopwatch sw;
    const size_t n = g.moves.size();

    // 1) 모든 포지션 깊은 평가
    Game game;
    game.start(g.start_fen);
    deep.new_game();
    for (size_t k = 0; k <= n; ++k) {
        if (k > 0) game.play(g.moves[k - 1]);
        ReviewPosition P;
        Position& pos = game.pos();
        P.fen = pos.fen();
        P.stm = pos.side_to_move();
        if (game.over() || !has_legal_move(pos)) {
            P.terminal = true;
            P.score = (!has_legal_move(pos) && pos.checkers()) ? -VALUE_MATE : VALUE_DRAW;
        } else {
            const search::SearchResult r = deep.go(g.start_fen, prefix(g.moves, k), depth_limits(cfg.depth));
            P.score = r.score_stm;
            P.best = r.best;
            P.depth = r.last.depth;
            P.pv = r.last.pv.empty() ? std::vector<Move>{r.best} : r.last.pv;
            if (P.pv.empty() || P.pv[0] != r.best) P.pv = {r.best};
            P.best_san = to_san(pos, r.best);
            P.pv_san = pv_to_san(pos, P.pv, true);
            {
                Position& q = pos;
                std::vector<StateInfo> st(P.pv.size());
                size_t done = 0;
                for (size_t i = 0; i < P.pv.size(); ++i) {
                    if (!q.is_pseudo_legal(P.pv[i]) || !q.is_legal(P.pv[i])) break;
                    P.pv_list.push_back(to_san(q, P.pv[i]));
                    q.do_move(P.pv[i], st[i]);
                    ++done;
                }
                for (size_t i = done; i-- > 0;) q.undo_move(P.pv[i]);
            }
        }
        if (progress) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "포지션 %zu/%zu  깊이 %d  평가 %s  최선 %s  (%.0f초)", k, n, P.depth,
                          eval_text(P.white()).c_str(), P.terminal ? "-" : P.best_san.c_str(), sw.elapsed_ms() / 1000.0);
            progress(buf);
        }
        R.pos.push_back(std::move(P));
    }

    // 2) 수마다 판정
    Game g2;
    g2.start(g.start_fen);
    for (size_t k = 0; k < n; ++k) {
        Position& pos = g2.pos();
        const ReviewPosition& P = R.pos[k];
        const ReviewPosition& Q = R.pos[k + 1];
        ReviewMove M;
        M.ply = int(k) + 1;
        M.mover = pos.side_to_move();
        M.move = g.moves[k];
        M.san = g.san[k];
        M.uci = to_uci(M.move);
        MarkInput& in = M.input;
        in.legal = count_legal(pos);
        in.before = P.score;
        in.after = -Q.score;
        in.played_best = M.move == P.best;
        // 최선수를 뒀으면 둔 수의 값 = 최선수 값 (다음 포지션을 다시 탐색한 차이는 손해로 치지 않음). 메이트 판정은 실제 값으로
        if (in.played_best && !is_mate_score(in.before) && !is_mate_score(in.after)) in.after = in.before;
        in.has_prev = k >= 2;
        if (in.has_prev) in.prev_mine = R.pos[k - 2].score;
        M.sacrifice = in.sacrifice = is_sacrifice(pos, M.move, cfg.sacrifice);
        // 되잡기(상대가 방금 잡은 칸에서 잡기)나 손해 없는 잡기(공짜 기물·같은 교환)에는 유일수를 붙이지 않는다
        in.capture_trade = is_capture(M.move)
                        && ((k > 0 && is_capture(g.moves[k - 1]) && to_sq(g.moves[k - 1]) == to_sq(M.move))
                            || see_value(pos, M.move) >= 0);

        if (in.legal > 1) {
            // 낮은 탐색 (TT 를 비워 깊은 결과가 섞이지 않게)
            shallow.clear_hash();
            const search::SearchResult s = shallow.go(g.start_fen, prefix(g.moves, k), depth_limits(cfg.shallow));
            in.shallow_best = s.score_stm;
            if (s.best == M.move) in.shallow_played = s.score_stm;
            else if (Q.terminal) in.shallow_played = -Q.score;
            else in.shallow_played = -shallow.go(g.start_fen, prefix(g.moves, k + 1), depth_limits(cfg.shallow - 1)).score_stm;

            // 유일수: 최선수를 뺀 깊은 탐색
            if (in.played_best) {
                const search::SearchResult s2 = deep.go(g.start_fen, prefix(g.moves, k), depth_limits(cfg.depth, {P.best}));
                in.has_second = true;
                in.second = s2.score_stm;
                M.second = s2.best;
                M.second_san = s2.best != MOVE_NONE ? to_san(pos, s2.best) : "";
            }
            // 내 메이트를 놓침: 메이트가 없는 수 중 최선수 (메이트를 잇는 수를 하나씩 빼며 찾는다)
            if (in.before >= MATE_IN_MAX_PLY && in.after < MATE_IN_MAX_PLY) {
                std::vector<Move> ex = {P.best};
                for (int t = 0; t < 16 && int(ex.size()) < in.legal; ++t) {
                    const search::SearchResult r = deep.go(g.start_fen, prefix(g.moves, k), depth_limits(cfg.depth, ex));
                    if (r.score_stm >= MATE_IN_MAX_PLY && r.best != M.move) {
                        ex.push_back(r.best);
                        continue;
                    }
                    in.has_ref = true;
                    in.ref = r.score_stm;
                    in.played_ref_best = r.best == M.move;
                    shallow.clear_hash();
                    in.ref_shallow = shallow.go(g.start_fen, prefix(g.moves, k), depth_limits(cfg.shallow, ex)).score_stm;
                    break;
                }
            }
        }
        M.played_best = in.played_best;
        M.mark = classify_move(in, cfg);
        M.loss = (is_mate_score(in.before) || is_mate_score(in.after) || in.played_best) ? 0
                                                                                        : std::max<Value>(0, in.before - in.after);
        if (progress) progress(std::to_string(1 + (M.ply - 1) / 2) + (M.mover == WHITE ? ". " : "... ") + M.san + " "
                               + mark_symbol(M.mark));
        R.moves.push_back(M);
        g2.play(M.move);
    }
    R.seconds = sw.elapsed_ms() / 1000.0;
    return R;
}

namespace review_detail {

inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else o += char(c);
        }
    }
    return o + "\"";
}

inline std::string json_eval(Value white) {
    std::string o = "{";
    if (is_mate_score(white)) o += "\"mate\": " + std::to_string(mate_moves(white));
    else o += "\"cp\": " + std::to_string(white);
    return o + ", \"text\": " + json_str(eval_text(white)) + "}";
}

}  // namespace review_detail

// 웹 화면용 JSON. 평가치는 모두 백 기준
inline std::string review_json(const std::vector<GameReview>& games) {
    using review_detail::json_eval;
    using review_detail::json_str;
    std::ostringstream o;
    o << "{\n  \"engine\": " << json_str(util::ENGINE_NAME) << ",\n  \"format\": 1,\n  \"games\": [";
    for (size_t gi = 0; gi < games.size(); ++gi) {
        const GameReview& R = games[gi];
        o << (gi ? "," : "") << "\n    {\n      \"tags\": {";
        for (size_t i = 0; i < R.game.tags.size(); ++i)
            o << (i ? ", " : "") << json_str(R.game.tags[i].first) << ": " << json_str(R.game.tags[i].second);
        o << "},\n      \"result\": " << json_str(R.game.result) << ",\n      \"error\": " << json_str(R.game.error)
          << ",\n      \"depth\": " << R.cfg.depth << ", \"shallow_depth\": " << R.cfg.shallow
          << ",\n      \"seconds\": " << int(R.seconds) << ",\n      \"start_fen\": " << json_str(R.game.start_fen);
        if (!R.pos.empty()) {
            const ReviewPosition& P = R.pos[0];
            o << ",\n      \"start\": {\"eval\": " << json_eval(P.white()) << ", \"best\": "
              << json_str(P.best_san) << ", \"best_uci\": " << json_str(P.best ? to_uci(P.best) : "") << "}";
        }
        // 기호 개수 (백/흑)
        std::map<std::string, int> cnt[2];
        for (const ReviewMove& M : R.moves)
            if (M.mark != MoveMark::NONE) cnt[M.mover][mark_symbol(M.mark)]++;
        o << ",\n      \"summary\": {";
        for (int c = 0; c < 2; ++c) {
            o << (c ? ", " : "") << (c == WHITE ? "\"white\"" : "\"black\"") << ": {";
            bool first = true;
            for (const auto& [k, v] : cnt[c]) {
                o << (first ? "" : ", ") << json_str(k) << ": " << v;
                first = false;
            }
            o << "}";
        }
        o << "},\n      \"moves\": [";
        for (size_t i = 0; i < R.moves.size(); ++i) {
            const ReviewMove& M = R.moves[i];
            const ReviewPosition& P = R.pos[i];      // 착수 전
            const ReviewPosition& Q = R.pos[i + 1];  // 착수 후
            o << (i ? "," : "") << "\n        {\"ply\": " << M.ply << ", \"move_number\": " << (1 + (M.ply - 1) / 2)
              << ", \"color\": " << (M.mover == WHITE ? "\"w\"" : "\"b\"") << ", \"san\": " << json_str(M.san)
              << ", \"uci\": " << json_str(M.uci) << ", \"fen\": " << json_str(Q.fen)
              << ",\n         \"eval\": " << json_eval(Q.white()) << ", \"depth\": " << Q.depth
              << ",\n         \"best\": " << json_str(P.best_san) << ", \"best_uci\": "
              << json_str(P.best ? to_uci(P.best) : "") << ", \"best_eval\": " << json_eval(P.white())
              << ", \"best_pv\": [";
            for (size_t j = 0; j < P.pv_list.size(); ++j) o << (j ? ", " : "") << json_str(P.pv_list[j]);
            o << "],\n         \"mark\": " << json_str(mark_symbol(M.mark)) << ", \"mark_name\": "
              << json_str(mark_name(M.mark)) << ", \"nag\": " << mark_nag(M.mark)
              << ", \"played_best\": " << (M.played_best ? "true" : "false")
              << ", \"loss\": " << M.loss << ", \"sacrifice\": " << (M.sacrifice ? "true" : "false")
              << ",\n         \"detail\": {\"shallow_best\": " << M.input.shallow_best << ", \"shallow_played\": "
              << M.input.shallow_played << "}";
            const Value secW = M.mover == WHITE ? M.input.second : -M.input.second;
            o << ",\n         \"second\": ";
            if (M.input.has_second)
                o << "{\"san\": " << json_str(M.second_san) << ", \"uci\": " << json_str(M.second ? to_uci(M.second) : "")
                  << ", \"eval\": " << json_eval(secW) << "}";
            else o << "null";
            o << "}";
        }
        o << "\n      ]\n    }";
    }
    o << "\n  ]\n}\n";
    return o.str();
}

// 기호(NAG)·평가치·최선수를 붙인 PGN
inline std::string review_pgn(const std::vector<GameReview>& games) {
    std::ostringstream o;
    for (const GameReview& R : games) {
        bool hasResult = false;
        for (const auto& [k, v] : R.game.tags) {
            std::string e;
            for (char c : v) e += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
            o << "[" << k << " \"" << e << "\"]\n";
            hasResult |= k == "Result";
        }
        if (!hasResult) o << "[Result \"" << R.game.result << "\"]\n";
        o << "[Annotator \"" << util::ENGINE_NAME << " review, depth " << R.cfg.depth << "\"]\n\n";
        std::string text, line;
        auto add = [&](const std::string& tok) {
            if (!line.empty() && line.size() + tok.size() + 1 > 80) {
                text += line + "\n";
                line.clear();
            }
            line += (line.empty() ? "" : " ") + tok;
        };
        const bool blackFirst = !R.pos.empty() && R.pos[0].stm == BLACK;
        for (size_t i = 0; i < R.moves.size(); ++i) {
            const ReviewMove& M = R.moves[i];
            const int no = 1 + (M.ply - 1 + (blackFirst ? 1 : 0)) / 2;
            if (M.mover == WHITE) add(std::to_string(no) + ".");
            else if (i == 0) add(std::to_string(no) + "...");
            add(M.san);
            if (mark_nag(M.mark)) add("$" + std::to_string(mark_nag(M.mark)));
            std::string c = "{[%eval " + eval_text(R.pos[i + 1].white()) + "]";
            if (!M.played_best && !R.pos[i].best_san.empty())
                c += " 최선: " + R.pos[i].best_san + " (" + eval_text(R.pos[i].white()) + ")";
            if (M.mark == MoveMark::ONLY && M.input.has_second)
                c += " 2번째: " + M.second_san + " ("
                   + eval_text(M.mover == WHITE ? M.input.second : -M.input.second) + ")";
            add(c + "}");
        }
        add(R.game.result);
        text += line + "\n\n";
        o << text;
    }
    return o.str();
}

}  // namespace dolus::game
