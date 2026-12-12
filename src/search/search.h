// ======================================================================
// Dolus 3.0 — src/search/search.h
// ======================================================================
// 책임: 단일 쓰레드 탐색 Worker: IDS, Aspiration, PVS Negamax, QS, NMP(+검증), LMR.
//
// 포함할 내용:
//   - struct RootMove { Move move; Value score, prevScore; uint64_t nodes; std::vector<Move> pv; }
//   - struct SearchStackEntry { Move currentMove, killers; Value staticEval; int ply; bool inCheck, nullMoved; }
//   - struct SharedState { TranspositionTable* tt; std::atomic<bool> stop; 노드 카운터 배열; SearchLimits; TimeManager; }
//   - class Worker { Position pos; EvalContext eval; history 테이블; RootMove 목록; SearchStats stats;
//   -   void iterative_deepening(); template<NodeType> Value search(α, β, depth, ply, cutNode); Value qsearch(...);
//   -   Value verify_window(Move m, Value threshold, Depth d) (root_select용 null-window 검증) }
//   - lmr 테이블 init, 1024 노드마다 시간·노드 검사(메인만)
//
// 사용처: search/root_select.h, search/threads.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "../core/position.h"
#include "../core/movegen.h"
#include "../eval/evaluate.h"
#include "tt.h"
#include "movepick.h"
#include "timeman.h"
#include "stats.h"

namespace dolus::search {

using namespace core;

struct RootMove {
    Move move = MOVE_NONE;
    Value score = -VALUE_INF;
    Value prevScore = -VALUE_INF;
    uint64_t nodes = 0;
    std::vector<Move> pv;
};

struct SearchResult {
    bool ok = true;
    std::string error;
    Move best = MOVE_NONE;
    Move ponder = MOVE_NONE;
    Value score_stm = 0;  // 차례 기준 (표시할 때만 stats.h 의 white_view 로 변환)
    Color stm = WHITE;
    IterationInfo last;
    SearchStats stats;
};

using IterCallback = std::function<void(const IterationInfo&)>;
using StopPoll = std::function<bool()>;  // 외부 중단 요청 (예: 사용자 "stop" 입력)

// 단일 쓰레드 탐색기 (M3 v1: Negamax + Alpha-Beta(PVS) + QS + TT + IDS)
// M5 에서 Aspiration, Null Move(검증), LMR, 단계식 MovePicker, 히스토리가 추가된다.
class Worker {
public:
    explicit Worker(TranspositionTable& tt) : tt_(tt) {}

    eval::EvalContext& eval_context() { return eval_; }
    void request_stop() { stop_.store(true, std::memory_order_relaxed); }

    // startFen 에서 moves 를 둔 포지션을 탐색한다 (반복 판정을 위해 전체 기록을 재생)
    SearchResult search(const std::string& startFen, const std::vector<Move>& moves, const SearchLimits& limits,
                        const IterCallback& onIter, const StopPoll& poll) {
        SearchResult res;
        stats_.reset();
        stop_ = false;
        limits_ = limits;
        poll_ = poll;
        nodes_ = 0;
        for (auto& k : killers_) k[0] = k[1] = MOVE_NONE;

        history_.clear();
        history_.emplace_back();
        std::string err;
        if (!pos_.set(startFen, history_.back(), &err)) {
            res.ok = false;
            res.error = "FEN 오류: " + err;
            return res;
        }
        for (Move m : moves) {
            if (!pos_.is_pseudo_legal(m) || !pos_.is_legal(m)) {
                res.ok = false;
                res.error = "기록에 불법 수가 있음";
                return res;
            }
            history_.emplace_back();
            pos_.do_move(m, history_.back());
        }
        std::string why;
        if (!eval::eval_ready(eval_, &why)) {
            res.ok = false;
            res.error = why;
            return res;
        }

        tm_.init(limits, pos_.side_to_move());
        tt_.new_search();
        sw_.start();

        // 루트 수 (MVV-LVA 로 초기 정렬)
        rootMoves_.clear();
        std::vector<ExtMove> ordered;
        for (const ExtMove& em : MoveList<LEGAL>(pos_)) ordered.push_back({em.move, score_move(em.move, MOVE_NONE, 0)});
        std::stable_sort(ordered.begin(), ordered.end(), [](const ExtMove& a, const ExtMove& b) { return a.score > b.score; });
        for (const ExtMove& em : ordered) {
            RootMove rm;
            rm.move = em.move;
            rm.pv = {em.move};
            rootMoves_.push_back(rm);
        }
        if (rootMoves_.empty()) {
            res.best = MOVE_NONE;
            res.score_stm = pos_.checkers() ? -VALUE_MATE : VALUE_DRAW;
            res.stm = pos_.side_to_move();
            res.stats = stats_;
            return res;
        }

        iterative_deepening(onIter);

        const RootMove& best = rootMoves_[0];
        res.best = best.move;
        res.ponder = best.pv.size() > 1 ? best.pv[1] : MOVE_NONE;
        res.score_stm = best.score == -VALUE_INF ? best.prevScore : best.score;
        if (res.score_stm == -VALUE_INF) res.score_stm = 0;
        res.stm = pos_.side_to_move();
        stats_.nodes = nodes_;
        stats_.time_ms = sw_.elapsed_ms();
        res.last = stats_.iterations.empty() ? IterationInfo{} : stats_.iterations.back();
        res.stats = stats_;
        return res;
    }

private:
    // ------------------------------------------------------------ IDS
    void iterative_deepening(const IterCallback& onIter) {
        const int maxDepth = limits_.depth > 0 ? std::min(limits_.depth, MAX_PLY - 1) : MAX_PLY - 1;
        int64_t lastIterMs = 0;
        bool haveCompleted = false;

        for (int depth = 1; depth <= maxDepth; ++depth) {
            const int64_t iterStart = sw_.elapsed_ms();
            rootDepth_ = depth;
            for (RootMove& rm : rootMoves_) {
                rm.prevScore = rm.score;
                rm.score = -VALUE_INF;
            }

            Value alpha = -VALUE_INF;
            const Value beta = VALUE_INF;
            int completed = 0;
            for (size_t i = 0; i < rootMoves_.size(); ++i) {
                RootMove& rm = rootMoves_[i];
                const uint64_t nodesBefore = nodes_;
                pos_.do_move(rm.move, sst_[0]);
                Value v;
                if (i == 0) {
                    v = -negamax(-beta, -alpha, depth - 1, 1, true);
                } else {
                    v = -negamax(-alpha - 1, -alpha, depth - 1, 1, false);
                    if (v > alpha && !stopped()) v = -negamax(-beta, -alpha, depth - 1, 1, true);
                }
                pos_.undo_move(rm.move);
                rm.nodes = nodes_ - nodesBefore;
                if (stopped()) break;
                ++completed;
                if (i == 0 || v > alpha) {
                    rm.score = v;
                    rm.pv.assign(1, rm.move);
                    for (int k = 1; k < pvLen_[1]; ++k) rm.pv.push_back(pv_[1][k]);
                    alpha = v;
                } else {
                    rm.score = -VALUE_INF;  // 최선이 아님 (상한만 앎)
                }
            }

            if (stopped()) {
                // 중단된 반복: 완료된 수 중 이전 최선보다 좋은 것이 있으면 채택
                if (haveCompleted && completed > 0) {
                    auto it = std::max_element(rootMoves_.begin(), rootMoves_.begin() + completed,
                                               [](const RootMove& a, const RootMove& b) { return a.score < b.score; });
                    if (it->score > rootMoves_[0].prevScore && it->score != -VALUE_INF) {
                        std::rotate(rootMoves_.begin(), it, it + 1);
                    } else {
                        restore_prev_scores();
                    }
                } else {
                    restore_prev_scores();
                }
                if (!haveCompleted)  // 깊이 1조차 끝나지 않음: 정렬된 첫 수를 그대로 둔다
                    rootMoves_[0].score = 0;
                break;
            }

            // 완료: 점수 순으로 정렬 (최선이 맨 앞)
            std::stable_sort(rootMoves_.begin(), rootMoves_.end(),
                             [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
            haveCompleted = true;
            lastIterMs = sw_.elapsed_ms() - iterStart;

            IterationInfo info;
            info.depth = depth;
            info.seldepth = stats_.seldepth;
            info.score_stm = rootMoves_[0].score;
            info.stm = pos_.side_to_move();
            info.bound = BOUND_EXACT;
            info.nodes = nodes_;
            info.time_ms = sw_.elapsed_ms();
            info.nps = info.time_ms > 0 ? nodes_ * 1000 / uint64_t(info.time_ms) : nodes_;
            info.hashfull = tt_.hashfull();
            info.tt_hit_rate = stats_.tt_hit_rate();
            info.pv = rootMoves_[0].pv;
            stats_.iterations.push_back(info);
            if (onIter) onIter(info);

            // 메이트 증명 시 중단: 메이트 점수(이기든 지든)가 나오고 반복 깊이가 메이트까지의 ply 이상이면
            // 그 수순은 전폭 탐색 범위 안에서 확인된 것이다. 무한 분석에도 적용하되,
            // UCI 'go infinite' 는 규약상 stop 까지 기다려야 하므로 stop_on_mate=false 로 호출한다 (M10).
            const Value best = rootMoves_[0].score;
            if (limits_.stop_on_mate && std::abs(best) >= MATE_IN_MAX_PLY && depth >= VALUE_MATE - std::abs(best))
                break;
            if (!limits_.infinite && !tm_.should_start_next(lastIterMs)) break;
        }
        // infinite 분석은 외부 stop 까지 대기 없이 바로 끝난다 (최대 깊이 도달 시)
    }

    void restore_prev_scores() {
        for (RootMove& rm : rootMoves_)
            if (rm.score == -VALUE_INF) rm.score = rm.prevScore;
        // 이전 반복 순서(최선 우선)를 유지하기 위해 prevScore 기준 재정렬
        std::stable_sort(rootMoves_.begin(), rootMoves_.end(),
                         [](const RootMove& a, const RootMove& b) { return a.prevScore > b.prevScore; });
        for (RootMove& rm : rootMoves_) rm.score = rm.prevScore;
    }

    bool stopped() const { return stop_.load(std::memory_order_relaxed); }

    // 노드마다: 노드 제한. 1024 노드마다: 시간 제한과 외부 중단 요청.
    // 이미 중단된 뒤에는 세지 않는다 (노드 제한을 정확히 지키기 위함). 호출자는 곧바로 stopped() 를 확인한다.
    void count_node(int ply) {
        if (stopped()) return;
        ++nodes_;
        if (ply > stats_.seldepth) stats_.seldepth = ply;
        if (limits_.nodes && nodes_ >= limits_.nodes) request_stop();
        if ((nodes_ & 1023) == 0) {
            if (tm_.hard_reached()) request_stop();
            if (poll_ && poll_()) request_stop();
        }
    }

    // ------------------------------------------------------------ 수 정렬 (M3 단순판, M5 에서 movepick.h 로 교체)
    int score_move(Move m, Move ttMove, int ply) const {
        if (m == ttMove) return 1 << 30;
        if (is_capture(m) || is_promotion(m)) {
            const PieceType victim = is_ep(m) ? PAWN : type_of(pos_.piece_on(to_sq(m)));
            const PieceType attacker = type_of(pos_.piece_on(from_sq(m)));
            int s = (1 << 24) + PieceValue[victim] * 16 - PieceValue[attacker] / 16;
            if (is_promotion(m)) s += PieceValue[promotion_type(m)] * 8;
            return s;
        }
        if (ply < MAX_PLY) {
            if (m == killers_[ply][0]) return 1 << 22;
            if (m == killers_[ply][1]) return (1 << 22) - 1;
        }
        return 0;
    }

    static ExtMove* pick_best(ExtMove* begin, ExtMove* end) {
        ExtMove* best = begin;
        for (ExtMove* it = begin + 1; it < end; ++it)
            if (it->score > best->score) best = it;
        std::swap(*begin, *best);
        return begin;
    }

    void update_pv(int ply, Move m) {
        pv_[ply][ply] = m;
        for (int k = ply + 1; k < pvLen_[ply + 1]; ++k) pv_[ply][k] = pv_[ply + 1][k];
        pvLen_[ply] = std::max(pvLen_[ply + 1], ply + 1);
    }

    // ------------------------------------------------------------ 주 탐색
    Value negamax(Value alpha, Value beta, Depth depth, int ply, bool pvNode) {
        pvLen_[ply] = ply;
        if (depth <= 0) return qsearch(alpha, beta, ply, pvNode);
        count_node(ply);
        if (stopped()) return 0;
        if (ply >= MAX_PLY - 2) return eval::evaluate(pos_, eval_);
        if (pos_.is_draw(ply)) return VALUE_DRAW;

        // mate distance pruning
        alpha = std::max(mated_in(ply), alpha);
        beta = std::min(mate_in(ply + 1), beta);
        if (alpha >= beta) return alpha;

        // TT
        bool found;
        TTEntry* tte = tt_.probe(pos_.key(), found);
        ++stats_.tt_probes;
        Move ttMove = MOVE_NONE;
        if (found) {
            ++stats_.tt_hits;
            ttMove = tte->move();
            if (ttMove && (!pos_.is_pseudo_legal(ttMove) || !pos_.is_legal(ttMove))) ttMove = MOVE_NONE;
            const Value ttValue = value_from_tt(tte->value(), ply);
            if (!pvNode && tte->depth() >= depth && ttValue != VALUE_NONE
                && (tte->bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
                ++stats_.tt_cuts;
                return ttValue;
            }
        }

        MoveList<LEGAL> list(pos_);
        if (list.size() == 0) return pos_.checkers() ? mated_in(ply) : VALUE_DRAW;
        ExtMove moves[MAX_MOVES];
        int n = 0;
        for (const ExtMove& em : list) moves[n++] = {em.move, score_move(em.move, ttMove, ply)};

        Value best = -VALUE_INF;
        Move bestMove = MOVE_NONE;
        for (int i = 0; i < n; ++i) {
            const Move m = pick_best(moves + i, moves + n)->move;
            pos_.do_move(m, sst_[ply]);
            Value v;
            if (i == 0) {
                v = -negamax(-beta, -alpha, depth - 1, ply + 1, pvNode);
            } else {
                v = -negamax(-alpha - 1, -alpha, depth - 1, ply + 1, false);
                if (pvNode && v > alpha && v < beta) v = -negamax(-beta, -alpha, depth - 1, ply + 1, true);
            }
            pos_.undo_move(m);
            if (stopped()) return 0;

            if (v > best) {
                best = v;
                if (v > alpha) {
                    bestMove = m;
                    if (pvNode) update_pv(ply, m);
                    if (v >= beta) {
                        ++stats_.beta_cutoffs;
                        if (i == 0) ++stats_.first_move_cutoffs;
                        if (!is_capture(m) && !is_promotion(m) && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        break;
                    }
                    alpha = v;
                }
            }
        }

        const Bound b = best >= beta ? BOUND_LOWER : (pvNode && bestMove) ? BOUND_EXACT : BOUND_UPPER;
        tte->save(pos_.key(), value_to_tt(best, ply), pvNode, b, depth, bestMove, VALUE_NONE, tt_.generation());
        return best;
    }

    // ------------------------------------------------------------ 정적 탐색
    Value qsearch(Value alpha, Value beta, int ply, bool pvNode) {
        pvLen_[ply] = ply;
        count_node(ply);
        ++stats_.qnodes;
        if (stopped()) return 0;
        if (pos_.is_draw(ply)) return VALUE_DRAW;
        const bool inCheck = pos_.checkers();
        if (ply >= MAX_PLY - 2) return inCheck ? VALUE_DRAW : eval::evaluate(pos_, eval_);

        bool found;
        TTEntry* tte = tt_.probe(pos_.key(), found);
        ++stats_.tt_probes;
        Move ttMove = MOVE_NONE;
        Value ttEval = VALUE_NONE;
        if (found) {
            ++stats_.tt_hits;
            const Value ttValue = value_from_tt(tte->value(), ply);
            if (!pvNode && ttValue != VALUE_NONE && (tte->bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
                ++stats_.tt_cuts;
                return ttValue;
            }
            ttMove = tte->move();
            ttEval = tte->eval();
        }

        Value best, staticEval = VALUE_NONE;
        ExtMove moves[MAX_MOVES];
        int n = 0;
        if (inCheck) {
            best = -VALUE_INF;
            for (const ExtMove& em : MoveList<LEGAL>(pos_)) moves[n++] = {em.move, score_move(em.move, ttMove, ply)};
            if (n == 0) return mated_in(ply);
        } else {
            staticEval = ttEval != VALUE_NONE ? ttEval : eval::evaluate(pos_, eval_);
            best = staticEval;
            if (best >= beta) {
                if (!found)
                    tte->save(pos_.key(), value_to_tt(best, ply), false, BOUND_LOWER, DEPTH_QS, MOVE_NONE, staticEval, tt_.generation());
                return best;
            }
            alpha = std::max(alpha, best);
            for (const ExtMove& em : MoveList<CAPTURES>(pos_)) {
                const Move m = em.move;
                if (!pos_.is_legal(m)) continue;
                if (!pos_.see_ge(m, 0)) continue;  // 손해 보는 캡처 제외
                if (!is_promotion(m)) {            // delta pruning
                    const Value gain = is_ep(m) ? PieceValue[PAWN] : PieceValue[type_of(pos_.piece_on(to_sq(m)))];
                    if (staticEval + gain + 200 < alpha) continue;
                }
                moves[n++] = {m, score_move(m, ttMove, ply)};
            }
        }

        Move bestMove = MOVE_NONE;
        const Value origAlpha = alpha;
        for (int i = 0; i < n; ++i) {
            const Move m = pick_best(moves + i, moves + n)->move;
            pos_.do_move(m, sst_[ply]);
            const Value v = -qsearch(-beta, -alpha, ply + 1, pvNode);
            pos_.undo_move(m);
            if (stopped()) return 0;
            if (v > best) {
                best = v;
                if (v > alpha) {
                    bestMove = m;
                    if (pvNode) update_pv(ply, m);
                    if (v >= beta) break;
                    alpha = v;
                }
            }
        }
        (void)origAlpha;
        const Bound b = best >= beta ? BOUND_LOWER : (pvNode && bestMove) ? BOUND_EXACT : BOUND_UPPER;
        tte->save(pos_.key(), value_to_tt(best, ply), pvNode, b, DEPTH_QS, bestMove, staticEval, tt_.generation());
        return best;
    }

    TranspositionTable& tt_;
    eval::EvalContext eval_;
    Position pos_;
    std::deque<StateInfo> history_;
    StateInfo sst_[MAX_PLY + 4];
    std::vector<RootMove> rootMoves_;
    SearchLimits limits_;
    TimeManager tm_;
    StopPoll poll_;
    util::Stopwatch sw_;
    SearchStats stats_;
    std::atomic<bool> stop_{false};
    uint64_t nodes_ = 0;
    int rootDepth_ = 0;
    Move pv_[MAX_PLY + 2][MAX_PLY + 2];
    int pvLen_[MAX_PLY + 2] = {};
    Move killers_[MAX_PLY + 2][2] = {};
};

}  // namespace dolus::search
