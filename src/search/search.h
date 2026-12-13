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
#include <cmath>
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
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
    Value score = -VALUE_INF;      // 정렬·비교용 (함정 수 보정 bonus 포함)
    Value prevScore = -VALUE_INF;
    Value raw = -VALUE_INF;        // 보고용 (bonus 뺀 탐색 점수)
    Value prevRaw = -VALUE_INF;
    Value bonus = 0;               // 이번 반복의 함정 수 보정 (TrapCfg)
    uint64_t nodes = 0;
    std::vector<Move> pv;
    // 함정 수 보정용 깊이별 기록: trendVal[d] = 깊이 d 에서의 탐색 점수(bonus 제외), trendKind[d] = 0 없음, 1 상한, 2 정확
    std::vector<Value> trendVal;
    std::vector<uint8_t> trendKind;
    Value lastVal = 0;             // 이번 root_search 에서 나온 값과 종류 (반복 완료 시 trend 에 기록)
    uint8_t lastKind = 0;
};

// 함정 수 보정 (탐색 루트, SearchFeatures::trap). 깊이 d 반복을 시작할 때 각 루트 수에
//   t = v(d−1) − v(d−3)   (같은 홀짝 깊이끼리 비교; v(d−1) 은 정확값이어야 하고, v(d−3) 이 상한이면 t = max(0, t))
//   bonus = clamp(t × pct / 100, ±cap)
// 을 주고, 그 수를 창 (α − bonus, β − bonus) 로 탐색해 bonus 를 더한 값으로 비교한다(수마다 고정 오프셋이라 α-β 가 그대로 성립).
// 얕을 때 나빠 보이다가 깊을수록 좋아지는 수(상대가 걸려드는 함정)는 가점, 반대(내가 걸려드는 함정)는 감점.
// 보고 점수(UCI·CLI·결과)는 bonus 를 뺀 원래 탐색 점수다. 메이트 점수에는 적용하지 않는다.
struct TrapCfg {
    static constexpr int MinDepth = 5, Pct = 50, Cap = 30;
};

// 함정 수 보정값 (TrapCfg 참고). 기록이 모자라거나 메이트 점수면 0
inline Value trap_bonus(const RootMove& rm, int depth) {
    const int a = depth - 1, b = depth - 3;
    if (depth < TrapCfg::MinDepth || int(rm.trendKind.size()) <= a) return 0;
    if (rm.trendKind[size_t(a)] != 2 || rm.trendKind[size_t(b)] == 0) return 0;
    const Value va = rm.trendVal[size_t(a)], vb = rm.trendVal[size_t(b)];
    if (std::abs(va) >= MATE_IN_MAX_PLY || std::abs(vb) >= MATE_IN_MAX_PLY) return 0;
    int t = va - vb;
    if (rm.trendKind[size_t(b)] == 1) t = std::max(0, t);
    return Value(std::clamp(t * TrapCfg::Pct / 100, -TrapCfg::Cap, TrapCfg::Cap));
}

struct SearchResult {
    bool ok = true;
    std::string error;
    Move best = MOVE_NONE;
    Move ponder = MOVE_NONE;
    Value score_stm = 0;  // 차례 기준 (CLI 도 이 관점 그대로 "백/흑 입장"으로 표시)
    Color stm = WHITE;
    IterationInfo last;
    SearchStats stats;
};

using IterCallback = std::function<void(const IterationInfo&)>;
using StopPoll = std::function<bool()>;  // 외부 중단 요청 (예: 사용자 "stop" 입력)

// ply 별 탐색 스택
struct StackEntry {
    Move currentMove = MOVE_NONE;
    Piece movedPiece = NO_PIECE;
    Value staticEval = VALUE_NONE;
};

// LMR 감소량 표: lmr[d][m] = 0.75 + ln(d)·ln(m)/2.25 (DESIGN §4.2)
struct LmrTable {
    int8_t r[64][64] = {};
    LmrTable() {
        for (int d = 1; d < 64; ++d)
            for (int m = 1; m < 64; ++m) r[d][m] = int8_t(0.75 + std::log(double(d)) * std::log(double(m)) / 2.25);
    }
    int get(int d, int m) const { return r[std::min(d, 63)][std::min(m, 63)]; }
};
inline const LmrTable lmrTable;

// 단일 쓰레드 탐색기 (M5 v2)
// IDS + Aspiration, PVS Negamax, NMP(+검증), LMR, 체크 연장, 단계식 MovePicker, 킬러·히스토리·카운터무브, QS.
// 기법마다 SearchFeatures 스위치가 있어 v1(모두 끔)과 비교할 수 있다.
class Worker {
public:
    explicit Worker(TranspositionTable& tt) : tt_(tt) { clear_history(); }

    eval::EvalContext& eval_context() { return eval_; }
    void request_stop() { stop_->store(true, std::memory_order_relaxed); }
    void set_features(const SearchFeatures& f) { feat_ = f; }
    const SearchFeatures& features() const { return feat_; }

    // 새 대국·해시 비우기 때 호출 (결정적 벤치를 위해서도 필요)
    void clear_history() {
        hist_.clear();
        for (auto& k : killers_) k[0] = k[1] = MOVE_NONE;
    }

    // ---------------------------------------------------------------- 탐색 진입
    // 1) prepare: 포지션 재생(반복 판정용 전체 기록), 평가 준비 확인, 루트 수 생성.
    //    res.ok == false 이면 오류, rootMoves 가 비면 (메이트/스테일메이트) res 가 최종 결과.
    // 2) think: 반복 심화. 메인(id 0)만 시간·노드·외부 중단을 검사하고 진행 정보를 알린다.
    // 3) result: 최선 루트 수로 결과 구성.
    // Lazy SMP 에서는 ThreadPool(threads.h)이 쓰레드마다 이 세 단계를 부른다.
    SearchResult prepare(const std::string& startFen, const std::vector<Move>& moves, const SearchLimits& limits,
                         const StopPoll& poll) {
        SearchResult res;
        stats_.reset();
        limits_ = limits;
        poll_ = poll;
        nodes_.store(0, std::memory_order_relaxed);
        nmpMinPly_ = 0;
        completedDepth_ = 0;
        verifyNodeLimit_ = 0;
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
        eval_.begin_search(pos_);  // NNUE: 루트 accumulator (루트 캐시로 차이만 반영)

        tm_.init(limits, pos_.side_to_move());
        sw_.start();

        // 루트 수: 첫 반복 전에는 MovePicker 순서(TT 수 → 캡처 → …)를 그대로 쓴다
        rootMoves_.clear();
        {
            bool found;
            TTEntry* tte = tt_.probe(pos_.key(), found);
            MovePicker mp(pos_, found ? tte->move() : MOVE_NONE, hist_ptr(), MOVE_NONE, MOVE_NONE, MOVE_NONE);
            for (Move m; (m = mp.next_move()) != MOVE_NONE;) {
                if (!pos_.is_legal(m)) continue;
                RootMove rm;
                rm.move = m;
                rm.pv = {m};
                rootMoves_.push_back(rm);
            }
        }
        res.stm = pos_.side_to_move();
        if (rootMoves_.empty()) {
            res.best = MOVE_NONE;
            res.score_stm = pos_.checkers() ? -VALUE_MATE : VALUE_DRAW;
            res.stats = stats_;
        }
        return res;
    }

    void think(const IterCallback& onIter) { iterative_deepening(onIter); }

    SearchResult result() {
        SearchResult res;
        res.stm = pos_.side_to_move();
        const RootMove& best = rootMoves_[0];
        res.best = best.move;
        res.ponder = best.pv.size() > 1 ? best.pv[1] : MOVE_NONE;
        res.score_stm = best.raw == -VALUE_INF ? best.prevRaw : best.raw;
        if (res.score_stm == -VALUE_INF) res.score_stm = 0;
        stats_.nodes = nodes();
        stats_.time_ms = sw_.elapsed_ms();
        res.last = stats_.iterations.empty() ? IterationInfo{} : stats_.iterations.back();
        res.stats = stats_;
        return res;
    }

    // 단일 쓰레드 탐색 (prepare → think → result)
    SearchResult search(const std::string& startFen, const std::vector<Move>& moves, const SearchLimits& limits,
                        const IterCallback& onIter, const StopPoll& poll) {
        stop_->store(false, std::memory_order_relaxed);
        SearchResult res = prepare(startFen, moves, limits, poll);
        if (!res.ok || rootMoves_.empty()) return res;
        tt_.new_search();
        think(onIter);
        return result();
    }

    // ---------------------------------------------------------------- Lazy SMP 지원
    void set_thread(int id, std::atomic<bool>* sharedStop, const std::vector<std::unique_ptr<Worker>>* peers) {
        id_ = id;
        stop_ = sharedStop ? sharedStop : &ownStop_;
        peers_ = peers;
    }
    int id() const { return id_; }
    uint64_t nodes() const { return nodes_.load(std::memory_order_relaxed); }
    int completed_depth() const { return completedDepth_; }
    const std::vector<RootMove>& root_moves() const { return rootMoves_; }
    const Position& position() const { return pos_; }
    SearchStats& stats() { return stats_; }
    int64_t elapsed_ms() const { return sw_.elapsed_ms(); }

    // ---------------------------------------------------------------- 근사 최선수 검증 (root_select.h)
    // 루트 수 m 을 창 (alpha, beta) 로 depth 만큼 탐색해 차례 기준 점수를 돌려준다.
    // nodeBudget 노드(0 = 무제한), deadlineMs(경과 ms, 0 = 없음)를 넘으면 중단하고 ok=false.
    Value verify_root_move(Move m, Value alpha, Value beta, int depth, uint64_t nodeBudget, int64_t deadlineMs, bool& ok) {
        stop_->store(false, std::memory_order_relaxed);
        verifyNodeLimit_ = nodeBudget ? nodes() + nodeBudget : 0;
        verifyDeadline_ = deadlineMs;
        verifying_ = true;
        rootDepth_ = std::max(1, depth + 1);
        ss_[0].currentMove = m;
        ss_[0].movedPiece = pos_.piece_on(from_sq(m));
        make_move(m, sst_[0]);
        const Value v = -negamax(-beta, -alpha, depth, 1, true, false);
        unmake_move(m);
        verifying_ = false;
        verifyNodeLimit_ = 0;
        ok = !stopped();
        stop_->store(false, std::memory_order_relaxed);
        return v;
    }

private:
    // 수 두기/무르기 + NNUE accumulator 스택 동기화 (push 는 상태 포인터만 기록, 계산은 평가 시점)
    void make_move(Move m, StateInfo& st) {
        pos_.do_move(m, st);
        eval_.push(pos_);
    }
    void unmake_move(Move m) {
        pos_.undo_move(m);
        eval_.pop();
    }
    void make_null(StateInfo& st) {
        pos_.do_null_move(st);
        eval_.push(pos_);
    }
    void unmake_null() {
        pos_.undo_null_move();
        eval_.pop();
    }

    const HistoryTables* hist_ptr() const { return feat_.history ? &hist_ : nullptr; }

    // ------------------------------------------------------------ IDS + Aspiration
    void iterative_deepening(const IterCallback& onIter) {
        const int maxDepth = limits_.depth > 0 ? std::min(limits_.depth, MAX_PLY - 1) : MAX_PLY - 1;
        int64_t lastIterMs = 0;
        bool haveCompleted = false;

        for (int depth = 1; depth <= maxDepth; ++depth) {
            if (stopped()) break;
            // 헬퍼 쓰레드는 깊이를 엇갈리게 건너뛰어 탐색 다양성을 만든다 (Lazy SMP)
            if (id_ != 0 && depth > 1) {
                static constexpr int SkipSize[20] = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
                static constexpr int SkipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
                const int i = (id_ - 1) % 20;
                if (((depth + SkipPhase[i]) / SkipSize[i]) % 2) continue;
            }
            const int64_t iterStart = sw_.elapsed_ms();
            rootDepth_ = depth;
            const Move prevBestMove = rootMoves_[0].move;
            for (RootMove& rm : rootMoves_) {
                rm.prevScore = rm.score;
                rm.prevRaw = rm.raw;
                rm.nodes = 0;
                rm.bonus = feat_.trap ? trap_bonus(rm, depth) : 0;
            }
            const Value prevBest = rootMoves_[0].prevScore;

            Value alpha = -VALUE_INF, beta = VALUE_INF, delta = 25;
            if (feat_.aspiration && depth >= 4 && haveCompleted && std::abs(prevBest) < MATE_IN_MAX_PLY) {
                alpha = std::max(prevBest - delta, -VALUE_INF);
                beta = std::min(prevBest + delta, VALUE_INF);
            }

            Value v = 0;
            while (true) {
                for (RootMove& rm : rootMoves_) rm.score = rm.raw = -VALUE_INF;
                v = root_search(alpha, beta, depth);
                if (stopped()) break;
                if (v <= alpha && alpha > -VALUE_INF) {         // fail low: 아래쪽을 넓힌다
                    ++stats_.asp_fail_low;
                    delta += delta;
                    alpha = delta > 1000 ? -VALUE_INF : std::max(v - delta, -VALUE_INF);
                } else if (v >= beta && beta < VALUE_INF) {    // fail high: 위쪽을 넓힌다
                    ++stats_.asp_fail_high;
                    delta += delta;
                    beta = delta > 1000 ? VALUE_INF : std::min(v + delta, VALUE_INF);
                } else {
                    break;
                }
            }

            if (stopped()) {
                // 중단된 반복: 이번 반복에서 점수가 나온 수가 이전 최선보다 좋으면 채택, 아니면 이전 최선 유지
                auto it = std::max_element(rootMoves_.begin(), rootMoves_.end(),
                                           [](const RootMove& a, const RootMove& b) { return a.score < b.score; });
                if (haveCompleted && it->score != -VALUE_INF && it->score > prevBest) {
                    std::rotate(rootMoves_.begin(), it, it + 1);
                    const Value sc = rootMoves_[0].score, rw = rootMoves_[0].raw;
                    for (RootMove& rm : rootMoves_) {
                        rm.score = rm.prevScore;
                        rm.raw = rm.prevRaw;
                    }
                    rootMoves_[0].score = sc;
                    rootMoves_[0].raw = rw;
                } else {
                    auto pb = std::find_if(rootMoves_.begin(), rootMoves_.end(),
                                           [&](const RootMove& r) { return r.move == prevBestMove; });
                    std::rotate(rootMoves_.begin(), pb, pb + 1);
                    for (RootMove& rm : rootMoves_) {
                        rm.score = rm.prevScore;
                        rm.raw = rm.prevRaw;
                    }
                    if (!haveCompleted) rootMoves_[0].score = rootMoves_[0].raw = 0;  // 깊이 1 도 못 끝냄: 정렬된 첫 수
                }
                break;
            }

            // 완료: 점수 순, 같으면 서브트리 노드 수 순 (최선이 맨 앞)
            std::stable_sort(rootMoves_.begin(), rootMoves_.end(), [](const RootMove& a, const RootMove& b) {
                return a.score != b.score ? a.score > b.score : a.nodes > b.nodes;
            });
            haveCompleted = true;
            completedDepth_ = depth;
            if (feat_.trap)
                for (RootMove& rm : rootMoves_) {
                    if (rm.trendVal.size() <= size_t(depth)) {
                        rm.trendVal.resize(size_t(depth) + 1, 0);
                        rm.trendKind.resize(size_t(depth) + 1, 0);
                    }
                    rm.trendVal[size_t(depth)] = rm.lastVal;
                    rm.trendKind[size_t(depth)] = rm.lastKind;
                }
            lastIterMs = sw_.elapsed_ms() - iterStart;
            if (id_ != 0) continue;  // 헬퍼: 보고·종료 판단은 메인만

            IterationInfo info;
            info.depth = depth;
            info.seldepth = stats_.seldepth;
            info.score_stm = rootMoves_[0].raw;
            info.stm = pos_.side_to_move();
            info.bound = BOUND_EXACT;
            info.nodes = total_nodes();
            info.time_ms = sw_.elapsed_ms();
            info.nps = info.time_ms > 0 ? info.nodes * 1000 / uint64_t(info.time_ms) : info.nodes;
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
    }

    // 루트 PVS. fail high 이면 그 수를 맨 앞으로 옮기고 곧바로 반환한다.
    // 각 수는 자기 bonus 만큼 옮긴 창으로 탐색하고, 비교는 bonus 를 더한 값으로 한다 (bonus 0 이면 일반 PVS 와 같다).
    Value root_search(Value alpha, Value beta, int depth) {
        Value best = -VALUE_INF;
        for (size_t i = 0; i < rootMoves_.size(); ++i) {
            RootMove& rm = rootMoves_[i];
            const uint64_t nodesBefore = nodes();
            const Move m = rm.move;
            const Value bo = rm.bonus;
            auto shift = [bo](Value x) { return x <= -VALUE_INF || x >= VALUE_INF ? x : Value(std::clamp(x - bo, -VALUE_INF + 1, VALUE_INF - 1)); };
            const Value a0 = shift(alpha), b0 = shift(beta);
            const bool givesCheck = pos_.gives_check(m);
            const int ext = (feat_.check_ext && givesCheck && pos_.see_ge(m, 0)) ? 1 : 0;
            ss_[0].currentMove = m;
            ss_[0].movedPiece = pos_.piece_on(from_sq(m));
            make_move(m, sst_[0]);
            Value r;
            if (i == 0) {
                r = -negamax(-b0, -a0, depth - 1 + ext, 1, true, false);
            } else {
                r = -negamax(-a0 - 1, -a0, depth - 1 + ext, 1, false, true);
                if (r > a0 && r < b0 && !stopped()) r = -negamax(-b0, -a0, depth - 1 + ext, 1, true, false);
            }
            unmake_move(m);
            rm.nodes += nodes() - nodesBefore;
            if (stopped()) return best;
            const Value v = std::abs(r) >= MATE_IN_MAX_PLY ? r : Value(r + bo);  // 비교용 값
            rm.lastVal = r;
            rm.lastKind = r <= a0 ? 1 : r < b0 ? 2 : 0;  // 상한 / 정확 / 하한(기록 안 함)

            if (i == 0 || v > alpha) {
                rm.score = v;
                rm.raw = r;
                rm.pv.assign(1, m);
                for (int k = 1; k < pvLen_[1]; ++k) rm.pv.push_back(pv_[1][k]);
            }
            if (v > best) best = v;
            if (v >= beta) {
                std::rotate(rootMoves_.begin(), rootMoves_.begin() + i, rootMoves_.begin() + i + 1);
                return v;
            }
            if (v > alpha) alpha = v;
        }
        return best;
    }

    bool stopped() const { return stop_->load(std::memory_order_relaxed); }

    // 전체 쓰레드 노드 합 (메인 쓰레드가 제한 검사에 사용)
    uint64_t total_nodes() const {
        if (!peers_) return nodes();
        uint64_t n = 0;
        for (const auto& w : *peers_) n += w->nodes();
        return n;
    }

    // 노드마다(1 쓰레드) 또는 256 노드마다(여러 쓰레드): 노드 제한. 1024 노드마다: 시간 제한과 외부 중단 요청.
    // 제한 검사는 메인 쓰레드만 한다. 이미 중단된 뒤에는 세지 않는다 (1 쓰레드에서 노드 제한을 정확히 지킴).
    void count_node(int ply) {
        if (stopped()) return;
        const uint64_t n = nodes_.load(std::memory_order_relaxed) + 1;
        nodes_.store(n, std::memory_order_relaxed);
        if (ply > stats_.seldepth) stats_.seldepth = ply;
        if (id_ != 0) return;
        if (verifying_) {
            if (verifyNodeLimit_ && n >= verifyNodeLimit_) request_stop();
            if ((n & 1023) == 0 && verifyDeadline_ && sw_.elapsed_ms() >= verifyDeadline_) request_stop();
            return;
        }
        if (limits_.nodes && (!peers_ || (n & 255) == 0) && total_nodes() >= limits_.nodes) request_stop();
        if ((n & 1023) == 0) {
            if (tm_.hard_reached()) request_stop();
            if (poll_ && poll_()) request_stop();
        }
    }

    void update_pv(int ply, Move m) {
        pv_[ply][ply] = m;
        for (int k = ply + 1; k < pvLen_[ply + 1]; ++k) pv_[ply][k] = pv_[ply + 1][k];
        pvLen_[ply] = std::max(pvLen_[ply + 1], ply + 1);
    }

    // 컷을 낸 수 보상, 먼저 시도한 수 감점
    struct TriedCapture {
        Piece moved;
        Square to;
        PieceType captured;
    };
    void update_histories(int ply, Move best, Piece bestPiece, PieceType bestCaptured, int depth,
                          const Move* quiets, int nq, const TriedCapture* caps, int nc) {
        const Color us = pos_.side_to_move();
        const int bonus = history_bonus(depth);
        if (!is_tactical(best)) {
            if (!is_capture(best) && !is_promotion(best) && killers_[ply][0] != best) {
                killers_[ply][1] = killers_[ply][0];
                killers_[ply][0] = best;
            }
            if (!feat_.history) return;
            hist_.butterfly.update(us, best, bonus);
            for (int i = 0; i < nq; ++i) hist_.butterfly.update(us, quiets[i], -bonus);
            const Move prev = ss_[ply - 1].currentMove;
            if (prev != MOVE_NONE && prev != MOVE_NULL) hist_.counter.set(ss_[ply - 1].movedPiece, to_sq(prev), best);
        } else if (feat_.history) {
            hist_.capture.update(bestPiece, to_sq(best), bestCaptured, bonus);
        }
        if (!feat_.history) return;
        for (int i = 0; i < nc; ++i) hist_.capture.update(caps[i].moved, caps[i].to, caps[i].captured, -bonus);
    }

    // ------------------------------------------------------------ 주 탐색 (ply ≥ 1)
    Value negamax(Value alpha, Value beta, Depth depth, int ply, bool pvNode, bool cutNode) {
        pvLen_[ply] = ply;
        if (depth <= 0) return feat_.qsearch ? qsearch(alpha, beta, ply, pvNode) : eval::evaluate(pos_, eval_);
        count_node(ply);
        if (stopped()) return 0;
        const bool inCheck = pos_.checkers();
        if (ply >= MAX_PLY - 2) return inCheck ? VALUE_DRAW : eval::evaluate(pos_, eval_);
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
        Value ttEval = VALUE_NONE;
        if (found) {
            ++stats_.tt_hits;
            ttMove = tte->move();
            ttEval = tte->eval();
            const Value ttValue = value_from_tt(tte->value(), ply);
            if (!pvNode && tte->depth() >= depth && ttValue != VALUE_NONE
                && (tte->bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
                ++stats_.tt_cuts;
                // TT 컷을 낸 조용한 수도 킬러·히스토리에 반영
                if (ttMove && ttValue >= beta && !is_tactical(ttMove) && pos_.is_pseudo_legal(ttMove))
                    update_histories(ply, ttMove, NO_PIECE, NO_PIECE_TYPE, depth, nullptr, 0, nullptr, 0);
                return ttValue;
            }
        }

        StackEntry& ss = ss_[ply];
        const Color us = pos_.side_to_move();
        Value staticEval = VALUE_NONE;
        if (!inCheck) staticEval = ttEval != VALUE_NONE ? ttEval : eval::evaluate(pos_, eval_);
        ss.staticEval = staticEval;

        // [Phase 2] Reverse futility pruning
        if (feat_.rfp && !pvNode && !inCheck && depth <= 6 && std::abs(beta) < MATE_IN_MAX_PLY
            && staticEval - 80 * depth >= beta)
            return staticEval;

        // Null Move + 검증 탐색 (추크츠방 방지)
        if (feat_.null_move && !pvNode && !inCheck && depth >= 3 && staticEval >= beta && ply >= nmpMinPly_
            && ss_[ply - 1].currentMove != MOVE_NULL && pos_.non_pawn_material(us) > 0 && std::abs(beta) < MATE_IN_MAX_PLY) {
            const int R = 3 + depth / 4 + std::min(3, int(staticEval - beta) / 200);
            ++stats_.nmp_tries;
            ss.currentMove = MOVE_NULL;
            ss.movedPiece = NO_PIECE;
            make_null(sst_[ply]);
            Value v = -negamax(-beta, -beta + 1, depth - 1 - R, ply + 1, false, !cutNode);
            unmake_null();
            if (stopped()) return 0;
            if (v >= beta) {
                if (v >= MATE_IN_MAX_PLY) v = beta;  // 증명되지 않은 메이트는 돌려주지 않음
                // 검증: 같은 노드를 depth-R 로, 그 아래 일부 구간은 NMP 금지
                const int saved = nmpMinPly_;
                nmpMinPly_ = ply + std::max(1, 3 * (depth - R) / 4);
                const Value v2 = negamax(beta - 1, beta, depth - R, ply, false, false);
                nmpMinPly_ = saved;
                if (stopped()) return 0;
                if (v2 >= beta) {
                    ++stats_.nmp_cuts;
                    return v;
                }
                ++stats_.nmp_verify_fail;
            }
        }

        // [Phase 2] IIR: TT 수가 없으면 한 단계 얕게
        if (feat_.iir && depth >= 4 && ttMove == MOVE_NONE) --depth;

        Move counter = MOVE_NONE;
        if (feat_.history) {
            const Move prev = ss_[ply - 1].currentMove;
            if (prev != MOVE_NONE && prev != MOVE_NULL) counter = hist_.counter.get(ss_[ply - 1].movedPiece, to_sq(prev));
        }
        MovePicker mp(pos_, ttMove, hist_ptr(), killers_[ply][0], killers_[ply][1], counter);

        Move quietsTried[64];
        TriedCapture capsTried[32];
        int nq = 0, nc = 0, moveCount = 0;
        Value best = -VALUE_INF;
        Move bestMove = MOVE_NONE;

        bool skipQuiets = false;
        const bool prune = !inCheck && (feat_.lmp || feat_.futility || feat_.see_prune);
        for (Move m; (m = mp.next_move(skipQuiets)) != MOVE_NONE;) {
            if (!pos_.is_legal(m)) continue;
            const bool givesCheck = pos_.gives_check(m);
            const bool tactical = is_tactical(m);
            // [Phase 2] 낮은 깊이 가지치기: 이미 메이트가 아닌 수가 하나 있을 때만
            if (prune && moveCount > 0 && best > -MATE_IN_MAX_PLY) {
                if (!tactical && !givesCheck) {
                    if (feat_.lmp && !pvNode && depth <= 8 && moveCount >= 3 + depth * depth) {
                        skipQuiets = true;
                        continue;
                    }
                    if (feat_.futility && depth <= 6 && staticEval + 100 + 100 * depth <= alpha) {
                        skipQuiets = true;
                        continue;
                    }
                    if (feat_.see_prune && depth <= 6 && !pos_.see_ge(m, -50 * depth)) continue;
                } else if (feat_.see_prune && depth <= 6 && !givesCheck && !pos_.see_ge(m, -100 * depth)) {
                    continue;
                }
            }
            ++moveCount;
            const Piece moved = pos_.piece_on(from_sq(m));
            const PieceType captured = is_capture(m) ? (is_ep(m) ? PAWN : type_of(pos_.piece_on(to_sq(m)))) : NO_PIECE_TYPE;
            const bool seeOk = (feat_.check_ext && givesCheck) || (feat_.lmr && tactical) ? pos_.see_ge(m, 0) : true;
            const int ext = (feat_.check_ext && givesCheck && ply < 2 * rootDepth_ && seeOk) ? 1 : 0;
            const Depth newDepth = depth - 1 + ext;

            // LMR 감소량 (조용한 수 또는 나쁜 캡처)
            int r = 0;
            if (feat_.lmr && depth >= 3 && moveCount > 1 + int(pvNode) && (!tactical || !seeOk)) {
                r = lmrTable.get(depth, moveCount);
                r -= int(pvNode);
                r -= int(givesCheck);
                r += int(cutNode);
                if (!tactical && feat_.history) r -= hist_.butterfly.get(us, m) / 8192;
                r = std::clamp(r, 0, std::max(0, newDepth - 1));
            }

            ss.currentMove = m;
            ss.movedPiece = moved;
            make_move(m, sst_[ply]);
            Value v;
            if (moveCount == 1) {
                v = -negamax(-beta, -alpha, newDepth, ply + 1, pvNode, pvNode ? false : !cutNode);
            } else {
                if (r > 0) {
                    ++stats_.lmr_count;
                    v = -negamax(-alpha - 1, -alpha, newDepth - r, ply + 1, false, true);
                    if (v > alpha && !stopped()) {
                        ++stats_.lmr_research;
                        v = -negamax(-alpha - 1, -alpha, newDepth, ply + 1, false, !cutNode);
                    }
                } else {
                    v = -negamax(-alpha - 1, -alpha, newDepth, ply + 1, false, !cutNode);
                }
                if (pvNode && v > alpha && v < beta && !stopped()) v = -negamax(-beta, -alpha, newDepth, ply + 1, true, false);
            }
            unmake_move(m);
            if (stopped()) return 0;

            if (v > best) {
                best = v;
                if (v > alpha) {
                    bestMove = m;
                    if (pvNode) update_pv(ply, m);
                    if (v >= beta) {
                        ++stats_.beta_cutoffs;
                        if (moveCount == 1) ++stats_.first_move_cutoffs;
                        update_histories(ply, m, moved, captured, depth, quietsTried, nq, capsTried, nc);
                        break;
                    }
                    alpha = v;
                }
            }
            if (!tactical) {
                if (nq < 64) quietsTried[nq++] = m;
            } else if (is_capture(m) && nc < 32) {
                capsTried[nc++] = {moved, to_sq(m), captured};
            }
        }

        if (moveCount == 0) return inCheck ? mated_in(ply) : VALUE_DRAW;

        const Bound b = best >= beta ? BOUND_LOWER : (pvNode && bestMove) ? BOUND_EXACT : BOUND_UPPER;
        tte->save(pos_.key(), value_to_tt(best, ply), pvNode, b, depth, bestMove, staticEval, tt_.generation());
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

        Value best = -VALUE_INF, staticEval = VALUE_NONE;
        if (!inCheck) {
            staticEval = ttEval != VALUE_NONE ? ttEval : eval::evaluate(pos_, eval_);
            best = staticEval;
            if (best >= beta) {
                if (!found)
                    tte->save(pos_.key(), value_to_tt(best, ply), false, BOUND_LOWER, DEPTH_QS, MOVE_NONE, staticEval, tt_.generation());
                return best;
            }
            alpha = std::max(alpha, best);
        }

        MovePicker mp(pos_, ttMove, hist_ptr());
        Move bestMove = MOVE_NONE;
        int moveCount = 0;
        for (Move m; (m = mp.next_move()) != MOVE_NONE;) {
            if (!pos_.is_legal(m)) continue;
            ++moveCount;
            if (!inCheck) {
                if (!pos_.see_ge(m, 0)) continue;  // 손해 보는 캡처 제외
                if (!is_promotion(m)) {            // delta pruning
                    const Value gain = is_ep(m) ? PieceValue[PAWN] : PieceValue[type_of(pos_.piece_on(to_sq(m)))];
                    if (staticEval + gain + 200 < alpha) continue;
                }
            }
            make_move(m, sst_[ply]);
            const Value v = -qsearch(-beta, -alpha, ply + 1, pvNode);
            unmake_move(m);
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
        if (inCheck && moveCount == 0) return mated_in(ply);

        const Bound b = best >= beta ? BOUND_LOWER : (pvNode && bestMove) ? BOUND_EXACT : BOUND_UPPER;
        tte->save(pos_.key(), value_to_tt(best, ply), pvNode, b, DEPTH_QS, bestMove, staticEval, tt_.generation());
        return best;
    }

    TranspositionTable& tt_;
    eval::EvalContext eval_;
    SearchFeatures feat_;
    HistoryTables hist_;
    Position pos_;
    std::deque<StateInfo> history_;
    StateInfo sst_[MAX_PLY + 4];
    StackEntry ss_[MAX_PLY + 4];
    std::vector<RootMove> rootMoves_;
    SearchLimits limits_;
    TimeManager tm_;
    StopPoll poll_;
    util::Stopwatch sw_;
    SearchStats stats_;
    std::atomic<bool> ownStop_{false};
    std::atomic<bool>* stop_ = &ownStop_;                       // Lazy SMP 에서는 풀의 공유 플래그
    const std::vector<std::unique_ptr<Worker>>* peers_ = nullptr;  // 노드 합계용 (메인)
    int id_ = 0;                                                // 0 = 메인 쓰레드
    std::atomic<uint64_t> nodes_{0};
    int completedDepth_ = 0;
    bool verifying_ = false;
    uint64_t verifyNodeLimit_ = 0;
    int64_t verifyDeadline_ = 0;
    int rootDepth_ = 0;
    int nmpMinPly_ = 0;
    Move pv_[MAX_PLY + 2][MAX_PLY + 2];
    int pvLen_[MAX_PLY + 2] = {};
    Move killers_[MAX_PLY + 2][2] = {};
};

}  // namespace dolus::search
