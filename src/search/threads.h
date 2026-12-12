// ======================================================================
// Dolus 3.0 — src/search/threads.h
// ======================================================================
// 책임: Lazy SMP 쓰레드 풀.
//
// 포함할 내용:
//   - class ThreadPool { set_size(n); start_thinking(const Position&, history keys, limits, policy); stop(); wait(); BestResult result(); uint64_t total_nodes() }
//   - 헬퍼 깊이 skip 테이블, 결과 선택(완료 깊이·점수 투표)
//   - std::thread 미지원 환경 → threads=1 동기 실행으로 대체
//
// 사용처: search/engine.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "search.h"
#include "root_select.h"

namespace dolus::search {

// Lazy SMP: N 개 Worker 가 같은 루트에서 반복 심화를 하며 TT 만 공유한다.
// 메인(0번)은 호출한 쓰레드에서 돌고 시간·노드·외부 중단과 진행 보고를 맡는다. 헬퍼는 std::thread.
// 헬퍼는 매 탐색마다 새로 만든다 (풀 상주보다 단순하고, 수당 수십 µs 비용).
// 주의: 헬퍼 쓰레드 스택은 플랫폼 기본값(안드로이드 약 1MB)이며, 탐색 1 ply 당 약 3KB × MAX_PLY(128) 이내라 충분하다.
class ThreadPool {
public:
    explicit ThreadPool(TranspositionTable& tt) : tt_(tt) { set_size(1); }

    void set_size(int n) {
        n = std::max(1, n);
        while (int(workers_.size()) > n) workers_.pop_back();
        while (int(workers_.size()) < n) workers_.push_back(std::make_unique<Worker>(tt_));
        for (size_t i = 0; i < workers_.size(); ++i)
            workers_[i]->set_thread(int(i), &stop_, workers_.size() > 1 ? &workers_ : nullptr);
    }
    int size() const { return int(workers_.size()); }
    Worker& main() { return *workers_[0]; }
    template <typename F> void for_each(F f) {
        for (auto& w : workers_) f(*w);
    }

    void stop() { stop_.store(true, std::memory_order_relaxed); }
    void seed_rng(uint64_t seed) {
        if (!seed) seed = (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
        rng_.seed(seed);
    }

    SearchResult go(const std::string& startFen, const std::vector<Move>& moves, const SearchLimits& limits,
                    const SelectionPolicy& policy, const IterCallback& onIter, const StopPoll& poll) {
        stop_.store(false, std::memory_order_relaxed);
        SearchResult res = workers_[0]->prepare(startFen, moves, limits, poll);
        if (!res.ok || workers_[0]->root_moves().empty()) return res;
        for (size_t i = 1; i < workers_.size(); ++i) workers_[i]->prepare(startFen, moves, limits, {});
        tt_.new_search();

        std::vector<std::thread> helpers;
        for (size_t i = 1; i < workers_.size(); ++i) helpers.emplace_back([this, i] { workers_[i]->think({}); });
        workers_[0]->think(onIter);
        stop_.store(true, std::memory_order_relaxed);  // 메인이 끝나면 헬퍼도 멈춤
        for (std::thread& t : helpers) t.join();

        // 결과 선택: 기본은 메인. 헬퍼가 더 깊이 완료했고 점수가 더 높으면 그 헬퍼.
        Worker* bestW = workers_[0].get();
        SearchResult best = bestW->result();
        for (size_t i = 1; i < workers_.size(); ++i) {
            Worker& w = *workers_[i];
            if (w.completed_depth() == 0) continue;
            SearchResult r = w.result();
            if (w.completed_depth() > bestW->completed_depth() && r.score_stm > best.score_stm) {
                bestW = &w;
                best.best = r.best;
                best.ponder = r.ponder;
                best.score_stm = r.score_stm;
            }
        }

        // 통계: 메인 기준 + 전체 노드, 쓰레드별 노드
        SearchStats st = workers_[0]->stats();
        st.nodes = 0;
        st.per_thread_nodes.clear();
        for (auto& w : workers_) {
            st.per_thread_nodes.push_back(w->nodes());
            st.nodes += w->nodes();
        }
        st.time_ms = workers_[0]->elapsed_ms();
        st.original_best = best.best;
        st.chosen = best.best;
        st.candidates = 1;

        // 근사 최선수 랜덤 선택 (메인 쓰레드로 검증)
        if (policy.random_margin_cp > 0) {
            const int depth = std::max(workers_[0]->completed_depth(), bestW->completed_depth());
            const Selection sel = select_move(*workers_[0], best.best, best.score_stm, depth, policy, rng_, st.nodes,
                                              st.time_ms, limits.time_ms > 0 || limits.use_clock());
            if (sel.move != best.best) {
                best.best = sel.move;
                best.ponder = MOVE_NONE;
                best.score_stm = sel.score;
            }
            st.chosen = sel.move;
            st.candidates = sel.candidates;
        }
        best.stats = st;
        best.stats.iterations = workers_[0]->stats().iterations;
        return best;
    }

private:
    TranspositionTable& tt_;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::atomic<bool> stop_{false};
    util::Rng rng_;
};

}  // namespace dolus::search
