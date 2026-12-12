// ======================================================================
// Dolus 3.0 — src/search/root_select.h
// ======================================================================
// 책임: 근사 최선수 랜덤 선택 (DESIGN §4.6).
//
// 포함할 내용:
//   - Move select_move(Worker& main, const SelectionPolicy&, Rng&, SearchStats&)
//   - 깊이 1: 루트 전 수의 정확 점수 사용 / 그 외: 상위 K 후보를 null-window(best - margin)로 검증, 검증 시간 상한 20%
//   - UNIFORM 또는 WEIGHTED(softmax, 온도)
//
// 사용처: search/threads.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "search.h"
#include "../util/rng.h"

namespace dolus::search {

// 근사 최선수 랜덤 선택 (DESIGN §4.6). 메인 쓰레드 Worker 의 루트 수 순서를 후보로 쓴다.
// best: 최종 최선수와 그 점수(차례 기준), depth: 완료 깊이, searchNodes/searchMs: 원래 탐색 비용.
// 상위 K 후보를 창 (best − margin − 1, best + 1) 로 깊이 depth − 1 검증해 best − margin 이상인 수만 남기고,
// 그 가운데서 고른다 (균등 또는 점수 softmax). 검증 비용은 원래 탐색의 verify_budget_pct%(기본 20%, 최소 5000 노드)로
// 제한하고, 넘으면 남은 후보 검증을 생략한다.
// 반환: 고른 수와 점수. 통계(chosen, original_best, candidates)는 stats 에 기록.
struct Selection {
    Move move = MOVE_NONE;
    Value score = 0;
    int candidates = 1;
};

inline Selection select_move(Worker& main, Move best, Value bestScore, int depth, const SelectionPolicy& pol,
                             util::Rng& rng, uint64_t searchNodes, int64_t searchMs, bool timeLimited) {
    Selection sel{best, bestScore, 1};
    if (pol.random_margin_cp <= 0 || best == MOVE_NONE || depth < 1) return sel;
    if (pol.random_until_ply > 0 && main.position().game_ply() >= pol.random_until_ply) return sel;
    if (std::abs(bestScore) >= MATE_IN_MAX_PLY) return sel;  // 메이트 수순은 바꾸지 않는다

    const Value margin = pol.random_margin_cp;
    const Value lo = bestScore - margin - 1, hi = bestScore + 1;
    const int pct = std::max(1, pol.verify_budget_pct);
    const uint64_t nodeBudget = std::max<uint64_t>(5000, searchNodes * uint64_t(pct) / 100);
    const int64_t deadline = timeLimited ? main.elapsed_ms() + std::max<int64_t>(1, searchMs * pct / 100) : 0;
    uint64_t spent = 0;

    struct Cand { Move m; Value s; };
    std::vector<Cand> cands = {{best, bestScore}};
    int checked = 0;
    for (const RootMove& rm : main.root_moves()) {
        if (rm.move == best) continue;
        if (checked++ >= std::max(0, pol.random_max_candidates - 1)) break;
        if (spent >= nodeBudget) break;
        bool ok = false;
        const uint64_t before = main.nodes();
        const Value v = main.verify_root_move(rm.move, lo, hi, depth - 1, nodeBudget - spent, deadline, ok);
        spent += main.nodes() - before;
        if (!ok) break;  // 예산 초과: 남은 후보 생략
        if (v > lo) cands.push_back({rm.move, std::min(v, bestScore)});
    }

    size_t pick = 0;
    if (cands.size() > 1) {
        if (!pol.weighted) {
            pick = size_t(rng.uniform(cands.size()));
        } else {  // softmax: exp((s − best) / (100·T))
            const double T = std::max(0.01, pol.temperature);
            std::vector<double> w;
            double sum = 0;
            for (const Cand& c : cands) {
                w.push_back(std::exp((c.s - bestScore) / (100.0 * T)));
                sum += w.back();
            }
            double x = rng.real01() * sum;
            for (pick = 0; pick + 1 < w.size() && x >= w[pick]; ++pick) x -= w[pick];
        }
    }
    sel.move = cands[pick].m;
    sel.score = cands[pick].s;
    sel.candidates = int(cands.size());
    return sel;
}

}  // namespace dolus::search
