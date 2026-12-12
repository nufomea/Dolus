// ======================================================================
// Dolus 3.0 — src/search/timeman.h
// ======================================================================
// 책임: 시간 관리: soft/hard 제한 계산.
//
// 포함할 내용:
//   - class TimeManager { init(limits, stm, ply); soft_ms(), hard_ms(); bool should_start_next_iteration(elapsed, lastIterTime) }
//   - 공식: soft = remaining/30 + inc*3/4, hard = min(remaining/4, soft*4); 수당 시간 지정 시 soft=hard
//
// 사용처: search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cstdint>

#include "limits.h"
#include "../util/timer.h"

namespace dolus::search {

// soft: 다음 IDS 반복을 시작할지 판단하는 기준 (시계 대국에서만 사용)
// hard: 도달하면 즉시 중단
class TimeManager {
public:
    void init(const SearchLimits& l, Color us) {
        start_ = util::now_ms();
        soft_ = hard_ = 0;
        useSoft_ = false;
        if (l.infinite) return;
        if (l.use_clock()) {
            const int64_t remaining = std::max<int64_t>(1, us == WHITE ? l.wtime : l.btime);
            const int64_t inc = us == WHITE ? l.winc : l.binc;
            const int64_t mtg = l.movestogo > 0 ? l.movestogo : 30;
            const int64_t overhead = std::max<int64_t>(0, l.overhead_ms);  // 입출력 지연 여유 (기본 20ms)
            int64_t soft = remaining / mtg + inc * 3 / 4;
            int64_t hard = std::min(remaining / 4, soft * 4);
            hard = std::max<int64_t>(1, std::min(hard, remaining - overhead));
            soft = std::max<int64_t>(1, std::min(soft, hard));
            soft_ = soft;
            hard_ = hard;
            useSoft_ = true;
        }
        // 수당 시간: 제한에 도달할 때까지 탐색 (시계와 함께 지정되면 더 작은 쪽)
        if (l.time_ms > 0) {
            hard_ = hard_ ? std::min<int64_t>(hard_, l.time_ms) : l.time_ms;
            if (useSoft_) soft_ = std::min(soft_, hard_);
        }
    }

    int64_t elapsed() const { return util::now_ms() - start_; }
    bool has_hard() const { return hard_ > 0; }
    int64_t hard() const { return hard_; }
    int64_t soft() const { return soft_; }
    bool hard_reached() const { return hard_ > 0 && elapsed() >= hard_; }

    // 직전 반복 시간 × 2 가 남은 soft 시간을 넘으면 다음 반복을 시작하지 않는다
    bool should_start_next(int64_t lastIterationMs) const {
        if (hard_reached()) return false;
        if (!useSoft_) return true;
        return elapsed() + 2 * lastIterationMs <= soft_;
    }

private:
    util::TimePoint start_ = 0;
    int64_t soft_ = 0, hard_ = 0;
    bool useSoft_ = false;
};

}  // namespace dolus::search
