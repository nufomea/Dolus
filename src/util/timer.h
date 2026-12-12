// ======================================================================
// Dolus 3.0 — src/util/timer.h
// ======================================================================
// 책임: 단조 시계와 스톱워치. 시간 제한, NPS 계산, 학습 소요 시간 측정에 사용.
//
// 포함할 내용:
//   - TimePoint now_ms() / now_us()
//   - class Stopwatch { start(), elapsed_ms() }
//
// 사용처: search/timeman.h, test/perft.h, train/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <chrono>
#include <cstdint>

namespace dolus::util {

using TimePoint = int64_t;

inline TimePoint now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

inline TimePoint now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

class Stopwatch {
public:
    Stopwatch() { start(); }
    void start() { t0_ = now_us(); }
    TimePoint elapsed_us() const { return now_us() - t0_; }
    TimePoint elapsed_ms() const { return elapsed_us() / 1000; }

private:
    TimePoint t0_ = 0;
};

}  // namespace dolus::util
