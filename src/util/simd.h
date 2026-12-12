// ======================================================================
// Dolus 3.0 — src/util/simd.h
// ======================================================================
// 책임: NNUE용 int16/int32 벡터 연산 래퍼. __ARM_NEON → NEON, __AVX2__ → AVX2, 그 외 스칼라.
//
// 포함할 내용:
//   - #if defined(__ARM_NEON) #include <arm_neon.h> ...
//   - vec_add_i16 / vec_sub_i16 (accumulator 갱신)
//   - screlu_dot(acc, weights) → int32 (출력층)
//   - SIMD_WIDTH 상수
//
// 사용처: eval/nnue_accumulator.h, eval/nnue.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

namespace dolus::util {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::util
