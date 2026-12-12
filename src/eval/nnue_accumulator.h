// ======================================================================
// Dolus 3.0 — src/eval/nnue_accumulator.h
// ======================================================================
// 책임: Accumulator와 증분/지연 갱신, 캐시 ("이전 정보 재활용").
//
// 포함할 내용:
//   - struct alignas(64) Accumulator { int16_t v[2][HIDDEN]; bool computed[2]; }
//   - class AccumulatorStack { Accumulator acc[MAX_PLY+1]; push(DirtyPieces), pop(), ensure_computed(pos) (마지막 계산 조상부터 지연 갱신) }
//   - class RootCache { 마지막 전체 계산 accumulator + 비트보드 보관, 새 루트를 차이만 반영해 생성 }
//   - refresh(pos, Color) (처음부터 계산)
//
// 사용처: eval/nnue.h, search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include "nnue_arch.h"
#include "nnue_features.h"
#include "../core/position.h"
#include "../util/simd.h"

namespace dolus::eval {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::eval
