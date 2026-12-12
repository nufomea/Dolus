// ======================================================================
// Dolus 3.0 — src/eval/nnue.h
// ======================================================================
// 책임: 양자화된 NNUE 망 로드/저장과 순전파.
//
// 포함할 내용:
//   - struct Network { int16_t ftW[INPUTS*HIDDEN], ftB[HIDDEN], outW[2*HIDDEN]; int32_t outB; }
//   - bool load(path), bool save(path) (DESIGN §5.2.3 포맷, checksum 검증)
//   - Value evaluate(const Position&, AccumulatorStack&) → 항상 백 기준 cp (내부는 차례 기준 출력을 변환)
//   - inline Network* g_network (엔진 공유, 읽기 전용)
//
// 사용처: eval/evaluate.h, train/float_net.h(양자화 내보내기)
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include "nnue_accumulator.h"
#include "../util/fileio.h"

namespace dolus::eval {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::eval
