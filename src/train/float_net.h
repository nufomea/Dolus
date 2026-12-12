// ======================================================================
// Dolus 3.0 — src/train/float_net.h
// ======================================================================
// 책임: 학습용 float 망 (eval/nnue_arch.h와 같은 구조).
//
// 포함할 내용:
//   - struct FloatNet { std::vector<float> ftW, ftB, outW; float outB; init(Rng&) }
//   - forward(sparse 특징 2관점) → 차례 기준 출력 (cp/100)
//   - backward(grad) → 희소 FT 기울기(활성 행만) + 출력층 기울기
//   - Network quantize() const (클리핑 포함), save/load float 상태
//
// 사용처: train/optimizer.h, train/trainer.h, train/checkpoint.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <vector>

#include "../eval/nnue.h"
#include "../util/rng.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
