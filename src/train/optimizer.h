// ======================================================================
// Dolus 3.0 — src/train/optimizer.h
// ======================================================================
// 책임: AdamW와 학습률 스케줄.
//
// 포함할 내용:
//   - struct AdamState { std::vector<float> m, v; std::vector<uint32_t> lastStep (희소 행 지연 갱신) }
//   - class AdamW { step(FloatNet&, Grad&, lr); 상태 직렬화 }
//   - struct LrSchedule { base, decay, step_size; lr(step) }
//
// 사용처: train/trainer.h, train/checkpoint.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cmath>
#include <vector>

#include "float_net.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
