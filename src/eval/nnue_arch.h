// ======================================================================
// Dolus 3.0 — src/eval/nnue_arch.h
// ======================================================================
// 책임: NNUE 구조 상수와 파일 헤더 정의.
//
// 포함할 내용:
//   - constexpr int PSQ_FEATURES = 768, EXTRA_FEATURES = 12 (castling 4 + ep 8), INPUTS = 780
//   - constexpr int HIDDEN = 256, QA = 255, QB = 64, SCALE = 400
//   - constexpr char NNUE_MAGIC[8] = "DLS3NNUE"; NNUE_VERSION; arch_hash()
//   - 학습 단위: 망 출력 1.0 = 100cp
//
// 사용처: eval/nnue_features.h, train/float_net.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

#include "../core/types.h"

namespace dolus::eval {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::eval
