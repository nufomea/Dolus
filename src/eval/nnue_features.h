// ======================================================================
// Dolus 3.0 — src/eval/nnue_features.h
// ======================================================================
// 책임: 특징 인덱스 계산 (관점별).
//
// 포함할 내용:
//   - int psq_index(Color perspective, Piece pc, Square sq) (흑 관점은 랭크 반전 + 색 교환)
//   - int castling_index(Color perspective, CastlingRight) / ep_index(Color perspective, File)
//   - active_features(const Position&, Color perspective, out list) (전체 재계산·학습용)
//
// 사용처: eval/nnue_accumulator.h, train/float_net.h, train/trainer.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

#include "../core/types.h"
#include "nnue_arch.h"

namespace dolus::eval {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::eval
