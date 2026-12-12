// ======================================================================
// Dolus 3.0 — src/train/targets.h
// ======================================================================
// 책임: 모드별 학습 타깃 계산 (단위 cp/100, 차례 기준).
//
// 포함할 내용:
//   - float target_fast(const PackedSample&, const FastCfg&) : w_res·γ^n·R + w_hce·hce/100 + w_imp·(hce - hce_prev_own)/100
//   - float target_deep(const PackedSample&, const DeepCfg&, int gen) : (1-λ-h)·S + λ·γ^n·R·0.4 + h·hce/100, h는 선택(기본 0 → (1-λ)·S + λ·G), h0>0이면 anneal_gens에 따라 감소 또는 고정
//   - bool keep_sample_deep(...) (체크 중/캡처 최선수 필터)
//   - clip ±20
//
// 사용처: train/trainer.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include "train_config.h"
#include "dataformat.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
