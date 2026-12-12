// ======================================================================
// Dolus 3.0 — src/train/targets.h
// ======================================================================
// 책임: 모드별 학습 타깃 계산 (단위 cp/100, 차례 기준).
//
// 포함할 내용:
//   - float target_fast(const PackedSample&, const FastCfg&) : w_res·γ^n·R + w_hce·hce/100 + w_imp·(hce - hce_prev_own)/100
//   - float target_deep(const PackedSample&, const DeepCfg&, int gen) : (1-λ-h)·S + λ·γ^n·R·0.4 + h·hce/100, h는 선택(기본 0 → (1-λ)·S + λ·G), h0>0이면 anneal_gens에 따라 감소 또는 고정
//   - (DEEP 필터: 체크 중/캡처 최선수는 자기대국 기록 단계에서 거른다, M9)
//   - clip ±20
//
// 사용처: train/trainer.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>

#include "train_config.h"
#include "dataformat.h"

namespace dolus::train {


constexpr float TARGET_CLIP = 20.0f;  // ±2000cp

inline float clip_target(float t) { return std::max(-TARGET_CLIP, std::min(TARGET_CLIP, t)); }

// 모드 A (FAST): w_res·γ^n·R + w_hce·hce/100 + w_imp·(hce − hce_prev_own)/100,  R = ±10 / 0 (차례 기준)
inline float target_fast(const PackedSample& s, const TrainConfig& c) {
    const double R = 10.0 * s.result;
    const double G = std::pow(c.fast_gamma, double(s.plies_to_end)) * R;
    const double H = s.hce / 100.0;
    const double I = (s.hce - s.hce_prev_own) / 100.0;
    return clip_target(float(c.w_res * G + c.w_hce * H + c.w_imp * I));
}

// 모드 B (DEEP, M9 에서 사용): (1−λ−h)·S + λ·G + h·H.  G = γ^n·R(±1)·4,  S = clip(score, ±2000)/100
inline double deep_h(const TrainConfig& c, int gen) {
    if (c.h0 <= 0) return 0.0;
    if (c.anneal_gens <= 0) return c.h0;
    const double t = std::min(1.0, double(gen) / c.anneal_gens);
    return c.h0 + (c.h_min - c.h0) * t;
}
inline float target_deep(const PackedSample& s, const TrainConfig& c, int gen) {
    const double S = std::max(-2000, std::min(2000, int(s.search_score))) / 100.0;
    const double G = std::pow(c.deep_gamma, double(s.plies_to_end)) * s.result * 4.0;
    const double h = s.has_hce() ? deep_h(c, gen) : 0.0;
    const double H = s.hce / 100.0;
    return clip_target(float((1.0 - c.lambda - h) * S + c.lambda * G + h * H));
}

inline float compute_target(const PackedSample& s, const TrainConfig& c, int gen) {
    return c.mode == TrainMode::FAST ? target_fast(s, c) : target_deep(s, c, gen);
}

}  // namespace dolus::train
