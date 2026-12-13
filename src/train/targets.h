// ======================================================================
// Dolus 3.0 — src/train/targets.h
// ======================================================================
// 책임: 모드별 학습 타깃 계산 (단위 cp/100, 차례 기준).
//
// 포함할 내용:
//   - float target_fast(const PackedSample&, const FastCfg&) : w_res·γ^n·R + w_hce·hce/100 + w_imp·(hce - hce_prev_own)/100 + w_trap·trap/100
//   - int trap_trend(h0, h2, h4) : 같은 쪽 HCE 가 내려갔다가 오르면 +, 올랐다가 내려가면 − (함정 수 보정)
//   - float target_deep(const PackedSample&, const DeepCfg&, int gen) : (1-λ-h)·S + λ·γ^n·R·0.4 + h·hce/100, h는 선택(기본 0 → (1-λ)·S + λ·G), h0>0이면 anneal_gens에 따라 감소 또는 고정
//   - (DEEP 필터: 체크 중/캡처 최선수는 자기대국 기록 단계에서 거른다)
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

// 함정 수 추세 (cp, 차례 기준). h0 = hce(s_t), h2 = hce(s_{t+2}), h4 = hce(s_{t+4}) — 모두 s_t 의 차례 쪽 관점.
//   내려갔다가 오름 (h2 < h0, h4 > h2): +min(h0 − h2, h4 − h2)   → s_t 에서 둔 쪽이 함정을 판 것 (가점)
//   올랐다가 내려감 (h2 > h0, h4 < h2): −min(h2 − h0, h2 − h4)   → 상대 함정에 걸려든 것 (감점)
//   그 밖 0. ±TrapTrendCap 으로 자른다. 상대 차례 샘플은 자기 관점의 h 로 따로 계산되므로 부호가 자연히 반대가 된다.
constexpr int TrapTrendCap = 300;
inline int trap_trend(int h0, int h2, int h4) {
    int t = 0;
    if (h2 < h0 && h4 > h2) t = std::min(h0 - h2, h4 - h2);
    else if (h2 > h0 && h4 < h2) t = -std::min(h2 - h0, h2 - h4);
    return std::clamp(t, -TrapTrendCap, TrapTrendCap);
}

// 모드 A (FAST): w_res·γ^n·R + w_hce·hce/100 + w_imp·(hce − hce_prev_own)/100 + w_trap·trap/100,  R = ±10 / 0 (차례 기준)
inline float target_fast(const PackedSample& s, const TrainConfig& c) {
    const double R = 10.0 * s.result;
    const double G = std::pow(c.fast_gamma, double(s.plies_to_end)) * R;
    const double H = s.hce / 100.0;
    const double I = (s.hce - s.hce_prev_own) / 100.0;
    const double T = s.trap / 100.0;
    return clip_target(float(c.w_res * G + c.w_hce * H + c.w_imp * I + c.w_trap * T));
}

// 모드 B (DEEP): (1−λ−h)·S + λ·G + h·H.  G = γ^n·R(±1)·4,  S = clip(score, ±2000)/100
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
