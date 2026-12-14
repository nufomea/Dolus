// ======================================================================
// Dolus 3.0 — src/train/targets.h
// ======================================================================
// 책임: 모드별 학습 타깃 계산 (단위 cp/100, 차례 기준).
//
// 포함할 내용:
//   - float target_fast(const PackedSample&, const FastCfg&) : w_res·γ^n·R + w_hce·hce/100 + w_imp·(hce - hce_prev_own)/100 + w_trap·trap/100
//   - int material_qs_gain(pos), bool is_noisy(pos, margin) : 조용한 샘플 판정 (캡처·SEE≥0 만의 재료 QS)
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

#include "../core/movegen.h"
#include "train_config.h"
#include "dataformat.h"

namespace dolus::train {

// ---- 조용한 샘플 판정 ---------------------------------------------------------
// 재료만 보는 정지 탐색: 차례 쪽이 캡처(SEE ≥ 0, 퀸 프로모션 포함)로 얻을 수 있는 재료 이득 (cp, ≥ 0).
// 상대도 같은 방식으로 되받는다 (negamax, 서 있기 = 0). 깊이 제한으로 비용을 묶는다. 체크 중이면 0 (근사).
inline int material_qs(core::Position& pos, int alpha, int beta, int depth) {
    if (0 >= beta) return 0;
    alpha = std::max(alpha, 0);
    if (depth <= 0 || pos.checkers()) return 0;  // 체크 중엔 캡처 생성기를 쓸 수 없다 (재료만 보는 근사: 서 있기)
    core::ExtMove list[core::MAX_MOVES];
    core::ExtMove* end = core::generate<core::CAPTURES>(pos, list);
    int best = 0;
    for (core::ExtMove* e = list; e != end; ++e) {
        const core::Move m = e->move;
        if (!pos.is_legal(m) || !pos.see_ge(m, 0)) continue;
        int val = core::is_ep(m) ? core::PieceValue[core::PAWN]
                                 : core::PieceValue[core::type_of(pos.piece_on(core::to_sq(m)))];
        if (core::is_promotion(m)) val += core::PieceValue[core::promotion_type(m)] - core::PieceValue[core::PAWN];
        core::StateInfo st;
        pos.do_move(m, st);
        const int v = val - material_qs(pos, val - beta, val - alpha, depth - 1);
        pos.undo_move(m);
        if (v > best) {
            best = v;
            if (v > alpha) alpha = v;
            if (v >= beta) break;
        }
    }
    return best;
}
constexpr int QUIET_QS_DEPTH = 8;
inline int material_qs_gain(core::Position& pos) { return material_qs(pos, -100000, 100000, QUIET_QS_DEPTH); }
// 시끄러운 포지션: 체크 중이거나, 캡처로 margin 보다 큰 재료 이득이 있다 (= 정적 평가와 QS 가 크게 다를 포지션)
inline bool is_noisy(core::Position& pos, int margin) { return pos.checkers() || material_qs_gain(pos) > margin; }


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
    const double t = std::min(1.0, double(std::max(0, gen - c.stage_start)) / c.anneal_gens);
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
