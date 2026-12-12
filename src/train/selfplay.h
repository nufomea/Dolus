// ======================================================================
// Dolus 3.0 — src/train/selfplay.h
// ======================================================================
// 책임: 자기대국 워커 (게임 단위 병렬). 엔진 평가는 NNUE 모드 고정. HCE는 샘플의 정답 구성요소(hce, hce_prev_own) 계산에만 사용.
//
// 포함할 내용:
//   - struct SelfplayJob { mode, 시작 포지션 설정, 엔진 제한(FAST: depth 1 / DEEP: depth·nodes), SelectionPolicy, epsilon }
//   - class SelfplayRunner { run(games, DataWriter&, Rng seeds, progress, std::atomic<bool>* stop) }
//   - 게임 종료 후 result, plies_to_end, hce_prev_own(같은 쪽 직전 수 직후 HCE) 채움 (DEEP: h>0 또는 record_hce일 때만 HCE 계산)
//   - 조기 판정 (DEEP), max_plies 무승부
//
// 사용처: train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <functional>
#include <vector>

#include "../game/game.h"
#include "../game/random_pos.h"
#include "../search/engine.h"
#include "../eval/hce.h"  // 정답 구성요소 계산 전용
#include "dataformat.h"
#include "train_config.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
