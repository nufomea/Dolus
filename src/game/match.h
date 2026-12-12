// ======================================================================
// Dolus 3.0 — src/game/match.h
// ======================================================================
// 책임: 엔진 대 엔진 대국과 SPRT.
//
// 포함할 내용:
//   - struct MatchConfig { 엔진 A/B 옵션·망 경로, SearchLimits, games, 시작 포지션(무작위 쌍, 색 교대), adjudication }
//   - struct SprtState { elo0, elo1, alpha, beta; W/D/L; double llr(); Decision decide() }
//   - MatchResult run_match(const MatchConfig&, std::function<void(const MatchProgress&)> on_progress, std::atomic<bool>* stop)
//   - 게임 단위 병렬 (워커별 Engine, threads=1)
//
// 사용처: train/train_loop.h(게이트), test/test_runner.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <string>

#include "game.h"
#include "random_pos.h"
#include "../search/engine.h"

namespace dolus::game {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::game
