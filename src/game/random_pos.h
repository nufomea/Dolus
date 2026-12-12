// ======================================================================
// Dolus 3.0 — src/game/random_pos.h
// ======================================================================
// 책임: 무작위 합법 포지션 생성기 (DESIGN §6.2).
//
// 포함할 내용:
//   - struct RandomPosConfig { material_profile (UNIFORM/GAME_LIKE/BALANCED), max_material_diff, castling_prob, strict_double_check, double start_mix }
//   - bool generate_random_position(Rng&, const RandomPosConfig&, Position&, StateInfo&)
//   - 거부 조건: 비차례 킹 체크, checkers ≥ 3, 합법수 없음, 기물 불충분, (balanced 프로필) 재료 차 초과. HCE는 사용하지 않음
//   - bool validate_position(const Position&, std::string* why) (테스트용)
//
// 사용처: game/match.h, train/selfplay.h, test/unit_tests.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <string>

#include "../core/movegen.h"
#include "../util/rng.h"

namespace dolus::game {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::game
