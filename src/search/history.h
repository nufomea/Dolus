// ======================================================================
// Dolus 3.0 — src/search/history.h
// ======================================================================
// 책임: 수 정렬 휴리스틱 테이블 (쓰레드별).
//
// 포함할 내용:
//   - struct Killers { Move k[MAX_PLY][2]; }
//   - ButterflyHistory int16[2][64][64], CaptureHistory int16[16][64][6], CounterMoves Move[16][64]
//   - update_with_bonus (gravity: v += b - v*|b|/MAX)
//   - clear() (새 대국 시 선택적)
//
// 사용처: search/movepick.h, search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>
#include <cstring>

#include "../core/types.h"

namespace dolus::search {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::search
