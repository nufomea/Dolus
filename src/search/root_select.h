// ======================================================================
// Dolus 3.0 — src/search/root_select.h
// ======================================================================
// 책임: 근사 최선수 랜덤 선택 (DESIGN §4.6).
//
// 포함할 내용:
//   - Move select_move(Worker& main, const SelectionPolicy&, Rng&, SearchStats&)
//   - 깊이 1: 루트 전 수의 정확 점수 사용 / 그 외: 상위 K 후보를 null-window(best - margin)로 검증, 검증 시간 상한 20%
//   - UNIFORM 또는 WEIGHTED(softmax, 온도)
//
// 사용처: search/threads.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include "search.h"
#include "../util/rng.h"

namespace dolus::search {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::search
