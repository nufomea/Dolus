// ======================================================================
// Dolus 3.0 — src/search/movepick.h
// ======================================================================
// 책임: 단계식 MovePicker.
//
// 포함할 내용:
//   - enum Stage { TT_MOVE, GEN_CAPTURES, GOOD_CAPTURES, KILLERS, COUNTER, GEN_QUIETS, QUIETS, BAD_CAPTURES, EVASION_TT, EVASIONS, QS_TT, QS_CAPTURES, QS_CHECKS }
//   - class MovePicker { 주탐색용 생성자(pos, ttMove, depth, history, killers, counter), QS용 생성자(pos, ttMove, depth); Move next_move(bool skipQuiets) }
//   - 부분 선택 정렬, SEE<0 캡처는 BAD_CAPTURES로 이월
//
// 사용처: search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include "../core/movegen.h"
#include "history.h"

namespace dolus::search {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::search
