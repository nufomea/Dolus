// ======================================================================
// Dolus 3.0 — src/cli/uci.h
// ======================================================================
// 책임: UCI 프로토콜 루프 (DESIGN §7.3).
//
// 포함할 내용:
//   - void uci_loop(Settings&)
//   - 옵션: Hash, Threads, EvalFile, EvalMode, HceWeight, RandomMargin, RandomPlies, KeepTT, ClearHash
//   - info 점수는 차례 기준으로 변환
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <string>

#include "settings.h"
#include "../search/engine.h"
#include "../game/notation.h"
#include "../util/input.h"

namespace dolus::cli {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::cli
