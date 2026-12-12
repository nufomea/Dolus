// ======================================================================
// Dolus 3.0 — src/train/train_loop.h
// ======================================================================
// 책임: 세대 루프 오케스트레이션과 중단/재개.
//
// 포함할 내용:
//   - class TrainRun { create(name, mode, from); open(name); start_or_resume(threads_override);
//   -   loop: selfplay → train → quantize/export → (DEEP) gate → checkpoint → log.csv
//   -   stop 요청 시 현재 게임/배치 완료 후 저장, status 출력 }
//   - list_runs(), export_net(name, file), print_status(name)
//
// 사용처: cli/train_cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <string>

#include "selfplay.h"
#include "trainer.h"
#include "checkpoint.h"
#include "../game/match.h"
#include "../util/input.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
