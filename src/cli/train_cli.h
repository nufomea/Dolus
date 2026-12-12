// ======================================================================
// Dolus 3.0 — src/cli/train_cli.h
// ======================================================================
// 책임: `train ...` 명령.
//
// 포함할 내용:
//   - int run_train_command(const std::vector<std::string>& args) : new, config, start, resume, status, export, list
//   - 실행 중 stop/status 입력 처리
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <string>
#include <vector>

#include "../train/train_loop.h"
#include "../util/input.h"

namespace dolus::cli {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::cli
