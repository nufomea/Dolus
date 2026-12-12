// ======================================================================
// Dolus 3.0 — src/search/threads.h
// ======================================================================
// 책임: Lazy SMP 쓰레드 풀.
//
// 포함할 내용:
//   - class ThreadPool { set_size(n); start_thinking(const Position&, history keys, limits, policy); stop(); wait(); BestResult result(); uint64_t total_nodes() }
//   - 헬퍼 깊이 skip 테이블, 결과 선택(완료 깊이·점수 투표)
//   - std::thread 미지원 환경 → threads=1 동기 실행으로 대체
//
// 사용처: search/engine.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "search.h"
#include "root_select.h"

namespace dolus::search {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::search
