// ======================================================================
// Dolus 3.0 — src/train/dataformat.h
// ======================================================================
// 책임: 학습 샘플 포맷과 데이터 파일 입출력 (DESIGN §6.1).
//
// 포함할 내용:
//   - struct PackedSample (40B, static_assert): occupancy, pieces[16], flags(stm·castling·ep·HCE 기록 여부), ep_file, rule50, result·search_score·hce·hce_prev_own 은 모두 그 포지션의 차례 기준, plies_to_end, ply
//   - pack(const Position&, ...) / unpack(PackedSample, Position&, StateInfo&)
//   - class DataWriter { open_append(path), append_game(samples), committed_count() }
//   - class DataReader { open(path) (꼬리 부분 무시), size(), read(i), shuffle 인덱스 }
//   - truncate_to(path, count) (재개 시 일관성 복구)
//
// 사용처: train/targets.h, train/trainer.h, train/selfplay.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../core/position.h"
#include "../util/fileio.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
