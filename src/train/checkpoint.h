// ======================================================================
// Dolus 3.0 — src/train/checkpoint.h
// ======================================================================
// 책임: 학습 상태 전체 저장·복원 (이어하기).
//
// 포함할 내용:
//   - struct TrainState { mode, cfg_hash, gen, phase(SELFPLAY/TRAIN/GATE), games_done, committed_samples(파일별), step, epoch_pos, h_state, Rng 상태들, best_net, gate W/D/L·LLR }
//   - bool save_checkpoint(dir, const TrainState&, const Trainer&) (원자적 저장, .prev 보관, crc)
//   - bool load_checkpoint(dir, TrainState&, Trainer&) (crc 실패 시 .prev)
//
// 사용처: train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <string>

#include "trainer.h"
#include "train_config.h"
#include "../util/fileio.h"
#include "../util/rng.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
