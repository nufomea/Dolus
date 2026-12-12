// ======================================================================
// Dolus 3.0 — src/train/trainer.h
// ======================================================================
// 책임: 배치 구성, 손실, 증강, 데이터 병렬 학습.
//
// 포함할 내용:
//   - class Trainer { FloatNet net; AdamW opt; LrSchedule sched; uint64_t step;
//   -   void train_epochs(files, cfg, mode, gen, progress, stop_flag) ; float validate(files) }
//   - 증강: 색 반전(타깃 부호 반전), 미러(캐슬링 없음만)
//   - 차례 기준 타깃과 망 출력(차례 기준)으로 바로 손실 계산 (MSE/Huber/Sigmoid), 관점 변환 없음
//   - 쓰레드별 기울기 버퍼 후 합산
//
// 사용처: train/checkpoint.h, train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <vector>

#include "float_net.h"
#include "optimizer.h"
#include "dataformat.h"
#include "targets.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
