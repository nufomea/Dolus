// ======================================================================
// Dolus 3.0 — src/train/train_config.h
// ======================================================================
// 책임: 학습 설정 (runs/<name>/config.cfg).
//
// 포함할 내용:
//   - enum class TrainMode { FAST, DEEP }
//   - struct CommonCfg { workers, games_per_gen, epochs, window_gens, batch, lr, wd, lr_decay, max_plies, loss(MSE/HUBER/SIGMOID), flip_aug, mirror_aug, ckpt_every_games, ckpt_every_batches, RandomPosConfig 항목 }
//   - struct FastCfg { qsearch, random_margin=30, epsilon=0.05, gamma=0.99, w_res=1.0, w_hce=1.0, w_imp=0.5 }
//   - struct DeepCfg { depth=6, nodes=8000, random_margin=15, random_until_ply=16, gamma=0.995, lambda=0.3, h0=0 (HCE 미사용, 선택), h_min=0, anneal_gens=0, record_hce=false, filter_check, filter_capture, adjudicate, gate_every=2, gate_nodes=5000, sprt(elo0=0, elo1=10, alpha=beta=0.05, max_games=400) }
//   - load/save, uint32_t hash()
//
// 사용처: train/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <string>

#include "../util/kvconfig.h"

namespace dolus::train {

// TODO: 구현 (docs/DESIGN.md §10 로드맵 참조)

}  // namespace dolus::train
