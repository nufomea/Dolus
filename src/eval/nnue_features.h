// ======================================================================
// Dolus 3.0 — src/eval/nnue_features.h
// ======================================================================
// 책임: 특징 인덱스 계산 (관점별).
//
// 포함할 내용:
//   - int psq_index(Color perspective, Piece pc, Square sq) (흑 관점은 랭크 반전 + 색 교환)
//   - int castling_index(Color perspective, CastlingRight) / ep_index(Color perspective, File)
//   - active_features(const Position&, Color perspective, out list) (전체 재계산·학습용)
//
// 사용처: eval/nnue_accumulator.h, train/float_net.h, train/trainer.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

#include "../core/types.h"
#include "nnue_arch.h"
#include "../core/position.h"

namespace dolus::eval {

using namespace core;


// 관점(perspective) 좌표계: 백 관점은 그대로, 흑 관점은 랭크를 뒤집고 색을 바꾼다.
// 그래서 "우리 기물"은 항상 0~5, "상대 기물"은 6~11 블록에 놓이고, 우리 진영이 항상 1랭크 쪽이다.
inline int psq_index(Color persp, Piece pc, Square sq) {
    const int rel = color_of(pc) == persp ? 0 : 1;
    const int s = persp == WHITE ? int(sq) : (int(sq) ^ 56);
    return (rel * 6 + (int(type_of(pc)) - 1)) * 64 + s;
}

// 캐슬링 특징: 0 우리 킹사이드, 1 우리 퀸사이드, 2 상대 킹사이드, 3 상대 퀸사이드
inline int castling_index(Color persp, int slot) { (void)persp; return PSQ_FEATURES + slot; }

// castling 비트(WHITE_OO=1, WHITE_OOO=2, BLACK_OO=4, BLACK_OOO=8) → 관점별 4비트 (위 슬롯 순서)
inline int castling_bits(Color persp, int castling) {
    const int w = castling & 3, b = (castling >> 2) & 3;
    return persp == WHITE ? (w | (b << 2)) : (b | (w << 2));
}

// 앙파상 특징: 파일만 쓴다 (관점 반전은 랭크만 뒤집으므로 파일은 그대로)
inline int ep_index(Color persp, int f) { (void)persp; return PSQ_FEATURES + CASTLING_FEATURES + int(f); }

// 한 관점의 활성 특징 전체 (전체 재계산·학습용). 반환: 개수
inline int active_features(const Position& pos, Color persp, int* out) {
    int n = 0;
    Bitboard b = pos.pieces();
    while (b) {
        const Square s = pop_lsb(b);
        out[n++] = psq_index(persp, pos.piece_on(s), s);
    }
    const int cb = castling_bits(persp, pos.castling_rights());
    for (int k = 0; k < CASTLING_FEATURES; ++k)
        if (cb & (1 << k)) out[n++] = castling_index(persp, k);
    if (pos.ep_square() != SQ_NONE) out[n++] = ep_index(persp, file_of(pos.ep_square()));
    return n;
}

}  // namespace dolus::eval
