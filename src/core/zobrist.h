// ======================================================================
// Dolus 3.0 — src/core/zobrist.h
// ======================================================================
// 책임: Zobrist 해시 키 (고정 시드로 항상 동일).
//
// 포함할 내용:
//   - Key psq[16][64], castling[16], ep_file[8], side
//   - void init_zobrist()
//
// 사용처: core/position.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::core, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

#include "types.h"
#include "../util/rng.h"

namespace dolus::core {

struct ZobristKeys {
    Key psq[PIECE_NB][SQUARE_NB];     // materialKey 에서는 [piece][개수] 로도 사용
    Key enpassant[FILE_NB];
    Key castling[CASTLING_RIGHT_NB];
    Key side;
};

inline ZobristKeys Zobrist;

inline void init_zobrist() {
    util::Rng rng(1070372ULL);  // 고정 시드: 실행/플랫폼과 무관하게 같은 키
    for (int pc = 0; pc < PIECE_NB; ++pc)
        for (int s = 0; s < SQUARE_NB; ++s)
            Zobrist.psq[pc][s] = rng.next();
    for (int f = 0; f < FILE_NB; ++f)
        Zobrist.enpassant[f] = rng.next();
    // 캐슬링 키는 권리 비트별 키의 XOR 조합 → 권리 하나 변경을 XOR 한 번으로 처리 가능
    Key bit[4];
    for (Key& k : bit) k = rng.next();
    for (int cr = 0; cr < CASTLING_RIGHT_NB; ++cr) {
        Zobrist.castling[cr] = 0;
        for (int i = 0; i < 4; ++i)
            if (cr & (1 << i))
                Zobrist.castling[cr] ^= bit[i];
    }
    Zobrist.side = rng.next();
}

}  // namespace dolus::core
