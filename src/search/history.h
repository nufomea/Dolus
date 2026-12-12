// ======================================================================
// Dolus 3.0 — src/search/history.h
// ======================================================================
// 책임: 수 정렬 휴리스틱 테이블 (쓰레드별).
//
// 포함할 내용:
//   - struct Killers { Move k[MAX_PLY][2]; }
//   - ButterflyHistory int16[2][64][64], CaptureHistory int16[16][64][6], CounterMoves Move[16][64]
//   - update_with_bonus (gravity: v += b - v*|b|/MAX)
//   - clear() (새 대국 시 선택적)
//
// 사용처: search/movepick.h, search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../core/types.h"

namespace dolus::search {

using namespace core;

inline constexpr int HISTORY_MAX = 16384;

// gravity 갱신: 값이 ±HISTORY_MAX 를 넘지 않고, 큰 값일수록 덜 움직인다
inline void history_update(int16_t& entry, int bonus) {
    bonus = std::clamp(bonus, -HISTORY_MAX, HISTORY_MAX);
    entry = int16_t(entry + bonus - entry * std::abs(bonus) / HISTORY_MAX);
}

// 깊이에 따른 보너스 (컷을 낸 수 +, 먼저 시도했다 실패한 수 −)
inline int history_bonus(int depth) { return std::min(32 * depth * depth + 16 * depth, 1600); }

// from·to 인덱스 (프로모션 종류는 구분하지 않음)
inline int from_to(Move m) { return int(m & 0xFFF); }

// 조용한 수: [차례][from·to]
struct ButterflyHistory {
    int16_t t[COLOR_NB][64 * 64];
    int get(Color c, Move m) const { return t[c][from_to(m)]; }
    void update(Color c, Move m, int bonus) { history_update(t[c][from_to(m)], bonus); }
    void clear() { std::memset(t, 0, sizeof(t)); }
};

// 캡처: [움직인 기물][도착 칸][잡힌 기물 종류]
struct CaptureHistory {
    int16_t t[PIECE_NB][64][PIECE_TYPE_NB];
    int get(Piece moved, Square to, PieceType captured) const { return t[moved][to][captured]; }
    void update(Piece moved, Square to, PieceType captured, int bonus) { history_update(t[moved][to][captured], bonus); }
    void clear() { std::memset(t, 0, sizeof(t)); }
};

// 카운터무브: 상대 직전 수 [움직인 기물][도착 칸] → 응수
struct CounterMoves {
    Move t[PIECE_NB][64];
    Move get(Piece p, Square to) const { return t[p][to]; }
    void set(Piece p, Square to, Move m) { t[p][to] = m; }
    void clear() {
        for (auto& row : t)
            for (Move& m : row) m = MOVE_NONE;
    }
};

// 쓰레드별 정렬 휴리스틱 묶음
struct HistoryTables {
    ButterflyHistory butterfly;
    CaptureHistory capture;
    CounterMoves counter;
    void clear() {
        butterfly.clear();
        capture.clear();
        counter.clear();
    }
};

}  // namespace dolus::search
