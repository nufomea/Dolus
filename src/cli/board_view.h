// ======================================================================
// Dolus 3.0 — src/cli/board_view.h
// ======================================================================
// 책임: ASCII 보드 출력.
//
// 포함할 내용:
//   - void print_board(std::ostream&, const Position&, bool flipped, Move lastMove)
//   - 평가 막대(호출자가 넘긴 관점; 대국 화면은 둔 쪽 입장) 표시, 기물 기호(영문자)
//
// 사용처: cli/play_session.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <ostream>
#include <string>

#include "../core/position.h"

namespace dolus::cli {

using namespace core;

// ASCII 보드. 백 기물은 대문자, 흑 기물은 소문자, 빈 칸은 '.'. flipped = 흑이 아래.
// 칸은 3글자이고, 마지막 수의 출발 칸은 "[ ]", 도착 칸은 "[P]" 처럼 괄호로 감싼다. 좌표는 네 변에 표시.
//      a  b  c  d  e  f  g  h
//   +------------------------+
// 4 | .  .  .  . [P] .  .  . | 4
// 2 | P  P  P  P [ ] P  P  P | 2
inline void print_board(std::ostream& out, const Position& pos, bool flipped, Move lastMove = MOVE_NONE) {
    const Square lf = lastMove ? from_sq(lastMove) : SQ_NONE, lt = lastMove ? to_sq(lastMove) : SQ_NONE;
    std::string files = "     ";
    for (int j = 0; j < 8; ++j) {
        files += ' ';
        files += char('a' + (flipped ? 7 - j : j));
        files += ' ';
    }
    out << files << "\n   +------------------------+\n";
    for (int i = 0; i < 8; ++i) {
        const int r = flipped ? i : 7 - i;
        out << ' ' << char('1' + r) << " |";
        for (int j = 0; j < 8; ++j) {
            const int f = flipped ? 7 - j : j;
            const Square s = make_square(f, r);
            const Piece pc = pos.piece_on(s);
            const bool mark = s == lf || s == lt;
            const char c = pc == NO_PIECE ? (mark ? ' ' : '.') : " PNBRQK  pnbrqk"[pc];
            out << (mark ? '[' : ' ') << c << (mark ? ']' : ' ');
        }
        out << "| " << char('1' + r) << "\n";
    }
    out << "   +------------------------+\n" << files << "\n   차례: " << (pos.side_to_move() == WHITE ? "백" : "흑");
    if (pos.checkers()) out << " (체크)";
    out << "\n";
}

// 평가 막대: [#####.....] — 넘긴 관점에서 유리할수록 # 가 많다 (±5폰에서 포화)
inline std::string eval_bar(Value v, int width = 20) {
    const double clipped = std::clamp(v / 100.0, -5.0, 5.0);
    const int filled = int((clipped + 5.0) / 10.0 * width + 0.5);
    std::string bar = "[";
    for (int i = 0; i < width; ++i) bar += i < filled ? '#' : '.';
    return bar + "]";
}

}  // namespace dolus::cli
