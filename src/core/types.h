// ======================================================================
// Dolus 3.0 — src/core/types.h
// ======================================================================
// 책임: 엔진 전역 기본 타입과 상수.
//
// 포함할 내용:
//   - enum Color, PieceType, Piece, Square(0..63, a1=0), File, Rank
//   - using Value = int32_t (centipawn, 폰=100); VALUE_MATE=32000, VALUE_INF, MATE_IN_MAX_PLY, MAX_PLY=128
//   - using Depth = int; using Key = uint64_t; using Bitboard = uint64_t
//   - Move(16bit): from(6)|to(6)|flags(4) — 플래그 표는 DESIGN §3.1; make_move, from_sq, to_sq, flags, is_capture, is_promotion, promo_type, is_castle, is_ep
//   - MOVE_NONE, MOVE_NULL; struct ExtMove { Move move; int32_t score; }
//   - enum CastlingRight (WK=1,WQ=2,BK=4,BQ=8)
//   - enum Bound { BOUND_NONE, UPPER, LOWER, EXACT }
//   - mate_in(ply), mated_in(ply), flip_square(sq)
//
// 사용처: 모든 모듈
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::core, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

namespace dolus::core {

using Bitboard = uint64_t;
using Key = uint64_t;
using Value = int32_t;  // centipawn (폰 = 100)
using Depth = int;
using Move = uint16_t;  // from(6) | to(6) << 6 | flags(4) << 12

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;

// ---------------------------------------------------------------- 색, 기물
enum Color : int { WHITE, BLACK, COLOR_NB };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int {
    ALL_PIECES = 0,
    NO_PIECE_TYPE = 0,
    PAWN = 1, KNIGHT, BISHOP, ROOK, QUEEN, KING,
    PIECE_TYPE_NB = 7
};

enum Piece : int {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 9, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    PIECE_NB = 16
};

constexpr Piece make_piece(Color c, PieceType pt) { return Piece((c << 3) + pt); }
constexpr PieceType type_of(Piece p) { return PieceType(p & 7); }
constexpr Color color_of(Piece p) { return Color(p >> 3); }

// SEE, 재료 합 계산용 기물 가치 (DESIGN §5.1.3의 mg 값)
constexpr Value PieceValue[PIECE_TYPE_NB] = {0, 100, 310, 330, 480, 950, 0};

// ---------------------------------------------------------------- 칸
// clang-format off
enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE, SQUARE_NB = 64
};
// clang-format on

enum File : int { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H, FILE_NB };
enum Rank : int { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, RANK_NB };

enum Direction : int {
    NORTH = 8, EAST = 1, SOUTH = -8, WEST = -1,
    NORTH_EAST = 9, NORTH_WEST = 7, SOUTH_EAST = -7, SOUTH_WEST = -9
};

constexpr Square operator+(Square s, int d) { return Square(int(s) + d); }
constexpr Square operator-(Square s, int d) { return Square(int(s) - d); }
inline Square& operator++(Square& s) { return s = Square(int(s) + 1); }

constexpr Square make_square(int f, int r) { return Square((r << 3) + f); }
constexpr int file_of(Square s) { return s & 7; }
constexpr int rank_of(Square s) { return s >> 3; }
constexpr bool is_ok(Square s) { return s >= SQ_A1 && s <= SQ_H8; }
constexpr Square flip_rank(Square s) { return Square(s ^ 56); }  // 색 반전용 랭크 미러
constexpr int relative_rank(Color c, int r) { return c == WHITE ? r : 7 - r; }
constexpr int relative_rank(Color c, Square s) { return relative_rank(c, rank_of(s)); }
constexpr Square relative_square(Color c, Square s) { return c == WHITE ? s : flip_rank(s); }
constexpr int pawn_push(Color c) { return c == WHITE ? NORTH : SOUTH; }

// ---------------------------------------------------------------- 캐슬링
enum CastlingRights : int {
    NO_CASTLING = 0,
    WHITE_OO = 1, WHITE_OOO = 2, BLACK_OO = 4, BLACK_OOO = 8,
    KING_SIDE = WHITE_OO | BLACK_OO,
    QUEEN_SIDE = WHITE_OOO | BLACK_OOO,
    WHITE_CASTLING = WHITE_OO | WHITE_OOO,
    BLACK_CASTLING = BLACK_OO | BLACK_OOO,
    ANY_CASTLING = 15,
    CASTLING_RIGHT_NB = 16
};

// ---------------------------------------------------------------- 수 (16bit)
// flags: 0 조용한 수, 1 폰 2칸 전진, 2 킹사이드 캐슬, 3 퀸사이드 캐슬,
//        4 캡처, 5 앙파상, 8~11 프로모션 N/B/R/Q, 12~15 캡처+프로모션 N/B/R/Q
enum MoveFlag : int {
    FLAG_QUIET = 0,
    FLAG_DOUBLE_PUSH = 1,
    FLAG_KING_CASTLE = 2,
    FLAG_QUEEN_CASTLE = 3,
    FLAG_CAPTURE = 4,
    FLAG_EP = 5,
    FLAG_PROMO = 8,           // + (promo - KNIGHT)
    FLAG_PROMO_CAPTURE = 12   // + (promo - KNIGHT)
};

constexpr Move MOVE_NONE = 0;
constexpr Move MOVE_NULL = 65;  // from = to = b1 : 생성기가 절대 만들지 않는 값

constexpr Move make_move(Square from, Square to, int flags) {
    return Move(int(from) | (int(to) << 6) | (flags << 12));
}
constexpr Square from_sq(Move m) { return Square(m & 63); }
constexpr Square to_sq(Move m) { return Square((m >> 6) & 63); }
constexpr int move_flags(Move m) { return m >> 12; }
constexpr bool is_capture(Move m) { return (m >> 12) & 4; }        // 4, 5, 12~15
constexpr bool is_promotion(Move m) { return (m >> 12) & 8; }      // 8~15
constexpr PieceType promotion_type(Move m) { return PieceType(KNIGHT + ((m >> 12) & 3)); }
constexpr bool is_castle(Move m) { return ((m >> 12) & 0xE) == 2; }  // 2, 3
constexpr bool is_ep(Move m) { return (m >> 12) == FLAG_EP; }
constexpr bool is_double_push(Move m) { return (m >> 12) == FLAG_DOUBLE_PUSH; }

struct ExtMove {
    Move move;
    int32_t score;
};
inline bool operator<(const ExtMove& a, const ExtMove& b) { return a.score < b.score; }

// ---------------------------------------------------------------- 평가값
enum Bound : int { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

constexpr Value VALUE_ZERO = 0;
constexpr Value VALUE_DRAW = 0;
constexpr Value VALUE_MATE = 32000;
constexpr Value VALUE_INF = 32001;
constexpr Value VALUE_NONE = 32002;
constexpr Value MATE_IN_MAX_PLY = VALUE_MATE - MAX_PLY;
constexpr Value MATED_IN_MAX_PLY = -MATE_IN_MAX_PLY;

constexpr Value mate_in(int ply) { return VALUE_MATE - ply; }
constexpr Value mated_in(int ply) { return -VALUE_MATE + ply; }

}  // namespace dolus::core
