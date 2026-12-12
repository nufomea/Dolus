// ======================================================================
// Dolus 3.0 — src/core/bitboard.h
// ======================================================================
// 책임: 비트보드 연산, 각종 마스크, 리퍼 공격 테이블, 매직 비트보드 슬라이더 공격.
//
// 포함할 내용:
//   - popcount, lsb, msb, pop_lsb, shift<Dir>, more_than_one
//   - FileBB/RankBB, adjacent_files, forward_ranks, passed_pawn_mask, pawn_attack_span, king_zone
//   - between_bb[64][64], line_bb[64][64]
//   - pawn_attacks[2][64], knight_attacks[64], king_attacks[64]
//   - struct Magic { mask, magic, shift, Bitboard* attacks }; rook_attacks(sq, occ), bishop_attacks(sq, occ), queen_attacks
//   - attacks_bb<PieceType>(sq, occ)
//   - void init_bitboards() (매직은 고정 시드 탐색, 상수 출력 기능)
//
// 사용처: core/zobrist.h 이후 모든 상위 모듈
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::core, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>
#include <cstdlib>

#include "types.h"
#include "../util/rng.h"

namespace dolus::core {

// ---------------------------------------------------------------- 상수 마스크
constexpr Bitboard FileABB = 0x0101010101010101ULL;
constexpr Bitboard FileBBB = FileABB << 1;
constexpr Bitboard FileGBB = FileABB << 6;
constexpr Bitboard FileHBB = FileABB << 7;
constexpr Bitboard Rank1BB = 0xFFULL;
constexpr Bitboard Rank2BB = Rank1BB << 8;
constexpr Bitboard Rank3BB = Rank1BB << 16;
constexpr Bitboard Rank4BB = Rank1BB << 24;
constexpr Bitboard Rank5BB = Rank1BB << 32;
constexpr Bitboard Rank6BB = Rank1BB << 40;
constexpr Bitboard Rank7BB = Rank1BB << 48;
constexpr Bitboard Rank8BB = Rank1BB << 56;
constexpr Bitboard DarkSquares = 0xAA55AA55AA55AA55ULL;  // a1 = 어두운 칸

constexpr Bitboard square_bb(Square s) { return 1ULL << s; }
constexpr Bitboard file_bb(int f) { return FileABB << f; }
constexpr Bitboard rank_bb(int r) { return Rank1BB << (8 * r); }

// ---------------------------------------------------------------- 비트 연산
inline int popcount(Bitboard b) { return __builtin_popcountll(b); }
inline Square lsb(Bitboard b) { return Square(__builtin_ctzll(b)); }
inline Square msb(Bitboard b) { return Square(63 ^ __builtin_clzll(b)); }
inline Square pop_lsb(Bitboard& b) {
    const Square s = lsb(b);
    b &= b - 1;
    return s;
}
constexpr bool more_than_one(Bitboard b) { return b & (b - 1); }

template <int D>
constexpr Bitboard shift(Bitboard b) {
    return D == NORTH        ? b << 8
         : D == SOUTH        ? b >> 8
         : D == EAST         ? (b & ~FileHBB) << 1
         : D == WEST         ? (b & ~FileABB) >> 1
         : D == NORTH_EAST   ? (b & ~FileHBB) << 9
         : D == NORTH_WEST   ? (b & ~FileABB) << 7
         : D == SOUTH_EAST   ? (b & ~FileHBB) >> 7
         : D == SOUTH_WEST   ? (b & ~FileABB) >> 9
                             : 0;
}

template <Color C>
constexpr Bitboard pawn_attacks_bb(Bitboard b) {
    return C == WHITE ? shift<NORTH_WEST>(b) | shift<NORTH_EAST>(b)
                      : shift<SOUTH_WEST>(b) | shift<SOUTH_EAST>(b);
}

// ---------------------------------------------------------------- 폰 구조용 마스크
constexpr Bitboard adjacent_files_bb(int f) { return shift<EAST>(file_bb(f)) | shift<WEST>(file_bb(f)); }
// c 쪽에서 볼 때 s보다 앞쪽(전진 방향) 랭크 전체
constexpr Bitboard forward_ranks_bb(Color c, Square s) {
    return c == WHITE ? ~Rank1BB << (8 * relative_rank(WHITE, s)) : ~Rank8BB >> (8 * relative_rank(BLACK, s));
}
constexpr Bitboard forward_file_bb(Color c, Square s) { return forward_ranks_bb(c, s) & file_bb(file_of(s)); }
// s의 폰이 전진하며 공격할 수 있는 모든 칸
constexpr Bitboard pawn_attack_span(Color c, Square s) { return forward_ranks_bb(c, s) & adjacent_files_bb(file_of(s)); }
// 통과 폰 판정 범위 (앞쪽 같은 파일 + 인접 파일)
constexpr Bitboard passed_pawn_span(Color c, Square s) { return pawn_attack_span(c, s) | forward_file_bb(c, s); }

// ---------------------------------------------------------------- 테이블
struct Magic {
    Bitboard mask = 0;
    Bitboard magic = 0;
    Bitboard* attacks = nullptr;
    unsigned shift = 0;
    unsigned index(Bitboard occupied) const {
        return unsigned(((occupied & mask) * magic) >> shift);
    }
};

inline uint8_t SquareDistance[SQUARE_NB][SQUARE_NB];
inline Bitboard BetweenBB[SQUARE_NB][SQUARE_NB];  // 두 칸 사이(양 끝 제외)
inline Bitboard LineBB[SQUARE_NB][SQUARE_NB];     // 두 칸을 지나는 직선 전체(양 끝 포함)
inline Bitboard PseudoAttacks[PIECE_TYPE_NB][SQUARE_NB];  // 빈 보드 기준
inline Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
inline Magic RookMagics[SQUARE_NB];
inline Magic BishopMagics[SQUARE_NB];
inline Bitboard RookTable[0x19000];
inline Bitboard BishopTable[0x1480];

inline int distance(Square a, Square b) { return SquareDistance[a][b]; }
inline Bitboard between_bb(Square a, Square b) { return BetweenBB[a][b]; }
inline Bitboard line_bb(Square a, Square b) { return LineBB[a][b]; }
inline bool aligned(Square a, Square b, Square c) { return LineBB[a][b] & square_bb(c); }

template <PieceType Pt>
inline Bitboard attacks_bb(Square s, Bitboard occupied) {
    static_assert(Pt != PAWN, "pawn attacks need color");
    if constexpr (Pt == BISHOP)
        return BishopMagics[s].attacks[BishopMagics[s].index(occupied)];
    else if constexpr (Pt == ROOK)
        return RookMagics[s].attacks[RookMagics[s].index(occupied)];
    else if constexpr (Pt == QUEEN)
        return attacks_bb<BISHOP>(s, occupied) | attacks_bb<ROOK>(s, occupied);
    else
        return PseudoAttacks[Pt][s];
}

inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occupied) {
    switch (pt) {
    case BISHOP: return attacks_bb<BISHOP>(s, occupied);
    case ROOK: return attacks_bb<ROOK>(s, occupied);
    case QUEEN: return attacks_bb<QUEEN>(s, occupied);
    default: return PseudoAttacks[pt][s];
    }
}

// ---------------------------------------------------------------- 초기화
namespace detail {

// s에서 step만큼 이동한 칸이 보드 안이고 (래핑 없이) 인접하면 그 칸, 아니면 SQ_NONE
inline Square safe_step(Square s, int step) {
    const int to = int(s) + step;
    if (to < 0 || to > 63)
        return SQ_NONE;
    const Square t = Square(to);
    return SquareDistance[s][t] <= 2 ? t : SQ_NONE;
}

inline Bitboard sliding_attack(PieceType pt, Square sq, Bitboard occupied) {
    static const int rookDirs[4] = {NORTH, SOUTH, EAST, WEST};
    static const int bishopDirs[4] = {NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST};
    Bitboard attacks = 0;
    for (int d : (pt == ROOK ? rookDirs : bishopDirs)) {
        Square s = sq;
        while (true) {
            const Square t = safe_step(s, d);
            if (t == SQ_NONE)
                break;
            attacks |= square_bb(t);
            if (occupied & square_bb(t))
                break;
            s = t;
        }
    }
    return attacks;
}

// 표준 "fancy magic" 탐색. 시드는 고정이므로 실행마다 같은 매직을 얻는다.
inline void init_magics(PieceType pt, Bitboard table[], Magic magics[]) {
    static Bitboard occupancy[4096], reference[4096];
    static int epoch[4096];
    for (int& e : epoch) e = 0;
    int cnt = 0, size = 0;
    util::Rng rng(pt == ROOK ? 0xD0105ULL : 0xB15409ULL);

    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        const Bitboard edges = ((Rank1BB | Rank8BB) & ~rank_bb(rank_of(s)))
                             | ((FileABB | FileHBB) & ~file_bb(file_of(s)));
        Magic& m = magics[s];
        m.mask = sliding_attack(pt, s, 0) & ~edges;
        m.shift = 64 - popcount(m.mask);
        m.attacks = (s == SQ_A1) ? table : magics[s - 1].attacks + size;

        Bitboard b = 0;
        size = 0;
        do {
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, s, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);

        for (int i = 0; i < size;) {
            for (m.magic = 0; popcount((m.magic * m.mask) >> 56) < 6;)
                m.magic = rng.sparse();
            for (++cnt, i = 0; i < size; ++i) {
                const unsigned idx = m.index(occupancy[i]);
                if (epoch[idx] < cnt) {
                    epoch[idx] = cnt;
                    m.attacks[idx] = reference[i];
                } else if (m.attacks[idx] != reference[i])
                    break;
            }
        }
    }
}

}  // namespace detail

inline void init_bitboards() {
    for (Square a = SQ_A1; a <= SQ_H8; ++a)
        for (Square b = SQ_A1; b <= SQ_H8; ++b) {
            const int df = std::abs(file_of(a) - file_of(b));
            const int dr = std::abs(rank_of(a) - rank_of(b));
            SquareDistance[a][b] = uint8_t(df > dr ? df : dr);
        }

    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        PawnAttacks[WHITE][s] = pawn_attacks_bb<WHITE>(square_bb(s));
        PawnAttacks[BLACK][s] = pawn_attacks_bb<BLACK>(square_bb(s));

        PseudoAttacks[KNIGHT][s] = PseudoAttacks[KING][s] = 0;
        for (int step : {-17, -15, -10, -6, 6, 10, 15, 17}) {
            const Square t = detail::safe_step(s, step);
            if (t != SQ_NONE)
                PseudoAttacks[KNIGHT][s] |= square_bb(t);
        }
        for (int step : {-9, -8, -7, -1, 1, 7, 8, 9}) {
            const Square t = detail::safe_step(s, step);
            if (t != SQ_NONE)
                PseudoAttacks[KING][s] |= square_bb(t);
        }
    }

    detail::init_magics(ROOK, RookTable, RookMagics);
    detail::init_magics(BISHOP, BishopTable, BishopMagics);

    for (Square s1 = SQ_A1; s1 <= SQ_H8; ++s1) {
        PseudoAttacks[BISHOP][s1] = attacks_bb<BISHOP>(s1, 0);
        PseudoAttacks[ROOK][s1] = attacks_bb<ROOK>(s1, 0);
        PseudoAttacks[QUEEN][s1] = PseudoAttacks[BISHOP][s1] | PseudoAttacks[ROOK][s1];

        for (Square s2 = SQ_A1; s2 <= SQ_H8; ++s2) {
            BetweenBB[s1][s2] = LineBB[s1][s2] = 0;
            for (PieceType pt : {BISHOP, ROOK}) {
                if (PseudoAttacks[pt][s1] & square_bb(s2)) {
                    LineBB[s1][s2] = (attacks_bb(pt, s1, 0) & attacks_bb(pt, s2, 0))
                                   | square_bb(s1) | square_bb(s2);
                    BetweenBB[s1][s2] = attacks_bb(pt, s1, square_bb(s2))
                                      & attacks_bb(pt, s2, square_bb(s1));
                }
            }
        }
    }
}

}  // namespace dolus::core
