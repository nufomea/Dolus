// ======================================================================
// Dolus 3.0 — src/core/movegen.h
// ======================================================================
// 책임: 특수 상황별 템플릿 수 생성기 (DESIGN §3.4).
//
// 포함할 내용:
//   - enum GenType { CAPTURES, QUIETS, QUIET_CHECKS, EVASIONS, NON_EVASIONS, LEGAL }
//   - template<GenType T> ExtMove* generate(const Position&, ExtMove* list)
//   - struct MoveList<T> { ExtMove moves[256]; size(), begin(), end(), contains(m) }
//   - bool has_legal_move(const Position&) (첫 합법수에서 즉시 종료)
//   - int count_legal(const Position&)
//   - void init() → core 초기화 묶음 (init_bitboards, init_zobrist) 호출 진입점은 core::init()
//
// 사용처: search/movepick.h, game/*, test/perft.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::core, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include "position.h"

namespace dolus::core {

// DESIGN §3.4 특수 상황별 생성기
//   CAPTURES     : 캡처 + 퀸 프로모션(캡처 포함)            — QS, 주탐색 캡처 단계
//   QUIETS       : 조용한 수 + 언더프로모션(캡처 포함) + 캐슬 — 주탐색 후반 단계
//   QUIET_CHECKS : 체크를 주는 조용한 수(프로모션 제외)       — QS 첫 깊이
//   EVASIONS     : 체크 회피 수 (체크 중에만 호출)
//   NON_EVASIONS : CAPTURES ∪ QUIETS (체크가 아닐 때만 호출)
//   LEGAL        : 합법수 전체
enum GenType { CAPTURES, QUIETS, QUIET_CHECKS, EVASIONS, NON_EVASIONS, LEGAL };

namespace detail {

template <GenType T>
inline ExtMove* make_promotions(ExtMove* list, Square from, Square to, bool capture) {
    const int base = capture ? FLAG_PROMO_CAPTURE : FLAG_PROMO;
    if constexpr (T == CAPTURES || T == EVASIONS)
        *list++ = {make_move(from, to, base + (QUEEN - KNIGHT)), 0};
    if constexpr (T == QUIETS || T == EVASIONS) {
        *list++ = {make_move(from, to, base + (KNIGHT - KNIGHT)), 0};
        *list++ = {make_move(from, to, base + (BISHOP - KNIGHT)), 0};
        *list++ = {make_move(from, to, base + (ROOK - KNIGHT)), 0};
    }
    return list;
}

// target: EVASIONS 에서는 between(king, checker) | checker, 그 외에는 사용하지 않음
template <GenType T, Color Us>
inline ExtMove* generate_pawn_moves(const Position& pos, ExtMove* list, Bitboard target) {
    constexpr Color Them = ~Us;
    constexpr Bitboard TRank7BB = Us == WHITE ? Rank7BB : Rank2BB;
    constexpr Bitboard TRank3BB = Us == WHITE ? Rank3BB : Rank6BB;
    constexpr int Up = Us == WHITE ? NORTH : SOUTH;
    constexpr int UpRight = Us == WHITE ? NORTH_EAST : SOUTH_WEST;
    constexpr int UpLeft = Us == WHITE ? NORTH_WEST : SOUTH_EAST;

    const Bitboard emptySquares = ~pos.pieces();
    const Bitboard enemies = T == EVASIONS ? pos.checkers() : pos.pieces(Them);
    const Bitboard pawnsOn7 = pos.pieces(Us, PAWN) & TRank7BB;
    const Bitboard pawnsNotOn7 = pos.pieces(Us, PAWN) & ~TRank7BB;

    // 전진 (프로모션 제외)
    if constexpr (T == QUIETS || T == EVASIONS) {
        Bitboard b1 = shift<Up>(pawnsNotOn7) & emptySquares;
        Bitboard b2 = shift<Up>(b1 & TRank3BB) & emptySquares;
        if constexpr (T == EVASIONS) {
            b1 &= target;
            b2 &= target;
        }
        while (b1) {
            const Square to = pop_lsb(b1);
            *list++ = {make_move(to - Up, to, FLAG_QUIET), 0};
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *list++ = {make_move(to - Up - Up, to, FLAG_DOUBLE_PUSH), 0};
        }
    }

    // 프로모션
    if (pawnsOn7) {
        Bitboard b1 = shift<UpRight>(pawnsOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsOn7) & enemies;
        Bitboard b3 = shift<Up>(pawnsOn7) & emptySquares;
        if constexpr (T == EVASIONS)
            b3 &= target;
        while (b1) {
            const Square to = pop_lsb(b1);
            list = make_promotions<T>(list, to - UpRight, to, true);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            list = make_promotions<T>(list, to - UpLeft, to, true);
        }
        while (b3) {
            const Square to = pop_lsb(b3);
            list = make_promotions<T>(list, to - Up, to, false);
        }
    }

    // 일반 캡처와 앙파상
    if constexpr (T == CAPTURES || T == EVASIONS) {
        Bitboard b1 = shift<UpRight>(pawnsNotOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsNotOn7) & enemies;
        while (b1) {
            const Square to = pop_lsb(b1);
            *list++ = {make_move(to - UpRight, to, FLAG_CAPTURE), 0};
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *list++ = {make_move(to - UpLeft, to, FLAG_CAPTURE), 0};
        }
        const Square ep = pos.ep_square();
        if (ep != SQ_NONE) {
            bool ok = true;
            if constexpr (T == EVASIONS)  // 체크를 준 폰을 잡거나 체크 선을 막는 경우만
                ok = target & (square_bb(ep - Up) | square_bb(ep));
            if (ok) {
                Bitboard b = pawnsNotOn7 & PawnAttacks[Them][ep];
                while (b)
                    *list++ = {make_move(pop_lsb(b), ep, FLAG_EP), 0};
            }
        }
    }
    return list;
}

template <Color Us, PieceType Pt>
inline ExtMove* generate_piece_moves(const Position& pos, ExtMove* list, Bitboard target) {
    Bitboard bb = pos.pieces(Us, Pt);
    while (bb) {
        const Square from = pop_lsb(bb);
        Bitboard b = attacks_bb<Pt>(from, pos.pieces()) & target;
        while (b) {
            const Square to = pop_lsb(b);
            *list++ = {make_move(from, to, pos.empty(to) ? FLAG_QUIET : FLAG_CAPTURE), 0};
        }
    }
    return list;
}

template <Color Us>
inline ExtMove* generate_castling(const Position& pos, ExtMove* list) {
    constexpr Color Them = ~Us;
    const Square kfrom = relative_square(Us, SQ_E1);
    for (bool kingSide : {true, false}) {
        const int cr = Us == WHITE ? (kingSide ? WHITE_OO : WHITE_OOO) : (kingSide ? BLACK_OO : BLACK_OOO);
        if (!pos.can_castle(cr))
            continue;
        const Bitboard path = kingSide ? (square_bb(SQ_F1) | square_bb(SQ_G1))
                                       : (square_bb(SQ_B1) | square_bb(SQ_C1) | square_bb(SQ_D1));
        if (pos.pieces() & (Us == WHITE ? path : path << 56))
            continue;
        const Square kto = relative_square(Us, kingSide ? SQ_G1 : SQ_C1);
        const int step = kingSide ? EAST : WEST;
        bool attacked = false;
        for (Square s = kfrom;; s = s + step) {
            if (pos.attackers_to(s) & pos.pieces(Them)) {
                attacked = true;
                break;
            }
            if (s == kto)
                break;
        }
        if (!attacked)
            *list++ = {make_move(kfrom, kto, kingSide ? FLAG_KING_CASTLE : FLAG_QUEEN_CASTLE), 0};
    }
    return list;
}

// T ∈ {CAPTURES, QUIETS, EVASIONS}
template <GenType T, Color Us>
inline ExtMove* generate_all(const Position& pos, ExtMove* list) {
    const Square ksq = pos.king_square(Us);
    Bitboard target;

    if constexpr (T == EVASIONS) {
        Bitboard b = PseudoAttacks[KING][ksq] & ~pos.pieces(Us);
        while (b) {
            const Square to = pop_lsb(b);
            *list++ = {make_move(ksq, to, pos.empty(to) ? FLAG_QUIET : FLAG_CAPTURE), 0};
        }
        if (more_than_one(pos.checkers()))
            return list;  // 더블 체크: 킹 수만
        const Square checksq = lsb(pos.checkers());
        target = between_bb(ksq, checksq) | square_bb(checksq);
    } else {
        target = T == CAPTURES ? pos.pieces(~Us) : ~pos.pieces();
    }

    list = generate_pawn_moves<T, Us>(pos, list, target);
    list = generate_piece_moves<Us, KNIGHT>(pos, list, target);
    list = generate_piece_moves<Us, BISHOP>(pos, list, target);
    list = generate_piece_moves<Us, ROOK>(pos, list, target);
    list = generate_piece_moves<Us, QUEEN>(pos, list, target);

    if constexpr (T != EVASIONS) {
        Bitboard b = PseudoAttacks[KING][ksq] & target;
        while (b) {
            const Square to = pop_lsb(b);
            *list++ = {make_move(ksq, to, pos.empty(to) ? FLAG_QUIET : FLAG_CAPTURE), 0};
        }
        if constexpr (T == QUIETS)
            if (pos.castling_rights() & (Us == WHITE ? WHITE_CASTLING : BLACK_CASTLING))
                list = generate_castling<Us>(pos, list);
    }
    return list;
}

}  // namespace detail

template <GenType T>
inline ExtMove* generate(const Position& pos, ExtMove* list) {
    const Color us = pos.side_to_move();
    if constexpr (T == CAPTURES || T == QUIETS || T == EVASIONS) {
        return us == WHITE ? detail::generate_all<T, WHITE>(pos, list)
                           : detail::generate_all<T, BLACK>(pos, list);
    } else if constexpr (T == NON_EVASIONS) {
        list = generate<CAPTURES>(pos, list);
        return generate<QUIETS>(pos, list);
    } else if constexpr (T == QUIET_CHECKS) {
        ExtMove* cur = list;
        ExtMove* end = generate<QUIETS>(pos, list);
        while (cur != end) {
            if (!is_promotion(cur->move) && pos.gives_check(cur->move))
                ++cur;
            else
                *cur = *(--end);
        }
        return end;
    } else {  // LEGAL
        const Bitboard pinned = pos.blockers_for_king(us) & pos.pieces(us);
        const Square ksq = pos.king_square(us);
        ExtMove* cur = list;
        ExtMove* end = pos.checkers() ? generate<EVASIONS>(pos, list) : generate<NON_EVASIONS>(pos, list);
        while (cur != end) {
            const Move m = cur->move;
            if (((pinned & square_bb(from_sq(m))) || from_sq(m) == ksq || is_ep(m)) && !pos.is_legal(m))
                *cur = *(--end);
            else
                ++cur;
        }
        return end;
    }
}

template <GenType T>
struct MoveList {
    explicit MoveList(const Position& pos) : last_(generate<T>(pos, moves_)) {}
    const ExtMove* begin() const { return moves_; }
    const ExtMove* end() const { return last_; }
    size_t size() const { return size_t(last_ - moves_); }
    bool contains(Move m) const {
        for (const ExtMove* it = moves_; it != last_; ++it)
            if (it->move == m) return true;
        return false;
    }

private:
    ExtMove moves_[MAX_MOVES];
    ExtMove* last_;
};

// 첫 합법수를 찾으면 즉시 종료 (게임 종료 판정, 무작위 포지션 검증)
inline bool has_legal_move(const Position& pos) {
    ExtMove moves[MAX_MOVES];
    const Square ksq = pos.king_square(pos.side_to_move());
    const Bitboard pinned = pos.blockers_for_king(pos.side_to_move()) & pos.pieces(pos.side_to_move());
    ExtMove* end = pos.checkers() ? generate<EVASIONS>(pos, moves) : generate<NON_EVASIONS>(pos, moves);
    for (ExtMove* it = moves; it != end; ++it) {
        const Move m = it->move;
        if (!((pinned & square_bb(from_sq(m))) || from_sq(m) == ksq || is_ep(m)) || pos.is_legal(m))
            return true;
    }
    return false;
}

inline int count_legal(const Position& pos) { return int(MoveList<LEGAL>(pos).size()); }

// 엔진 전역 초기화 (main 에서 한 번 호출)
inline void init() {
    static bool done = false;
    if (done) return;
    init_bitboards();
    init_zobrist();
    done = true;
}

}  // namespace dolus::core
