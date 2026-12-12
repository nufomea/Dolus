// ======================================================================
// Dolus 3.0 — src/game/notation.h
// ======================================================================
// 책임: 수 표기 변환과 PGN.
//
// 포함할 내용:
//   - std::string to_uci(Move) / Move from_uci(const Position&, str)
//   - std::string to_san(const Position&, Move) / Move from_san(const Position&, str) (모호성, 체크/메이트 기호)
//   - Move parse_move(const Position&, str) (UCI·SAN 자동 판별)
//   - std::string pv_to_san(Position, pv)
//
// 사용처: game/game.h, cli/uci.h, cli/play_session.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cctype>
#include <string>
#include <vector>

#include "../core/movegen.h"

namespace dolus::game {

using namespace core;

inline std::string square_name(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

inline std::string to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    if (m == MOVE_NULL) return "null";
    std::string s = square_name(from_sq(m)) + square_name(to_sq(m));
    if (is_promotion(m)) s += "nbrq"[promotion_type(m) - KNIGHT];
    return s;
}

// 합법수 중 UCI 문자열이 일치하는 수 (없으면 MOVE_NONE)
inline Move from_uci(const Position& pos, std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    for (const ExtMove& em : MoveList<LEGAL>(pos))
        if (to_uci(em.move) == s) return em.move;
    // Chess960(UCI_Chess960) 표기: 캐슬은 "킹 → 자기 룩 칸" (예: b1a1). 표준 표기(킹 → g/c 파일)도 위에서 받는다
    for (const ExtMove& em : MoveList<LEGAL>(pos))
        if (is_castle(em.move)) {
            const int cr = Position::castling_right(pos.side_to_move(), move_flags(em.move) == FLAG_KING_CASTLE);
            if (square_name(from_sq(em.move)) + square_name(pos.castling_rook_square(cr)) == s) return em.move;
        }
    return MOVE_NONE;
}

// 체크 기호(+, #) 없는 SAN
inline std::string to_san_base(const Position& pos, Move m) {
    if (is_castle(m)) return move_flags(m) == FLAG_KING_CASTLE ? "O-O" : "O-O-O";
    const Square from = from_sq(m), to = to_sq(m);
    const PieceType pt = type_of(pos.piece_on(from));
    std::string san;
    if (pt == PAWN) {
        if (is_capture(m)) san += char('a' + file_of(from)), san += 'x';
        san += square_name(to);
        if (is_promotion(m)) san += '=', san += "NBRQ"[promotion_type(m) - KNIGHT];
        return san;
    }
    san += "NBRQK"[pt - KNIGHT];
    // 모호성 해소: 같은 종류 기물이 같은 칸으로 갈 수 있는 경우
    Bitboard others = 0;
    for (const ExtMove& em : MoveList<LEGAL>(pos)) {
        const Move m2 = em.move;
        if (m2 != m && to_sq(m2) == to && from_sq(m2) != from && type_of(pos.piece_on(from_sq(m2))) == pt)
            others |= square_bb(from_sq(m2));
    }
    if (others) {
        if (!(others & file_bb(file_of(from))))
            san += char('a' + file_of(from));
        else if (!(others & rank_bb(rank_of(from))))
            san += char('1' + rank_of(from));
        else
            san += square_name(from);
    }
    if (is_capture(m)) san += 'x';
    san += square_name(to);
    return san;
}

inline std::string to_san(Position& pos, Move m) {
    std::string san = to_san_base(pos, m);
    StateInfo st;
    pos.do_move(m, st);
    if (pos.checkers()) san += has_legal_move(pos) ? '+' : '#';
    pos.undo_move(m);
    return san;
}

// SAN 해석. 허용: 체크/주석 기호(+#!?), "e.p.", 0-0, '=' 없는 프로모션(e8Q), 소문자 프로모션(e8=q)
inline Move from_san(const Position& pos, const std::string& input) {
    std::string s;
    for (char c : input)
        if (c != '+' && c != '#' && c != '!' && c != '?') s += c;
    const size_t ep = s.find("e.p.");
    if (ep != std::string::npos) s.erase(ep);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    for (char& c : s)
        if (c == '0') c = 'O';
    if (s.empty()) return MOVE_NONE;
    // 프로모션 정규화
    const char last = s.back();
    if (s.size() >= 3 && std::string("nbrqNBRQ").find(last) != std::string::npos
        && (s[s.size() - 2] == '8' || s[s.size() - 2] == '1' || s[s.size() - 2] == '=')) {
        const char up = char(std::toupper(static_cast<unsigned char>(last)));
        if (s[s.size() - 2] == '=')
            s.back() = up;
        else
            s = s.substr(0, s.size() - 1) + "=" + up;
    }
    for (const ExtMove& em : MoveList<LEGAL>(pos))
        if (to_san_base(pos, em.move) == s) return em.move;
    return MOVE_NONE;
}

// UCI 좌표 또는 SAN 자동 판별
inline Move parse_move(const Position& pos, const std::string& s) {
    const Move m = from_uci(pos, s);
    return m != MOVE_NONE ? m : from_san(pos, s);
}

// 수순을 SAN 으로 (포지션은 원래대로 돌려놓는다). 불법 수를 만나면 거기서 멈춘다.
inline std::string pv_to_san(Position& pos, const std::vector<Move>& pv, bool numbered = true) {
    std::vector<StateInfo> st(pv.size());
    std::string out;
    size_t done = 0;
    for (size_t i = 0; i < pv.size(); ++i) {
        const Move m = pv[i];
        if (!pos.is_pseudo_legal(m) || !pos.is_legal(m)) break;
        if (numbered && (pos.side_to_move() == WHITE || i == 0)) {
            const int moveNo = 1 + pos.game_ply() / 2;
            out += std::to_string(moveNo) + (pos.side_to_move() == WHITE ? ". " : "... ");
        }
        out += to_san(pos, m) + " ";
        pos.do_move(m, st[i]);
        ++done;
    }
    for (size_t i = done; i-- > 0;) pos.undo_move(pv[i]);
    if (!out.empty()) out.pop_back();
    return out;
}

}  // namespace dolus::game
