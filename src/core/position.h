// ======================================================================
// Dolus 3.0 — src/core/position.h
// ======================================================================
// 책임: 보드 상태와 수 실행/복원, 규칙 판정. 엔진 탐색 순서에 최적화된 보드.
//
// 포함할 내용:
//   - struct DirtyPieces { int n; Piece pc[3]; Square from[3], to[3]; } (NNUE 증분용)
//   - struct StateInfo { castling, epSquare, rule50, pliesFromNull, key, pawnKey, materialKey, captured, checkers, blockersForKing[2], pinners[2], checkSquares[6], DirtyPieces dirty, StateInfo* prev }
//   - class Position: byType[6], byColor[2], board[64], nonPawnMaterial[2], sideToMove, gamePly
//   -  set_fen / fen, do_move(m, StateInfo&), undo_move(m), do_null_move / undo_null_move
//   -  gives_check(m) (checkSquares 기반), is_legal(m), is_pseudo_legal(m) (TT/킬러 검증)
//   -  see_ge(m, threshold)
//   -  is_draw(ply) : 50수, 기물 불충분, 반복(탐색 내 2회)
//   -  is_repetition_count(n) (대국용 3회 동형), has_insufficient_material()
//   -  flip() (색 반전 포지션: 테스트·증강용)
//   -  key(), pawn_key(), checkers(), attackers_to(sq, occ), pinned(c)
//
// 사용처: core/movegen.h, eval/*, search/*, game/*, train/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::core, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cassert>
#include <cctype>
#include <cstring>
#include <sstream>
#include <string>

#include "types.h"
#include "bitboard.h"
#include "zobrist.h"

namespace dolus::core {

class Position;
// movegen.h 에서 정의 (50수 규칙과 체크메이트 우선 판정에 사용). 단일 TU 빌드이므로 항상 함께 포함된다.
inline bool has_legal_move(const Position& pos);

inline const char* const StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// NNUE 증분 갱신용 변경 기물 목록. from == SQ_NONE 이면 추가, to == SQ_NONE 이면 제거.
struct DirtyPieces {
    int n = 0;
    Piece pc[3];
    Square from[3];
    Square to[3];
    void add(Piece p, Square f, Square t) {
        pc[n] = p;
        from[n] = f;
        to[n] = t;
        ++n;
    }
};

struct StateInfo {
    // ---- do_move 에서 이전 상태로부터 복사 후 갱신
    Key pawnKey = 0;
    Key materialKey = 0;
    Value nonPawnMaterial[COLOR_NB] = {0, 0};
    int castling = 0;
    int rule50 = 0;
    int pliesFromNull = 0;
    Square epSquare = SQ_NONE;  // 실제로 합법적인 앙파상 캡처가 있을 때만 설정

    // ---- do_move 에서 새로 계산
    Key key = 0;
    Bitboard checkers = 0;
    Bitboard blockersForKing[COLOR_NB] = {0, 0};
    Bitboard pinners[COLOR_NB] = {0, 0};  // pinners[c]: c 쪽 기물 중 상대 킹에 핀을 거는 슬라이더
    Bitboard checkSquares[PIECE_TYPE_NB] = {};  // 차례인 쪽이 해당 기물로 체크를 줄 수 있는 칸
    Piece captured = NO_PIECE;
    int repetition = 0;  // 0: 반복 아님, +n: n수 전에 처음 반복, -n: 3회째 이상
    DirtyPieces dirty;
    StateInfo* previous = nullptr;
};

class Position {
public:
    Position() = default;
    Position(const Position&) = delete;
    Position& operator=(const Position&) = delete;

    // ---------------------------------------------------- FEN
    bool set(const std::string& fen, StateInfo& si, std::string* error = nullptr);
    std::string fen() const;
    static std::string flip_fen(const std::string& fen);  // 색 반전 FEN (테스트·증강용)

    // ---------------------------------------------------- 조회
    Bitboard pieces() const { return byType_[ALL_PIECES]; }
    Bitboard pieces(PieceType pt) const { return byType_[pt]; }
    Bitboard pieces(PieceType a, PieceType b) const { return byType_[a] | byType_[b]; }
    Bitboard pieces(Color c) const { return byColor_[c]; }
    Bitboard pieces(Color c, PieceType pt) const { return byColor_[c] & byType_[pt]; }
    Bitboard pieces(Color c, PieceType a, PieceType b) const { return byColor_[c] & (byType_[a] | byType_[b]); }
    Piece piece_on(Square s) const { return board_[s]; }
    bool empty(Square s) const { return board_[s] == NO_PIECE; }
    int count(Color c, PieceType pt) const { return pieceCount_[make_piece(c, pt)]; }
    Square king_square(Color c) const { return lsb(pieces(c, KING)); }

    Color side_to_move() const { return sideToMove_; }
    int game_ply() const { return gamePly_; }
    Square ep_square() const { return st_->epSquare; }
    int castling_rights() const { return st_->castling; }
    bool can_castle(int cr) const { return st_->castling & cr; }
    // 캐슬링 (표준 + Chess960). cr 은 WHITE_OO 등 단일 권리 비트
    bool is_chess960() const { return chess960_; }
    Square castling_rook_square(int cr) const { return castlingRookSquare_[cr]; }
    Bitboard castling_path(int cr) const { return castlingPath_[cr]; }  // 비어 있어야 하는 칸 (킹·룩 원위치 제외)
    void castle_squares(Color us, bool kingSide, Square& kfrom, Square& kto, Square& rfrom, Square& rto) const;
    static int castling_right(Color c, bool kingSide) {
        return c == WHITE ? (kingSide ? WHITE_OO : WHITE_OOO) : (kingSide ? BLACK_OO : BLACK_OOO);
    }
    int rule50_count() const { return st_->rule50; }
    Key key() const { return st_->key; }
    Key pawn_key() const { return st_->pawnKey; }
    Key material_key() const { return st_->materialKey; }
    Value non_pawn_material(Color c) const { return st_->nonPawnMaterial[c]; }
    Bitboard checkers() const { return st_->checkers; }
    Bitboard blockers_for_king(Color c) const { return st_->blockersForKing[c]; }
    Bitboard pinners(Color c) const { return st_->pinners[c]; }
    Bitboard check_squares(PieceType pt) const { return st_->checkSquares[pt]; }
    Piece captured_piece() const { return st_->captured; }
    const StateInfo* state() const { return st_; }

    Bitboard attackers_to(Square s) const { return attackers_to(s, pieces()); }
    Bitboard attackers_to(Square s, Bitboard occupied) const;

    // ---------------------------------------------------- 수 관련
    bool is_pseudo_legal(Move m) const;  // TT 수·킬러 검증 (생성 없이)
    bool is_legal(Move m) const;         // pseudo-legal 수에 대해서만 호출
    bool gives_check(Move m) const;      // checkSquares 기반
    bool see_ge(Move m, Value threshold = 0) const;

    void do_move(Move m, StateInfo& newSt);
    void undo_move(Move m);
    void do_null_move(StateInfo& newSt);
    void undo_null_move();

    // ---------------------------------------------------- 규칙
    bool is_draw(int ply) const;           // 탐색용: 50수, 기물 불충분, 반복(트리 안 2회)
    bool is_threefold() const { return st_->repetition < 0; }  // 대국용 3회 동형
    bool has_insufficient_material() const;
    bool rule50_reached() const { return st_->rule50 >= 100; }

    // ---------------------------------------------------- 검증·디버그
    Key compute_key() const;
    Key compute_pawn_key() const;
    Key compute_material_key() const;
    bool pos_is_ok(std::string* why = nullptr) const;
    std::string to_string() const;  // 디버그용 간단 출력 (CLI 보드는 cli/board_view.h)

private:
    void clear();
    void put_piece(Piece pc, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    void set_state();
    void set_check_info();
    bool ep_capture_possible() const;  // 차례인 쪽이 st_->epSquare 로 합법 캡처 가능한가
    Bitboard slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const;
    void add_castling_right(Color c, Square rfrom);

    Piece board_[SQUARE_NB] = {};
    Bitboard byType_[PIECE_TYPE_NB] = {};
    Bitboard byColor_[COLOR_NB] = {};
    int pieceCount_[PIECE_NB] = {};
    int castlingRightsMask_[SQUARE_NB] = {};
    Square castlingRookSquare_[16] = {};
    Bitboard castlingPath_[16] = {};
    Square castlingKingSquare_[COLOR_NB] = {SQ_E1, SQ_E8};
    bool chess960_ = false;
    Color sideToMove_ = WHITE;
    int gamePly_ = 0;
    StateInfo* st_ = nullptr;
};

// ======================================================================
// 구현
// ======================================================================

inline void Position::clear() {
    std::memset(board_, 0, sizeof(board_));
    std::memset(byType_, 0, sizeof(byType_));
    std::memset(byColor_, 0, sizeof(byColor_));
    std::memset(pieceCount_, 0, sizeof(pieceCount_));
    std::memset(castlingRightsMask_, 0, sizeof(castlingRightsMask_));
    for (auto& r : castlingRookSquare_) r = SQ_NONE;
    for (auto& b : castlingPath_) b = 0;
    castlingKingSquare_[WHITE] = SQ_E1;
    castlingKingSquare_[BLACK] = SQ_E8;
    chess960_ = false;
    sideToMove_ = WHITE;
    gamePly_ = 0;
}

inline void Position::put_piece(Piece pc, Square s) {
    board_[s] = pc;
    byType_[ALL_PIECES] |= square_bb(s);
    byType_[type_of(pc)] |= square_bb(s);
    byColor_[color_of(pc)] |= square_bb(s);
    ++pieceCount_[pc];
}

inline void Position::remove_piece(Square s) {
    const Piece pc = board_[s];
    byType_[ALL_PIECES] ^= square_bb(s);
    byType_[type_of(pc)] ^= square_bb(s);
    byColor_[color_of(pc)] ^= square_bb(s);
    board_[s] = NO_PIECE;
    --pieceCount_[pc];
}

inline void Position::move_piece(Square from, Square to) {
    const Piece pc = board_[from];
    const Bitboard fromTo = square_bb(from) | square_bb(to);
    byType_[ALL_PIECES] ^= fromTo;
    byType_[type_of(pc)] ^= fromTo;
    byColor_[color_of(pc)] ^= fromTo;
    board_[from] = NO_PIECE;
    board_[to] = pc;
}

// 캐슬링 칸: 킹은 원위치 → g/c 파일, 룩은 원위치 → f/d 파일 (표준·Chess960 공통 규칙)
inline void Position::castle_squares(Color us, bool kingSide, Square& kfrom, Square& kto,
                                     Square& rfrom, Square& rto) const {
    kfrom = castlingKingSquare_[us];
    kto = relative_square(us, kingSide ? SQ_G1 : SQ_C1);
    rfrom = castlingRookSquare_[castling_right(us, kingSide)];
    rto = relative_square(us, kingSide ? SQ_F1 : SQ_D1);
}

// 캐슬링 권리 하나 추가 (rfrom 의 룩, 킹은 현재 위치). 킹 기준 오른쪽이면 킹사이드
inline void Position::add_castling_right(Color c, Square rfrom) {
    const Square kfrom = king_square(c);
    const bool kingSide = file_of(rfrom) > file_of(kfrom);
    const int cr = castling_right(c, kingSide);
    if (st_->castling & cr) return;
    st_->castling |= cr;
    castlingRightsMask_[kfrom] |= cr;
    castlingRightsMask_[rfrom] |= cr;
    castlingRookSquare_[cr] = rfrom;
    castlingKingSquare_[c] = kfrom;
    const Square kto = relative_square(c, kingSide ? SQ_G1 : SQ_C1);
    const Square rto = relative_square(c, kingSide ? SQ_F1 : SQ_D1);
    castlingPath_[cr] = (between_bb(kfrom, kto) | square_bb(kto) | between_bb(rfrom, rto) | square_bb(rto))
                      & ~(square_bb(kfrom) | square_bb(rfrom));
    if (file_of(kfrom) != 4 || (file_of(rfrom) != 0 && file_of(rfrom) != 7)) chess960_ = true;
}

inline Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (PawnAttacks[BLACK][s] & pieces(WHITE, PAWN))
         | (PawnAttacks[WHITE][s] & pieces(BLACK, PAWN))
         | (PseudoAttacks[KNIGHT][s] & pieces(KNIGHT))
         | (attacks_bb<ROOK>(s, occupied) & pieces(ROOK, QUEEN))
         | (attacks_bb<BISHOP>(s, occupied) & pieces(BISHOP, QUEEN))
         | (PseudoAttacks[KING][s] & pieces(KING));
}

// s를 향하는 sliders 중 사이에 기물 1개만 있는 경우 그 기물(blocker)을 반환
inline Bitboard Position::slider_blockers(Bitboard sliders, Square s, Bitboard& pinnersOut) const {
    Bitboard blockers = 0;
    pinnersOut = 0;
    Bitboard snipers = ((PseudoAttacks[ROOK][s] & pieces(QUEEN, ROOK))
                      | (PseudoAttacks[BISHOP][s] & pieces(QUEEN, BISHOP))) & sliders;
    const Bitboard occupancy = pieces() ^ snipers;
    while (snipers) {
        const Square sniperSq = pop_lsb(snipers);
        const Bitboard b = between_bb(s, sniperSq) & occupancy;
        if (b && !more_than_one(b)) {
            blockers |= b;
            if (b & pieces(color_of(piece_on(s))))
                pinnersOut |= square_bb(sniperSq);
        }
    }
    return blockers;
}

inline void Position::set_check_info() {
    st_->blockersForKing[WHITE] = slider_blockers(pieces(BLACK), king_square(WHITE), st_->pinners[BLACK]);
    st_->blockersForKing[BLACK] = slider_blockers(pieces(WHITE), king_square(BLACK), st_->pinners[WHITE]);

    const Square ksq = king_square(~sideToMove_);
    st_->checkSquares[PAWN] = PawnAttacks[~sideToMove_][ksq];
    st_->checkSquares[KNIGHT] = PseudoAttacks[KNIGHT][ksq];
    st_->checkSquares[BISHOP] = attacks_bb<BISHOP>(ksq, pieces());
    st_->checkSquares[ROOK] = attacks_bb<ROOK>(ksq, pieces());
    st_->checkSquares[QUEEN] = st_->checkSquares[BISHOP] | st_->checkSquares[ROOK];
    st_->checkSquares[KING] = 0;
}

inline bool Position::ep_capture_possible() const {
    const Color us = sideToMove_;
    const Square ep = st_->epSquare;
    const Square capsq = ep - pawn_push(us);
    const Square ksq = king_square(us);
    Bitboard attackers = PawnAttacks[~us][ep] & pieces(us, PAWN);
    while (attackers) {
        const Square from = pop_lsb(attackers);
        const Bitboard occ = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(ep);
        if (!(attackers_to(ksq, occ) & pieces(~us) & ~square_bb(capsq)))
            return true;
    }
    return false;
}

inline Key Position::compute_key() const {
    Key k = 0;
    for (Bitboard b = pieces(); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist.psq[piece_on(s)][s];
    }
    if (st_->epSquare != SQ_NONE)
        k ^= Zobrist.enpassant[file_of(st_->epSquare)];
    if (sideToMove_ == BLACK)
        k ^= Zobrist.side;
    k ^= Zobrist.castling[st_->castling];
    return k;
}

inline Key Position::compute_pawn_key() const {
    Key k = 0;
    for (Bitboard b = pieces(PAWN); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist.psq[piece_on(s)][s];
    }
    return k;
}

inline Key Position::compute_material_key() const {
    Key k = 0;
    for (Color c : {WHITE, BLACK})
        for (int pt = PAWN; pt <= KING; ++pt) {
            const Piece pc = make_piece(c, PieceType(pt));
            for (int i = 0; i < pieceCount_[pc]; ++i)
                k ^= Zobrist.psq[pc][i];
        }
    return k;
}

inline void Position::set_state() {
    st_->key = compute_key();
    st_->pawnKey = compute_pawn_key();
    st_->materialKey = compute_material_key();
    st_->nonPawnMaterial[WHITE] = st_->nonPawnMaterial[BLACK] = 0;
    for (Bitboard b = pieces() & ~pieces(PAWN, KING); b;) {
        const Square s = pop_lsb(b);
        st_->nonPawnMaterial[color_of(piece_on(s))] += PieceValue[type_of(piece_on(s))];
    }
    st_->checkers = attackers_to(king_square(sideToMove_)) & pieces(~sideToMove_);
    set_check_info();
}

inline bool Position::set(const std::string& fenStr, StateInfo& si, std::string* error) {
    auto fail = [&](const char* msg) {
        if (error) *error = msg;
        return false;
    };
    clear();
    si = StateInfo();
    st_ = &si;

    std::istringstream ss(fenStr);
    std::string board, stm, castle, ep;
    int halfmove = 0, fullmove = 1;
    if (!(ss >> board >> stm))
        return fail("FEN 필드 부족");
    if (!(ss >> castle)) castle = "-";
    if (!(ss >> ep)) ep = "-";
    if (!(ss >> halfmove)) halfmove = 0;
    if (!(ss >> fullmove)) fullmove = 1;

    // 1) 기물 배치
    int file = 0, rank = 7;
    for (char c : board) {
        if (c == '/') {
            if (file != 8) return fail("랭크 길이 오류");
            --rank;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += c - '0';
        } else {
            static const std::string pieceChars = " PNBRQK  pnbrqk";
            const size_t idx = pieceChars.find(c);
            if (idx == std::string::npos || c == ' ') return fail("알 수 없는 기물 문자");
            if (file > 7 || rank < 0) return fail("보드 범위 초과");
            put_piece(Piece(idx), make_square(file, rank));
            ++file;
        }
        if (file > 8) return fail("랭크 길이 오류");
    }
    if (rank != 0 || file != 8) return fail("랭크 수 오류");
    if (pieceCount_[W_KING] != 1 || pieceCount_[B_KING] != 1) return fail("킹은 각 1개여야 함");
    if (pieces(PAWN) & (Rank1BB | Rank8BB)) return fail("1·8랭크에 폰");

    // 2) 차례
    if (stm == "w") sideToMove_ = WHITE;
    else if (stm == "b") sideToMove_ = BLACK;
    else return fail("차례 필드 오류");

    // 3) 캐슬링: KQkq (X-FEN: 해당 쪽 가장 바깥 룩) 또는 Shredder-FEN 파일 문자(A-H/a-h, Chess960).
    //    킹이 1랭크(흑 8랭크)에 있고 해당 룩이 있을 때만 인정
    for (char c : castle) {
        if (c == '-') continue;
        const Color col = std::isupper(static_cast<unsigned char>(c)) ? WHITE : BLACK;
        const char lc = char(std::tolower(static_cast<unsigned char>(c)));
        const Square ksq = king_square(col);
        if (relative_rank(col, ksq) != RANK_1) continue;
        const Piece rook = make_piece(col, ROOK);
        const int r = rank_of(ksq);
        Square rsq = SQ_NONE;
        if (lc == 'k') {
            for (int f = 7; f > file_of(ksq); --f)
                if (piece_on(make_square(f, r)) == rook) { rsq = make_square(f, r); break; }
        } else if (lc == 'q') {
            for (int f = 0; f < file_of(ksq); ++f)
                if (piece_on(make_square(f, r)) == rook) { rsq = make_square(f, r); break; }
        } else if (lc >= 'a' && lc <= 'h') {
            const Square s2 = make_square(lc - 'a', r);
            if (piece_on(s2) == rook && s2 != ksq) rsq = s2;
        } else
            return fail("캐슬링 필드 오류");
        if (rsq != SQ_NONE) add_castling_right(col, rsq);
    }

    st_->rule50 = halfmove < 0 ? 0 : halfmove;
    gamePly_ = (fullmove > 1 ? 2 * (fullmove - 1) : 0) + (sideToMove_ == BLACK);
    st_->pliesFromNull = 0;

    // 비차례 킹이 체크 상태면 불법 포지션
    if (attackers_to(king_square(~sideToMove_)) & pieces(sideToMove_))
        return fail("차례가 아닌 쪽 킹이 체크 상태");

    // 4) 앙파상: 합법적인 캡처가 있을 때만 설정
    st_->epSquare = SQ_NONE;
    if (ep != "-" && ep.size() == 2) {
        const int f = ep[0] - 'a', r = ep[1] - '1';
        if (f >= 0 && f < 8 && r >= 0 && r < 8) {
            const Square eps = make_square(f, r);
            const Square capsq = eps - pawn_push(sideToMove_);
            if (relative_rank(sideToMove_, eps) == RANK_6
                && piece_on(capsq) == make_piece(~sideToMove_, PAWN)
                && empty(eps) && empty(eps + pawn_push(sideToMove_))) {
                st_->epSquare = eps;
                if (!ep_capture_possible())
                    st_->epSquare = SQ_NONE;
            }
        }
    }

    set_state();
    return true;
}

inline std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int emptyCnt = 0;
        for (int f = 0; f < 8; ++f) {
            const Piece pc = piece_on(make_square(f, r));
            if (pc == NO_PIECE) {
                ++emptyCnt;
                continue;
            }
            if (emptyCnt) s += char('0' + emptyCnt);
            emptyCnt = 0;
            s += " PNBRQK  pnbrqk"[pc];
        }
        if (emptyCnt) s += char('0' + emptyCnt);
        if (r) s += '/';
    }
    s += sideToMove_ == WHITE ? " w " : " b ";
    // 캐슬링: 룩이 그쪽 가장 바깥 룩이면 KQkq (표준과 같음), 아니면 Shredder-FEN 파일 문자
    std::string cr;
    for (Color c : {WHITE, BLACK})
        for (bool ks : {true, false}) {
            const int r = castling_right(c, ks);
            if (!can_castle(r)) continue;
            const Square rsq = castlingRookSquare_[r];
            const Bitboard beyond = ks ? ~(square_bb(rsq) - 1) & ~square_bb(rsq) : (square_bb(rsq) - 1);
            const bool outer = !(pieces(c, ROOK) & beyond & rank_bb(rank_of(rsq)));
            char ch = outer ? (ks ? 'k' : 'q') : char('a' + file_of(rsq));
            if (c == WHITE) ch = char(std::toupper(static_cast<unsigned char>(ch)));
            cr += ch;
        }
    s += cr.empty() ? "-" : cr;
    s += ' ';
    if (ep_square() == SQ_NONE)
        s += '-';
    else {
        s += char('a' + file_of(ep_square()));
        s += char('1' + rank_of(ep_square()));
    }
    s += ' ' + std::to_string(st_->rule50) + ' ' + std::to_string(1 + (gamePly_ - (sideToMove_ == BLACK)) / 2);
    return s;
}

inline std::string Position::flip_fen(const std::string& fenStr) {
    std::istringstream ss(fenStr);
    std::string board, stm, castle = "-", ep = "-", half = "0", full = "1";
    ss >> board >> stm >> castle >> ep >> half >> full;

    std::string ranks[8];
    int r = 0;
    for (char c : board) {
        if (c == '/') ++r;
        else if (r < 8) ranks[r] += c;
    }
    std::string out;
    for (int i = 7; i >= 0; --i) {
        for (char c : ranks[i])
            out += std::isalpha(static_cast<unsigned char>(c))
                       ? (std::isupper(static_cast<unsigned char>(c)) ? char(std::tolower(c)) : char(std::toupper(c)))
                       : c;
        if (i) out += '/';
    }
    out += stm == "w" ? " b " : " w ";
    std::string cr;
    for (char c : castle)
        if (c != '-')
            cr += std::isupper(static_cast<unsigned char>(c)) ? char(std::tolower(c)) : char(std::toupper(c));
    // 백(대문자) 먼저, 같은 색 안에서는 원래 순서 유지 (KQkq 표준 순서 · Shredder 파일 문자 모두)
    std::string ordered;
    for (char c : cr)
        if (std::isupper(static_cast<unsigned char>(c))) ordered += c;
    for (char c : cr)
        if (!std::isupper(static_cast<unsigned char>(c))) ordered += c;
    out += ordered.empty() ? "-" : ordered;
    out += ' ';
    if (ep == "-" || ep.size() != 2)
        out += '-';
    else {
        out += ep[0];
        out += char('1' + ('8' - ep[1]));
    }
    out += ' ' + half + ' ' + full;
    return out;
}

inline void Position::do_move(Move m, StateInfo& newSt) {
    // 이전 상태 복사 (복사 대상 필드만)
    newSt.pawnKey = st_->pawnKey;
    newSt.materialKey = st_->materialKey;
    newSt.nonPawnMaterial[WHITE] = st_->nonPawnMaterial[WHITE];
    newSt.nonPawnMaterial[BLACK] = st_->nonPawnMaterial[BLACK];
    newSt.castling = st_->castling;
    newSt.rule50 = st_->rule50 + 1;
    newSt.pliesFromNull = st_->pliesFromNull + 1;
    newSt.epSquare = SQ_NONE;
    newSt.previous = st_;
    newSt.dirty.n = 0;

    Key k = st_->key ^ Zobrist.side;
    if (st_->epSquare != SQ_NONE)
        k ^= Zobrist.enpassant[file_of(st_->epSquare)];
    st_ = &newSt;
    ++gamePly_;

    const Color us = sideToMove_, them = ~us;
    const Square from = from_sq(m), to = to_sq(m);
    const Piece pc = piece_on(from);
    Piece captured = NO_PIECE;

    if (is_castle(m)) {
        Square kfrom, kto, rfrom, rto;
        castle_squares(us, move_flags(m) == FLAG_KING_CASTLE, kfrom, kto, rfrom, rto);
        const Piece rook = make_piece(us, ROOK);
        st_->dirty.add(pc, kfrom, kto);
        st_->dirty.add(rook, rfrom, rto);
        // Chess960 에서는 킹·룩의 출발/도착 칸이 겹칠 수 있으므로 둘 다 들어낸 뒤 놓는다
        remove_piece(kfrom);
        remove_piece(rfrom);
        put_piece(pc, kto);
        put_piece(rook, rto);
        k ^= Zobrist.psq[pc][kfrom] ^ Zobrist.psq[pc][kto] ^ Zobrist.psq[rook][rfrom] ^ Zobrist.psq[rook][rto];
    } else {
        if (is_capture(m)) {
            const Square capsq = is_ep(m) ? to - pawn_push(us) : to;
            captured = piece_on(capsq);
            if (type_of(captured) == PAWN)
                st_->pawnKey ^= Zobrist.psq[captured][capsq];
            else
                st_->nonPawnMaterial[them] -= PieceValue[type_of(captured)];
            st_->dirty.add(captured, capsq, SQ_NONE);
            remove_piece(capsq);
            k ^= Zobrist.psq[captured][capsq];
            st_->materialKey ^= Zobrist.psq[captured][pieceCount_[captured]];
            st_->rule50 = 0;
        }

        if (is_promotion(m)) {
            const Piece promo = make_piece(us, promotion_type(m));
            st_->dirty.add(pc, from, SQ_NONE);
            st_->dirty.add(promo, SQ_NONE, to);
            remove_piece(from);
            put_piece(promo, to);
            k ^= Zobrist.psq[pc][from] ^ Zobrist.psq[promo][to];
            st_->pawnKey ^= Zobrist.psq[pc][from];
            st_->materialKey ^= Zobrist.psq[promo][pieceCount_[promo] - 1] ^ Zobrist.psq[pc][pieceCount_[pc]];
            st_->nonPawnMaterial[us] += PieceValue[promotion_type(m)];
        } else {
            st_->dirty.add(pc, from, to);
            move_piece(from, to);
            k ^= Zobrist.psq[pc][from] ^ Zobrist.psq[pc][to];
            if (type_of(pc) == PAWN)
                st_->pawnKey ^= Zobrist.psq[pc][from] ^ Zobrist.psq[pc][to];
        }
        if (type_of(pc) == PAWN)
            st_->rule50 = 0;
    }

    // 캐슬링 권리 갱신
    if (st_->castling && (castlingRightsMask_[from] | castlingRightsMask_[to])) {
        k ^= Zobrist.castling[st_->castling];
        st_->castling &= ~(castlingRightsMask_[from] | castlingRightsMask_[to]);
        k ^= Zobrist.castling[st_->castling];
    }

    st_->captured = captured;
    sideToMove_ = them;
    st_->checkers = attackers_to(king_square(them)) & pieces(us);
    set_check_info();

    // 앙파상 칸: 상대가 실제로 합법 캡처할 수 있을 때만 설정
    if (is_double_push(m)) {
        st_->epSquare = to - pawn_push(us);
        if (ep_capture_possible())
            k ^= Zobrist.enpassant[file_of(st_->epSquare)];
        else
            st_->epSquare = SQ_NONE;
    }
    st_->key = k;

    // 반복 판정 정보
    st_->repetition = 0;
    const int end = st_->rule50 < st_->pliesFromNull ? st_->rule50 : st_->pliesFromNull;
    if (end >= 4) {
        const StateInfo* stp = st_->previous->previous;
        for (int i = 4; i <= end; i += 2) {
            stp = stp->previous->previous;
            if (stp->key == st_->key) {
                st_->repetition = stp->repetition ? -i : i;
                break;
            }
        }
    }
}

inline void Position::undo_move(Move m) {
    sideToMove_ = ~sideToMove_;
    const Color us = sideToMove_;
    const Square from = from_sq(m), to = to_sq(m);

    if (is_castle(m)) {
        Square kfrom, kto, rfrom, rto;
        castle_squares(us, move_flags(m) == FLAG_KING_CASTLE, kfrom, kto, rfrom, rto);
        remove_piece(kto);
        remove_piece(rto);
        put_piece(make_piece(us, KING), kfrom);
        put_piece(make_piece(us, ROOK), rfrom);
    } else {
        if (is_promotion(m)) {
            remove_piece(to);
            put_piece(make_piece(us, PAWN), to);
        }
        move_piece(to, from);
        if (st_->captured != NO_PIECE) {
            const Square capsq = is_ep(m) ? to - pawn_push(us) : to;
            put_piece(st_->captured, capsq);
        }
    }
    st_ = st_->previous;
    --gamePly_;
}

inline void Position::do_null_move(StateInfo& newSt) {
    newSt = *st_;
    newSt.previous = st_;
    newSt.dirty.n = 0;
    st_ = &newSt;
    if (st_->epSquare != SQ_NONE) {
        st_->key ^= Zobrist.enpassant[file_of(st_->epSquare)];
        st_->epSquare = SQ_NONE;
    }
    st_->key ^= Zobrist.side;
    ++st_->rule50;
    st_->pliesFromNull = 0;
    st_->captured = NO_PIECE;
    st_->repetition = 0;
    sideToMove_ = ~sideToMove_;
    st_->checkers = 0;  // null move 는 체크 중에 하지 않는다
    set_check_info();
}

inline void Position::undo_null_move() {
    st_ = st_->previous;
    sideToMove_ = ~sideToMove_;
}

inline bool Position::is_pseudo_legal(Move m) const {
    if (m == MOVE_NONE || m == MOVE_NULL)
        return false;
    const Color us = sideToMove_;
    const Square from = from_sq(m), to = to_sq(m);
    const int fl = move_flags(m);
    if (fl == 6 || fl == 7 || (from == to && !is_castle(m)))  // Chess960 캐슬은 킹이 제자리일 수 있다
        return false;
    const Piece pc = piece_on(from);
    if (pc == NO_PIECE || color_of(pc) != us)
        return false;
    const PieceType pt = type_of(pc);
    const Piece target = piece_on(to);

    if (is_castle(m)) {
        if (pt != KING || checkers())
            return false;
        const bool kingSide = fl == FLAG_KING_CASTLE;
        const int cr = castling_right(us, kingSide);
        if (!can_castle(cr)) return false;
        Square kfrom, kto, rfrom, rto;
        castle_squares(us, kingSide, kfrom, kto, rfrom, rto);
        return from == kfrom && to == kto && !(pieces() & castlingPath_[cr]);
    }

    if (is_ep(m)) {
        if (pt != PAWN || to != st_->epSquare || !(PawnAttacks[us][from] & square_bb(to)))
            return false;
    } else {
        const bool cap = is_capture(m);
        if (cap) {
            if (target == NO_PIECE || color_of(target) == us || type_of(target) == KING)
                return false;
        } else if (target != NO_PIECE)
            return false;

        if (pt == PAWN) {
            if ((relative_rank(us, to) == RANK_8) != is_promotion(m))
                return false;
            if (cap) {
                if (!(PawnAttacks[us][from] & square_bb(to)))
                    return false;
            } else if (fl == FLAG_DOUBLE_PUSH) {
                if (relative_rank(us, from) != RANK_2 || to != from + 2 * pawn_push(us)
                    || !empty(from + pawn_push(us)))
                    return false;
            } else if (to != from + pawn_push(us))
                return false;
        } else {
            if (is_promotion(m) || fl == FLAG_DOUBLE_PUSH)
                return false;
            if (!(attacks_bb(pt, from, pieces()) & square_bb(to)))
                return false;
        }
    }

    // 체크 중이면 EVASIONS 생성기와 같은 조건
    if (checkers() && pt != KING) {
        if (more_than_one(checkers()))
            return false;
        const Bitboard target2 = between_bb(king_square(us), lsb(checkers())) | checkers();
        if (is_ep(m)) {
            if (!(target2 & (square_bb(to - pawn_push(us)) | square_bb(to))))
                return false;
        } else if (!(target2 & square_bb(to)))
            return false;
    }
    return true;
}

inline bool Position::is_legal(Move m) const {
    const Color us = sideToMove_;
    const Square from = from_sq(m), to = to_sq(m);
    const Square ksq = king_square(us);

    if (is_ep(m)) {
        const Square capsq = to - pawn_push(us);
        const Bitboard occ = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(to);
        return !(attacks_bb<ROOK>(ksq, occ) & pieces(~us, QUEEN, ROOK))
            && !(attacks_bb<BISHOP>(ksq, occ) & pieces(~us, QUEEN, BISHOP));
    }
    if (is_castle(m)) {
        // 킹이 지나가는 칸(출발·도착 포함)이 공격받으면 불법. 킹과 캐슬링 룩을 뺀 점유로 본다:
        // Chess960 에서 룩이 비키며 1랭크 공격선이 열리는 경우도 함께 잡힌다 (표준 체스 결과는 같다)
        Square kfrom, kto, rfrom, rto;
        castle_squares(us, move_flags(m) == FLAG_KING_CASTLE, kfrom, kto, rfrom, rto);
        const Bitboard occ = pieces() ^ square_bb(kfrom) ^ square_bb(rfrom);
        const int step = kto > kfrom ? EAST : WEST;
        for (Square s = kfrom;; s = s + step) {
            if (attackers_to(s, occ) & pieces(~us))
                return false;
            if (s == kto)
                break;
        }
        return true;
    }
    if (type_of(piece_on(from)) == KING)
        return !(attackers_to(to, pieces() ^ square_bb(from)) & pieces(~us));

    return !(blockers_for_king(us) & square_bb(from)) || aligned(from, to, ksq);
}

inline bool Position::gives_check(Move m) const {
    const Color us = sideToMove_;
    const Square from = from_sq(m), to = to_sq(m);
    const Square ksq = king_square(~us);
    const PieceType pt = type_of(piece_on(from));

    if (is_castle(m)) {  // 킹·룩을 옮긴 점유에서 슬라이더 공격을 다시 계산 (룩 직접 체크 + 디스커버드)
        Square kfrom, kto, rfrom, rto;
        castle_squares(us, move_flags(m) == FLAG_KING_CASTLE, kfrom, kto, rfrom, rto);
        const Bitboard occ = (pieces() ^ square_bb(kfrom) ^ square_bb(rfrom)) | square_bb(kto) | square_bb(rto);
        const Bitboard rq = (pieces(us, ROOK, QUEEN) ^ square_bb(rfrom)) | square_bb(rto);
        return (attacks_bb<ROOK>(ksq, occ) & rq) || (attacks_bb<BISHOP>(ksq, occ) & pieces(us, BISHOP, QUEEN));
    }

    // 직접 체크
    if (!is_promotion(m) && !is_castle(m) && (check_squares(pt) & square_bb(to)))
        return true;
    // 디스커버드 체크
    if ((blockers_for_king(~us) & square_bb(from)) && (!aligned(from, to, ksq) || is_castle(m)))
        return true;

    if (is_promotion(m))
        return attacks_bb(promotion_type(m), to, pieces() ^ square_bb(from)) & square_bb(ksq);
    if (is_ep(m)) {
        const Square capsq = to - pawn_push(us);
        const Bitboard occ = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(to);
        return (attacks_bb<ROOK>(ksq, occ) & pieces(us, QUEEN, ROOK))
             | (attacks_bb<BISHOP>(ksq, occ) & pieces(us, QUEEN, BISHOP));
    }
    return false;
}

// Static Exchange Evaluation: 교환 결과가 threshold 이상인가
inline bool Position::see_ge(Move m, Value threshold) const {
    if (is_castle(m) || is_ep(m) || is_promotion(m))
        return VALUE_ZERO >= threshold;

    const Square from = from_sq(m), to = to_sq(m);
    int swap = PieceValue[type_of(piece_on(to))] - threshold;
    if (swap < 0)
        return false;
    swap = PieceValue[type_of(piece_on(from))] - swap;
    if (swap <= 0)
        return true;

    Bitboard occupied = pieces() ^ square_bb(from) ^ square_bb(to);
    Color stm = sideToMove_;
    Bitboard attackers = attackers_to(to, occupied);
    Bitboard stmAttackers, bb;
    int res = 1;

    while (true) {
        stm = ~stm;
        attackers &= occupied;
        if (!(stmAttackers = attackers & pieces(stm)))
            break;
        if (pinners(~stm) & occupied) {
            stmAttackers &= ~blockers_for_king(stm);
            if (!stmAttackers)
                break;
        }
        res ^= 1;

        if ((bb = stmAttackers & pieces(PAWN))) {
            if ((swap = PieceValue[PAWN] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(KNIGHT))) {
            if ((swap = PieceValue[KNIGHT] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
        } else if ((bb = stmAttackers & pieces(BISHOP))) {
            if ((swap = PieceValue[BISHOP] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(ROOK))) {
            if ((swap = PieceValue[ROOK] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= attacks_bb<ROOK>(to, occupied) & pieces(ROOK, QUEEN);
        } else if ((bb = stmAttackers & pieces(QUEEN))) {
            if ((swap = PieceValue[QUEEN] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= (attacks_bb<BISHOP>(to, occupied) & pieces(BISHOP, QUEEN))
                       | (attacks_bb<ROOK>(to, occupied) & pieces(ROOK, QUEEN));
        } else  // 킹: 상대 공격자가 남아 있으면 잡을 수 없다
            return (attackers & ~pieces(stm)) ? res ^ 1 : res;
    }
    return bool(res);
}

inline bool Position::has_insufficient_material() const {
    if (pieces(PAWN, ROOK) | pieces(QUEEN))
        return false;
    const Bitboard minors = pieces(KNIGHT, BISHOP);
    if (!more_than_one(minors))
        return true;  // KvK, KNvK, KBvK
    if (!pieces(KNIGHT)) {
        const Bitboard b = pieces(BISHOP);
        if (!(b & DarkSquares) || !(b & ~DarkSquares))
            return true;  // 모든 비숍이 같은 색 칸
    }
    return false;
}

inline bool Position::is_draw(int ply) const {
    if (st_->rule50 >= 100 && (!checkers() || has_legal_move(*this)))
        return true;
    if (has_insufficient_material())
        return true;
    return st_->repetition && st_->repetition < ply;
}

inline bool Position::pos_is_ok(std::string* why) const {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (pieceCount_[W_KING] != 1 || pieceCount_[B_KING] != 1) return fail("킹 개수");
    if (byColor_[WHITE] & byColor_[BLACK]) return fail("색 비트보드 겹침");
    if ((byColor_[WHITE] | byColor_[BLACK]) != byType_[ALL_PIECES]) return fail("전체 비트보드 불일치");
    for (int p1 = PAWN; p1 <= KING; ++p1)
        for (int p2 = PAWN; p2 <= KING; ++p2)
            if (p1 != p2 && (byType_[p1] & byType_[p2])) return fail("기물 비트보드 겹침");
    for (Square s = SQ_A1; s <= SQ_H8; ++s) {
        const Piece pc = board_[s];
        const bool inBB = byType_[ALL_PIECES] & square_bb(s);
        if ((pc != NO_PIECE) != inBB) return fail("board/bitboard 불일치");
        if (pc != NO_PIECE && !(pieces(color_of(pc), type_of(pc)) & square_bb(s))) return fail("기물 위치 불일치");
    }
    for (int pc = 0; pc < PIECE_NB; ++pc) {
        if (type_of(Piece(pc)) == NO_PIECE_TYPE || type_of(Piece(pc)) == 7) continue;
        if (pieceCount_[pc] != popcount(pieces(color_of(Piece(pc)), type_of(Piece(pc))))) return fail("기물 개수 불일치");
    }
    if (attackers_to(king_square(~sideToMove_)) & pieces(sideToMove_)) return fail("비차례 킹 체크");
    if (st_->key != compute_key()) return fail("key 불일치");
    if (st_->pawnKey != compute_pawn_key()) return fail("pawnKey 불일치");
    if (st_->materialKey != compute_material_key()) return fail("materialKey 불일치");
    if (st_->checkers != (attackers_to(king_square(sideToMove_)) & pieces(~sideToMove_))) return fail("checkers 불일치");
    return true;
}

inline std::string Position::to_string() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        s += char('1' + r);
        s += ' ';
        for (int f = 0; f < 8; ++f) {
            const Piece pc = piece_on(make_square(f, r));
            s += pc == NO_PIECE ? '.' : " PNBRQK  pnbrqk"[pc];
            s += ' ';
        }
        s += '\n';
    }
    s += "  a b c d e f g h\nFEN: " + fen() + "\n";
    return s;
}

}  // namespace dolus::core
