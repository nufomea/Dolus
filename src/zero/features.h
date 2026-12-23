// ======================================================================
// Dolus 4 (예비) — src/zero/features.h
// ======================================================================
// 책임: 포지션 → 23종 정보 (예: 아군 이동 가능 칸, 상대 잠재적 체크 칸) → 토큰(정보별·기물별·칸별).
//
// 포함할 내용:
//   - struct Board : 비트보드만 가진 가벼운 보드 (Position 또는 학습 샘플에서 만든다)
//   - struct SidePlanes : 한쪽의 정보 10종 × 기물 6종 비트보드, compute_side()
//   - enum TokenKind, struct Features : 슬롯(토큰)별 활성 특징 목록 (희소), extract()
//   - is_mated() : 수를 둔 뒤의 보드에서 메이트 판정
//
// 정의 (docs/DOLUS4.md §2):
//   이동 = 합법으로 갈 수 있는 빈 칸, 잡는 = 합법으로 잡을 수 있는 칸, 공격 = 통제하는 칸(아군 칸 제외, 핀 무시)
//   잠재적 = 장애물 하나(가로막는 기물, 그 칸의 아군 기물, 핀)만 해결되면 갈 수 있는 칸
//   차례가 아닌 쪽은 "지금 그 쪽 차례라면"으로 계산한다. 캐슬링은 캐슬링 토큰에만 넣는다.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <cstdint>
#include <string>

#include "../core/position.h"
#include "../train/dataformat.h"

namespace dolus::zero {

using namespace core;

// ---------------------------------------------------------------- 정보 정의 (정보별 토큰화에서는 정보 = 토큰)
enum Info : int {
    I_PIECE, I_MOVE, I_ATTACK, I_CAPTURE, I_CHECK, I_MATE,
    I_POT_MOVE, I_POT_ATTACK, I_POT_CHECK, I_POT_MATE, INFO_NB
};
constexpr int TOK_CASTLE = 2 * INFO_NB, TOK_EP = TOK_CASTLE + 1, TOK_STATE = TOK_EP + 1, TOKEN_NB = TOK_STATE + 1;  // 23
constexpr int PLANE_FEATS = 6 * 64;  // 기물 종류 × 칸
// 상태 토큰의 특징 번호
enum StateFeat : int { SF_WHITE_TURN, SF_BLACK_TURN, SF_RULE50, SF_REPEATED, SF_IN_CHECK, SF_DOUBLE_CHECK, STATE_FEATS };

constexpr int token_feats(int t) { return t < TOK_CASTLE ? PLANE_FEATS : t == TOK_STATE ? int(STATE_FEATS) : 8; }

inline const char* const INFO_NAME[INFO_NB] = {"기물 위치", "이동 칸", "공격 칸", "잡는 칸", "체크 칸",
                                               "체크메이트 칸", "잠재적 이동 칸", "잠재적 공격 칸", "잠재적 체크 칸", "잠재적 체크메이트 칸"};
inline const char* const INFO_KEY[INFO_NB] = {"piece", "move", "attack", "capture", "check", "mate", "pmove", "pattack", "pcheck", "pmate"};
// 아군 = 평가하는 포지션의 차례인 쪽
inline std::string token_name(int t) {
    if (t < TOK_CASTLE) return std::string(t < INFO_NB ? "아군 " : "상대 ") + INFO_NAME[t % INFO_NB];
    return t == TOK_CASTLE ? "캐슬링" : t == TOK_EP ? "앙파상" : "상태(차례·50수·반복·체크)";
}
inline std::string token_key(int t) {
    if (t < TOK_CASTLE) return std::string(t < INFO_NB ? "us_" : "them_") + INFO_KEY[t % INFO_NB];
    return t == TOK_CASTLE ? "castle" : t == TOK_EP ? "ep" : "state";
}
inline int token_from_key(const std::string& k) {
    for (int t = 0; t < TOKEN_NB; ++t)
        if (token_key(t) == k) return t;
    return -1;
}

// ---------------------------------------------------------------- 가벼운 보드
struct Board {
    Bitboard type[PIECE_TYPE_NB] = {};
    Bitboard color[COLOR_NB] = {};
    Color stm = WHITE;
    int castling = 0;
    Square ep = SQ_NONE;
    int rule50 = 0;
    bool repeated = false;

    Bitboard occ() const { return color[WHITE] | color[BLACK]; }
    Bitboard pcs(Color c, PieceType pt) const { return color[c] & type[pt]; }
    void remove(Square s) {
        const Bitboard m = ~square_bb(s);
        for (int pt = PAWN; pt <= KING; ++pt) type[pt] &= m;
        color[WHITE] &= m;
        color[BLACK] &= m;
    }
    void put(Color c, PieceType pt, Square s) {
        type[pt] |= square_bb(s);
        color[c] |= square_bb(s);
    }
    // c 쪽 기물 중 s 를 공격하는 것
    Bitboard attackers(Color c, Square s, Bitboard occupied) const {
        return color[c] & ((PawnAttacks[~c][s] & type[PAWN]) | (attacks_bb<KNIGHT>(s, 0) & type[KNIGHT])
                         | (attacks_bb<KING>(s, 0) & type[KING])
                         | (attacks_bb<BISHOP>(s, occupied) & (type[BISHOP] | type[QUEEN]))
                         | (attacks_bb<ROOK>(s, occupied) & (type[ROOK] | type[QUEEN])));
    }
    // attacker 쪽 슬라이더와 k 사이에 혼자 끼어 있는 기물 (색 무관)
    Bitboard blockers(Color attacker, Square k) const {
        Bitboard sn = color[attacker] & ((attacks_bb<ROOK>(k, 0) & (type[ROOK] | type[QUEEN]))
                                       | (attacks_bb<BISHOP>(k, 0) & (type[BISHOP] | type[QUEEN])));
        Bitboard out = 0;
        while (sn) {
            const Bitboard b = between_bb(k, pop_lsb(sn)) & occ();
            if (b && !more_than_one(b)) out |= b;
        }
        return out;
    }
};

inline Board board_of(const Position& pos) {
    Board b;
    for (int pt = PAWN; pt <= KING; ++pt) b.type[pt] = pos.pieces(PieceType(pt));
    b.color[WHITE] = pos.pieces(WHITE);
    b.color[BLACK] = pos.pieces(BLACK);
    b.stm = pos.side_to_move();
    b.castling = pos.castling_rights();
    b.ep = pos.ep_square();
    b.rule50 = pos.rule50_count();
    b.repeated = pos.state()->repetition != 0;
    return b;
}

// 학습 샘플 → 보드. 반복 여부는 trap 필드에 둔다 (selfplay.h)
inline Board board_of(const train::PackedSample& s) {
    Board b;
    Bitboard o = s.occupancy;
    for (int i = 0; o; ++i) {
        const Piece p = s.piece_at_index(i);
        b.put(color_of(p), type_of(p), pop_lsb(o));
    }
    b.stm = s.stm();
    b.castling = s.castling();
    if (s.has_ep()) b.ep = make_square(s.ep_file, b.stm == WHITE ? 5 : 2);
    b.rule50 = s.rule50;
    b.repeated = s.trap != 0;
    return b;
}

// def 쪽 킹이 체크메이트인가. ep: def 쪽이 잡을 수 있는 앙파상 칸 (없으면 SQ_NONE)
inline bool is_mated(const Board& b, Color def, Square ep = SQ_NONE) {
    const Color att = ~def;
    const Bitboard occ = b.occ();
    const Square k = lsb(b.pcs(def, KING));
    const Bitboard checkers = b.attackers(att, k, occ);
    if (!checkers) return false;
    Bitboard esc = attacks_bb<KING>(k, 0) & ~b.color[def];
    while (esc)
        if (!b.attackers(att, pop_lsb(esc), occ ^ square_bb(k))) return false;
    if (more_than_one(checkers)) return true;
    const Square c = lsb(checkers);
    const Bitboard free = b.color[def] & ~b.type[KING] & ~b.blockers(att, k);
    if (b.attackers(def, c, occ) & free) return false;
    if (ep != SQ_NONE) {
        const Square cap = ep - pawn_push(def);
        Bitboard ps = PawnAttacks[att][ep] & b.pcs(def, PAWN);
        while (ps) {
            Board x = b;
            x.remove(pop_lsb(ps));
            x.remove(cap);
            x.put(def, PAWN, ep);
            if (!x.attackers(att, k, x.occ())) return false;
        }
    }
    Bitboard block = between_bb(k, c);
    const Bitboard pawns = free & b.type[PAWN];
    while (block) {
        const Square s = pop_lsb(block);
        if (b.attackers(def, s, occ) & free & ~b.type[PAWN]) return false;
        const int from = int(s) - pawn_push(def);
        if (from >= 0 && from < 64) {
            if (pawns & square_bb(Square(from))) return false;
            const int from2 = from - pawn_push(def);
            if (relative_rank(def, s) == 3 && !(occ & square_bb(Square(from))) && (pawns & square_bb(Square(from2)))) return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- 한쪽의 정보 10종
struct PieceInfo {  // 기물 하나의 정보
    PieceType pt;
    Square s;
    Bitboard p[INFO_NB];
};
struct SidePlanes {
    Bitboard p[INFO_NB][PIECE_TYPE_NB] = {};  // 종류별 합집합
    PieceInfo pc[64];                         // 기물별 (n 개)
    int n = 0;
    Bitboard any(int info) const {
        Bitboard r = 0;
        for (int pt = PAWN; pt <= KING; ++pt) r |= p[info][pt];
        return r;
    }
};

inline void compute_side(const Board& b, Color us, SidePlanes& out) {
    PieceInfo* cur = nullptr;
    const Color them = ~us;
    const Bitboard occ = b.occ(), own = b.color[us], opp = b.color[them];
    const Square k = lsb(b.pcs(us, KING)), ok = lsb(b.pcs(them, KING));
    const Bitboard pinned = b.blockers(them, k) & own;
    const Bitboard disc = b.blockers(us, ok) & own;
    const Bitboard checkers = b.attackers(them, k, occ);
    // 체크 중이면 킹이 아닌 기물은 막거나 잡는 칸으로만
    const Bitboard evade = !checkers ? ~0ULL : more_than_one(checkers) ? 0 : (between_bb(k, lsb(checkers)) | checkers);
    const Square ep = us == b.stm ? b.ep : SQ_NONE;
    const int up = pawn_push(us);

    // 기물이 to 에 놓이면 체크·메이트가 되는가 (obstacle: 함께 치우는 장애물)
    auto check_after = [&](PieceType pt, Square s, Square to, Square obstacle, bool potential) {
        if (obstacle == ok || obstacle == k || to == ok || to == k) return;
        const bool promo = pt == PAWN && relative_rank(us, to) == 7;
        // 후보 거르기: 직접 체크할 수 있는 칸이 아니고 디스커버드도 아니면 끝
        Bitboard o = (occ & ~square_bb(s)) | square_bb(to);
        if (obstacle != SQ_NONE && obstacle != to) o &= ~square_bb(obstacle);
        const bool isEp = to == ep && pt == PAWN && file_of(s) != file_of(to);
        const bool discovered = !potential && ((disc & square_bb(s)) || isEp);
        for (PieceType q : {promo ? QUEEN : pt, KNIGHT}) {
            const bool direct = q == PAWN ? bool(PawnAttacks[us][to] & square_bb(ok))
                              : q == KING ? false : bool(attacks_bb(q, to, o) & square_bb(ok));
            if (direct || discovered) {
                Board x = b;
                x.remove(s);
                if (obstacle != SQ_NONE) x.remove(obstacle);
                x.remove(isEp ? to - up : to);
                x.put(us, q, to);
                if (direct || x.attackers(us, ok, x.occ())) {
                    cur->p[potential ? I_POT_CHECK : I_CHECK] |= square_bb(to);
                    const Square nep = pt == PAWN && int(to) - int(s) == 2 * up ? s + up : SQ_NONE;
                    if (is_mated(x, them, nep)) cur->p[potential ? I_POT_MATE : I_MATE] |= square_bb(to);
                }
            }
            if (!promo) break;
        }
    };

    for (int pti = PAWN; pti <= KING; ++pti) {
        const PieceType pt = PieceType(pti);
        Bitboard ps = b.pcs(us, pt);
        while (ps) {
            const Square s = pop_lsb(ps);
            cur = &out.pc[out.n++];
            *cur = PieceInfo{pt, s, {}};
            cur->p[I_PIECE] = square_bb(s);
            const Bitboard line = (pinned & square_bb(s)) ? line_bb(k, s) : ~0ULL;
            Bitboard att, quiet, cap, potMove = 0, potAtt = 0, xray = 0;
            if (pt == PAWN) {
                att = PawnAttacks[us][s];
                quiet = 0;
                const Square f1 = s + up;
                const bool start = relative_rank(us, s) == 1;
                if (!(occ & square_bb(f1))) {
                    quiet |= square_bb(f1);
                    if (start) (occ & square_bb(f1 + up) ? xray : quiet) |= square_bb(f1 + up);
                } else {
                    xray |= square_bb(f1);
                    if (start && !(occ & square_bb(f1 + up))) xray |= square_bb(f1 + up);
                }
                xray &= line;  // 폰 전진은 잡지 못하므로 막은 기물이 상대여도 '잠재적 이동'
                potMove |= xray | (att & own & line);
                cap = att & opp;
            } else {
                att = attacks_bb(pt, s, occ);
                quiet = att & ~occ;
                cap = att & opp;
                if (pt == KING) {
                    Bitboard t = att, safe = 0;
                    while (t) {
                        const Square q = pop_lsb(t);
                        if (!b.attackers(them, q, occ ^ square_bb(s))) safe |= square_bb(q);
                    }
                    quiet &= safe;
                    cap &= safe;
                    potMove |= att & own & safe;
                } else {
                    potMove |= att & own & line;
                    if (pt != KNIGHT) {
                        xray = attacks_bb(pt, s, occ & ~att) & ~att & ~own & line;
                        potMove |= xray & ~opp;
                        potAtt |= xray & opp;
                    }
                }
            }
            cur->p[I_ATTACK] |= att & ~own;
            cap &= ~square_bb(ok);
            // 핀 때문에 못 가는 칸
            potMove |= quiet & ~line;
            potAtt |= cap & ~line;
            const Bitboard mask = pt == KING ? ~0ULL : line & evade;
            Bitboard lq = quiet & mask, lc = cap & mask;
            if (pt == PAWN && ep != SQ_NONE && (att & square_bb(ep))) {  // 앙파상: 두 폰이 빠진 뒤 킹이 안전할 때만
                Board x = b;
                x.remove(s);
                x.remove(ep - up);
                x.put(us, PAWN, ep);
                if (!x.attackers(them, k, x.occ())) lc |= square_bb(ep);
            }
            cur->p[I_MOVE] |= lq;
            cur->p[I_CAPTURE] |= lc;
            cur->p[I_POT_MOVE] |= potMove;
            cur->p[I_POT_ATTACK] |= potAtt & ~square_bb(ok);
            for (Bitboard t = lq | lc; t;) check_after(pt, s, pop_lsb(t), SQ_NONE, false);
            for (Bitboard t = (potMove | potAtt) & ~square_bb(ok); t;) {
                const Square to = pop_lsb(t);
                Square obs = SQ_NONE;
                if (xray & square_bb(to)) {
                    const Bitboard bt = (between_bb(s, to) | (pt == PAWN ? square_bb(to) : 0)) & occ;
                    obs = lsb(bt);
                }
                check_after(pt, s, to, obs, true);
            }
            for (int i = 0; i < INFO_NB; ++i) out.p[i][pt] |= cur->p[i];
        }
    }
}

// ---------------------------------------------------------------- 희소 특징
// 토큰화 방식: 트랜스포머에 들어가는 자리(슬롯)를 무엇으로 나눌까
//   INFO   : 정보 종류마다 하나 (23개)
//   PIECE  : 기물마다 하나 + 공통 하나 (캐슬링·앙파상·상태)
//   SQUARE : 칸마다 하나 (64) + 공통 하나
enum TokenKind : int { TK_INFO, TK_PIECE, TK_SQUARE, TOKEN_KIND_NB };
inline const char* const TOKEN_KIND_KEY[TOKEN_KIND_NB] = {"info", "piece", "square"};
constexpr int SLOT_MAX = 65;
// 슬롯 편향 번호: 0 은 CLS. INFO: 1 + 정보. PIECE: 1 공통, 2 기물. SQUARE: 1 공통, 2 + 칸
constexpr int slot_biases(int kind) { return kind == TK_INFO ? TOKEN_NB + 1 : kind == TK_PIECE ? 3 : 66; }
// 정보 t 의 임베딩 행 수. SQUARE 는 칸이 슬롯 편향에 있으므로 기물 종류만
constexpr int info_rows(int kind, int t) { return kind == TK_SQUARE && t < TOK_CASTLE ? 6 : token_feats(t); }

struct Features {
    static constexpr int CAP = 1536;
    int slots = 0;
    uint16_t start[SLOT_MAX + 1] = {};  // 슬롯 i 의 특징 = [start[i], start[i + 1])
    uint8_t bias[SLOT_MAX];
    int8_t piece[SLOT_MAX];   // PIECE: 기물 종류 (상대는 + 8), 공통 0. 해석용
    int8_t square[SLOT_MAX];  // PIECE·SQUARE: 실제 칸 (공통 −1). 해석용
    uint8_t info[CAP];        // 정보 종류 (0 ~ TOKEN_NB − 1)
    uint16_t idx[CAP];        // 그 정보의 임베딩 행
    float rule50 = 0;         // SF_RULE50 특징의 값 (나머지는 모두 1)
    int n = 0;
    float value(int i) const { return info[i] == TOK_STATE && idx[i] == SF_RULE50 ? rule50 : 1.0f; }
};

inline int feat_index(int pt, Square s, Color persp, bool mirror) {
    return (pt - 1) * 64 + (int(s) ^ (persp == WHITE ? 0 : 56) ^ (mirror ? 7 : 0));
}

// 캐슬링이 지금 가능한가 (표준 배치만)
inline bool castle_now(const Board& b, Color c, bool kingSide) {
    if (!(b.castling & Position::castling_right(c, kingSide))) return false;
    const Square k = make_square(FILE_E, c == WHITE ? 0 : 7), r = make_square(kingSide ? FILE_H : FILE_A, rank_of(k));
    if (!(b.pcs(c, KING) & square_bb(k)) || !(b.pcs(c, ROOK) & square_bb(r)) || (between_bb(k, r) & b.occ())) return false;
    for (int i = 0; i <= 2; ++i)
        if (b.attackers(~c, k + (kingSide ? i : -i), b.occ())) return false;
    return true;
}

// 보드를 차례인 쪽에서 본 특징 목록으로. infos: 켜진 정보 비트. mirror: 좌우 반전 (캐슬링 권리가 없을 때만 쓸 것)
inline void extract(const Board& b, Features& f, int kind = TK_INFO, uint32_t infos = (1u << TOKEN_NB) - 1, bool mirror = false) {
    const Color us = b.stm;
    f.n = f.slots = 0;
    auto open = [&](int bias, int piece = 0, int square = -1) {
        f.bias[f.slots] = uint8_t(bias);
        f.piece[f.slots] = int8_t(piece);
        f.square[f.slots] = int8_t(square);
        f.start[f.slots++] = uint16_t(f.n);
    };
    auto add = [&](int t, int i) {
        if (f.n >= Features::CAP || !(infos >> t & 1)) return;
        f.info[f.n] = uint8_t(t);
        f.idx[f.n++] = uint16_t(i);
    };
    auto castle = [&]() {
        if (b.castling)
            for (int side = 0; side < 2; ++side)
                for (int q = 0; q < 2; ++q) {
                    const Color c = side == 0 ? us : ~us;
                    if (b.castling & Position::castling_right(c, q == 0)) add(TOK_CASTLE, side * 4 + q);
                    if (castle_now(b, c, q == 0)) add(TOK_CASTLE, side * 4 + 2 + q);
                }
    };
    auto ep = [&]() {
        if (b.ep != SQ_NONE) add(TOK_EP, file_of(b.ep) ^ (mirror ? 7 : 0));
    };
    f.rule50 = float(std::min(b.rule50, 100)) / 100.0f;
    auto state = [&]() {
        add(TOK_STATE, us == WHITE ? SF_WHITE_TURN : SF_BLACK_TURN);
        add(TOK_STATE, SF_RULE50);
        if (b.repeated) add(TOK_STATE, SF_REPEATED);
        const Bitboard ch = b.attackers(~us, lsb(b.pcs(us, KING)), b.occ());
        if (ch) add(TOK_STATE, SF_IN_CHECK);
        if (more_than_one(ch)) add(TOK_STATE, SF_DOUBLE_CHECK);
    };
    if (kind != TK_INFO) {
        open(1);
        castle();
        ep();
        state();
    }
    SidePlanes sp[2];
    compute_side(b, us, sp[0]);
    compute_side(b, ~us, sp[1]);
    if (kind == TK_INFO) {
        for (int t = 0; t < TOK_CASTLE; ++t) {
            if (!(infos >> t & 1)) continue;
            open(1 + t);
            for (int pt = PAWN; pt <= KING; ++pt)
                for (Bitboard x = sp[t / INFO_NB].p[t % INFO_NB][pt]; x;) add(t, feat_index(pt, pop_lsb(x), us, mirror));
        }
        if (infos >> TOK_CASTLE & 1) { open(1 + TOK_CASTLE); castle(); }
        if (infos >> TOK_EP & 1) { open(1 + TOK_EP); ep(); }
        if (infos >> TOK_STATE & 1) { open(1 + TOK_STATE); state(); }
    } else if (kind == TK_PIECE) {
        for (int side = 0; side < 2; ++side)
            for (int k = 0; k < sp[side].n && f.slots < SLOT_MAX; ++k) {
                const PieceInfo& p = sp[side].pc[k];
                open(2, p.pt + 8 * side, p.s);
                for (int i = 0; i < INFO_NB; ++i)
                    for (Bitboard x = p.p[i]; x;) add(side * INFO_NB + i, feat_index(p.pt, pop_lsb(x), us, mirror));
            }
    } else {
        for (int q = 0; q < 64; ++q) {
            const Square s = Square(q ^ (us == WHITE ? 0 : 56) ^ (mirror ? 7 : 0));
            open(2 + q, 0, s);
            for (int t = 0; t < TOK_CASTLE; ++t)
                for (int pt = PAWN; pt <= KING; ++pt)
                    if (sp[t / INFO_NB].p[t % INFO_NB][pt] & square_bb(s)) {
                        if (t % INFO_NB == I_PIECE) f.piece[f.slots - 1] = int8_t(pt + 8 * (t / INFO_NB));
                        add(t, pt - 1);
                    }
        }
    }
    f.start[f.slots] = uint16_t(f.n);
}

inline const char* const PIECE_NAME[PIECE_TYPE_NB] = {"빈 칸", "폰", "나이트", "비숍", "룩", "퀸", "킹"};
inline std::string sq_name(int s) { return std::string(1, char('a' + (s & 7))) + char('1' + (s >> 3)); }

// 특징 이름 (해석 출력용): "아군 룩 a1 잠재적 이동 칸 e7". slot: 그 특징이 든 슬롯
inline std::string feat_name(const Features& f, int kind, int slot, int k, Color persp) {
    const int t = f.info[k], i = f.idx[k];
    if (t < TOK_CASTLE) {
        const std::string side = t < INFO_NB ? "아군 " : "상대 ";
        const char* info = INFO_NAME[t % INFO_NB];
        const bool bySquare = kind == TK_SQUARE;
        const int s = bySquare ? f.square[slot] : (i & 63) ^ (persp == WHITE ? 0 : 56);
        const std::string pn = PIECE_NAME[(bySquare ? i : i / 64) + 1];
        const bool own = kind == TK_PIECE && t % INFO_NB != I_PIECE;
        return side + pn + (own ? " " + sq_name(f.square[slot]) : "") + " " + info + " " + sq_name(s);
    }
    if (t == TOK_CASTLE)
        return std::string(i < 4 ? "아군 " : "상대 ") + ((i & 1) ? "퀸" : "킹") + "사이드 캐슬링 " + ((i & 2) ? "지금 가능" : "권리");
    if (t == TOK_EP) return std::string("앙파상 ") + char('a' + i) + "파일";
    static const char* sn[] = {"백 차례", "흑 차례", "50수 카운터", "반복된 포지션", "체크 중", "더블 체크"};
    return sn[i];
}

}  // namespace dolus::zero
