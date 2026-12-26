// ======================================================================
// Dolus 4 (예비) — src/zero/features.h
// ======================================================================
// 책임: 포지션 → 기물 위치·합법 이동·합법 공격 및 규칙 상태 → 희소 토큰.
//
// 포함할 내용:
//   - struct Board : 비트보드만 가진 가벼운 보드 (Position 또는 학습 샘플에서 만든다)
//   - struct FeatureCache : 기물별 합법 특징과 증분 갱신에 필요한 보드 상태
//   - enum TokenKind, struct Features : 슬롯(토큰)별 활성 특징 목록 (희소), extract()
//
// 정의 (docs/DOLUS4.md §2):
//   이동 = 합법으로 갈 수 있는 빈 칸, 공격 = 합법 공격 범위(폰의 빈 대각선 포함, 아군 칸 제외).
//   핀에 걸린 기물은 위치만 기록한다. 이는 입력 특징의 정의이며 실제 합법 수 생성기를 바꾸지 않는다.
//   절대 색·좌표로 양쪽 특징을 계산한다. 차례 아닌 쪽은 "지금 그 쪽 차례라면"으로 간주하되 앙파상은 실제 차례만.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "../core/position.h"
#include "../train/dataformat.h"

namespace dolus::zero {

using namespace core;

// ---------------------------------------------------------------- 정보 정의
enum Info : int {
    I_PIECE, I_MOVE, I_ATTACK, INFO_NB
};
constexpr int TOK_CASTLE = 2 * INFO_NB, TOK_EP = TOK_CASTLE + 1, TOK_STATE = TOK_EP + 1, TOKEN_NB = TOK_STATE + 1;  // 9
// 새 망에서 활성화하는 정보: 각 색의 위치·이동·공격과 공통 규칙 상태.
constexpr uint32_t FEATURE_MASK = (1u << TOKEN_NB) - 1;
constexpr int PLANE_FEATS = 6 * 64;  // 기물 종류 × 칸
// 상태 토큰의 특징 번호
enum StateFeat : int { SF_WHITE_TURN, SF_BLACK_TURN, SF_RULE50, SF_REPEATED, SF_IN_CHECK, SF_DOUBLE_CHECK, SF_THREEFOLD, STATE_FEATS };

constexpr int token_feats(int t) { return t < TOK_CASTLE ? PLANE_FEATS : t == TOK_STATE ? int(STATE_FEATS) : t == TOK_CASTLE ? 4 : 8; }

inline const char* const INFO_NAME[INFO_NB] = {"기물 위치", "이동 칸", "공격 칸"};
inline const char* const INFO_KEY[INFO_NB] = {"piece", "move", "attack"};
// 새 입력의 색은 절대 좌표계로 표현한다.
inline std::string token_name(int t) {
    if (t < TOK_CASTLE) return std::string(t < INFO_NB ? "백 " : "흑 ") + INFO_NAME[t % INFO_NB];
    return t == TOK_CASTLE ? "캐슬링" : t == TOK_EP ? "앙파상" : "상태(차례·50수·반복·체크)";
}
inline std::string token_key(int t) {
    if (t < TOK_CASTLE) return std::string(t < INFO_NB ? "white_" : "black_") + INFO_KEY[t % INFO_NB];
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
    bool repeated = false, threefold = false;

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
    b.threefold = pos.is_threefold();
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
    b.threefold = s.trap == 2;  // 종국이면 2; 일반 자기대국 샘플은 0/1만 사용한다.
    return b;
}

// ---------------------------------------------------------------- 희소 특징
// 토큰화 방식: 트랜스포머에 들어가는 자리(슬롯)를 무엇으로 나눌까
//   PIECE  : 기물마다 하나 + 공통 하나 (캐슬링·앙파상·상태)
//   SQUARE : 칸마다 하나 (64) + 공통 하나
enum TokenKind : int { TK_PIECE, TK_SQUARE, TOKEN_KIND_NB };
inline const char* const TOKEN_KIND_KEY[TOKEN_KIND_NB] = {"piece", "square"};
constexpr int SLOT_MAX = 65;
// 슬롯 편향 번호: 0 은 CLS. PIECE: 1 공통, 2 기물. SQUARE: 1 공통, 2 + 칸
constexpr int slot_biases(int kind) { return kind == TK_PIECE ? 3 : 66; }
// SQUARE의 칸은 슬롯 편향에 포함한다.
constexpr int info_rows(int kind, int t) {
    return kind == TK_SQUARE && t < TOK_CASTLE ? 6 : token_feats(t);
}

struct Features {
    static constexpr int CAP = 1536;
    int slots = 0;
    uint16_t start[SLOT_MAX + 1] = {};  // 슬롯 i 의 특징 = [start[i], start[i + 1])
    uint8_t bias[SLOT_MAX];
    int8_t piece[SLOT_MAX];   // PIECE: 기물 종류 (흑은 + 8), 공통 0. 해석용
    int8_t square[SLOT_MAX];  // PIECE·SQUARE: 실제 칸 (공통 −1). 해석용
    uint8_t info[CAP];        // 정보 종류 (0 ~ TOKEN_NB − 1)
    uint16_t idx[CAP];        // 그 정보의 임베딩 행
    float rule50 = 0;         // SF_RULE50 특징의 값 (나머지는 모두 1)
    int n = 0;
    float value(int i) const { return info[i] == TOK_STATE && idx[i] == SF_RULE50 ? rule50 : 1.0f; }
};

// 절대 좌표를 쓰므로 차례가 바뀌어도 기물 특징의 임베딩 주소는 그대로다.
inline int feat_index(int pt, Square s, Color, bool mirror) {
    return (pt - 1) * 64 + (int(s) ^ (mirror ? 7 : 0));
}

// 캐슬링 (표준 배치); 킹·룩을 제외하고 킹 경로에 대한 공격을 검사한다.
inline bool castle_now(const Board& b, Color c, bool kingSide) {
    if (!(b.castling & Position::castling_right(c, kingSide))) return false;
    const Square k = make_square(FILE_E, c == WHITE ? 0 : 7), r = make_square(kingSide ? FILE_H : FILE_A, rank_of(k));
    if (!(b.pcs(c, KING) & square_bb(k)) || !(b.pcs(c, ROOK) & square_bb(r)) || (between_bb(k, r) & b.occ())) return false;
    const Bitboard occ = b.occ() & ~(square_bb(k) | square_bb(r));
    for (int i = 0; i <= 2; ++i)
        if (b.attackers(~c, k + (kingSide ? i : -i), occ)) return false;
    return true;
}

struct FeaturePiece {
    Piece pc = NO_PIECE;
    Bitboard move = 0, attack = 0, footprint = 0;
};
struct FeatureCache {
    Board board;
    std::array<FeaturePiece, 64> pieces{};
    Bitboard pinned[COLOR_NB] = {}, evade[COLOR_NB] = {};
    int hits = 0, misses = 0;  // 마지막 추출에서 재사용/계산한 기물 수
    bool valid = false;
    void clear() { pieces = {}; valid = false; hits = misses = 0; }
};

inline Square effective_ep(const Board& b, Color c) { return b.stm == c ? b.ep : SQ_NONE; }

// 양쪽 킹의 핀/체크 제약은 저렴하게 다시 계산하고, 위치 및 이동/공격 결과가
// 변할 수 있는 기물만 재계산한다. 왕의 이동은 멀리 떨어진 적의 기물에도 의존하므로
// 보드가 바뀌면 다시 계산한다. 앙파상은 사라지는 폰의 뒤에 있는 공격선도 확인한다.
inline void refresh_features(const Board& b, FeatureCache& out) {
    const Bitboard occ = b.occ();
    Bitboard changed = out.valid ? (b.color[WHITE] ^ out.board.color[WHITE]) | (b.color[BLACK] ^ out.board.color[BLACK]) : ~0ULL;
    if (out.valid)
        for (int pt = PAWN; pt <= KING; ++pt) changed |= b.type[pt] ^ out.board.type[pt];
    Bitboard pin[COLOR_NB] = {}, evade[COLOR_NB] = {};
    Square king[COLOR_NB] = {lsb(b.pcs(WHITE, KING)), lsb(b.pcs(BLACK, KING))};
    for (Color us : {WHITE, BLACK}) {
        pin[us] = b.blockers(~us, king[us]) & b.color[us];
        const Bitboard checkers = b.attackers(~us, king[us], occ);
        evade[us] = !checkers ? ~0ULL : more_than_one(checkers) ? 0 : between_bb(king[us], lsb(checkers)) | checkers;
    }
    out.hits = out.misses = 0;
    if (out.valid)
        for (Bitboard removed = out.board.occ() & ~occ; removed;) out.pieces[pop_lsb(removed)] = {};
    for (Bitboard occupied = occ; occupied;) {
        const Square sq = pop_lsb(occupied);
        const int qi = int(sq);
        const Bitboard bit = square_bb(sq);
        FeaturePiece& f = out.pieces[qi];
        Piece pc = out.valid && !(changed & bit) ? f.pc : NO_PIECE;
        if (!pc) {
            PieceType pt = PAWN;
            while (pt < KING && !(b.type[pt] & bit)) pt = PieceType(int(pt) + 1);
            pc = make_piece(b.color[WHITE] & bit ? WHITE : BLACK, pt);
        }
        const PieceType pt = type_of(pc);
        const Color us = color_of(pc), them = ~us;
        const Square ep = effective_ep(b, us);
        const bool pawnEp = pt == PAWN && ep != SQ_NONE && (PawnAttacks[us][sq] & square_bb(ep));
        const bool oldEp = out.valid && pt == PAWN && effective_ep(out.board, us) != SQ_NONE
            && (PawnAttacks[us][sq] & square_bb(effective_ep(out.board, us)));
        const bool kingDirty = pt == KING && (changed || !out.valid || b.castling != out.board.castling);
        if (out.valid && pc == f.pc && !kingDirty && !(changed & f.footprint)
            && !(bit & (pin[us] ^ out.pinned[us])) && evade[us] == out.evade[us]
            && (!(pawnEp || oldEp) || (!changed && ep == effective_ep(out.board, us)))) {
            ++out.hits;
            continue;
        }
        ++out.misses;
        f = {};
        f.pc = pc;
        Bitboard att = 0, quiet = 0;
        if (pt == PAWN) {
            const int up = pawn_push(us), next = qi + up;
            att = PawnAttacks[us][sq];
            f.footprint = att;
            if (unsigned(next) < 64u) {
                const Bitboard one = square_bb(Square(next));
                f.footprint |= one;
                if (!(occ & one)) quiet = one;
                if (relative_rank(us, sq) == 1) {
                    const Bitboard two = square_bb(Square(next + up));
                    f.footprint |= two;
                    if (quiet && !(occ & two)) quiet |= two;
                }
            }
        } else {
            f.footprint = attacks_bb(pt, sq, 0);
            att = attacks_bb(pt, sq, occ);
            quiet = att & ~occ;
        }
        // 핀은 모델 입력에서만 모두 차단한다. 핀 방향의 합법수는 실제 정책 후보에 남는다.
        if (pin[us] & bit) continue;
        att &= ~b.color[us] & ~b.pcs(them, KING);
        if (pt == KING) {
            Bitboard t = att, safe = 0;
            while (t) {
                const Square to = pop_lsb(t);
                if (!b.attackers(them, to, occ & ~bit)) safe |= square_bb(to);
            }
            f.attack = safe;
            f.move = quiet & safe;
            for (bool kingSide : {true, false})
                if (castle_now(b, us, kingSide)) f.move |= square_bb(sq + (kingSide ? 2 : -2));
        } else {
            f.move = quiet & evade[us];
            f.attack = att & evade[us];
            if (pawnEp) {
                // 빈 대각선 공격은 통상적인 통제 의미로 남기지만, 실제 앙파상 칸은
                // 폰 두 개가 없어지는 특수한 합법성까지 확인한다.
                f.attack &= ~square_bb(ep);
                Board x = b;
                x.remove(sq);
                x.remove(ep - pawn_push(us));
                x.remove(ep);
                x.put(us, PAWN, ep);
                if (!x.attackers(them, king[us], x.occ())) f.attack |= square_bb(ep);
            }
        }
    }
    out.board = b;
    for (Color c : {WHITE, BLACK}) { out.pinned[c] = pin[c]; out.evade[c] = evade[c]; }
    out.valid = true;
}

// 증분 캐시는 임의의 보드 이동(탐색의 되돌리기나 앙파상·승격 포함)에서도 안전하다.
// 학습 배치에는 cache=nullptr를 쓰면 완전히 독립적으로 특징을 계산한다.
inline void extract_cached(const Board& b, Features& f, int kind, uint32_t infos,
                           bool mirror, FeatureCache& c) {
    infos &= FEATURE_MASK;
    mirror = mirror && !b.castling;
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
        for (Color c : {WHITE, BLACK})
            for (int q = 0; q < 2; ++q)
                if (b.castling & Position::castling_right(c, q == 0)) add(TOK_CASTLE, int(c) * 2 + q);
    };
    auto ep = [&]() {
        if (b.ep != SQ_NONE) add(TOK_EP, file_of(b.ep) ^ (mirror ? 7 : 0));
    };
    f.rule50 = float(std::min(b.rule50, 100)) / 100.0f;
    auto state = [&]() {
        add(TOK_STATE, b.stm == WHITE ? SF_WHITE_TURN : SF_BLACK_TURN);
        add(TOK_STATE, SF_RULE50);
        if (b.repeated) add(TOK_STATE, SF_REPEATED);
        if (b.threefold) add(TOK_STATE, SF_THREEFOLD);
        const Bitboard ch = b.attackers(~b.stm, lsb(b.pcs(b.stm, KING)), b.occ());
        if (ch) add(TOK_STATE, SF_IN_CHECK);
        if (more_than_one(ch)) add(TOK_STATE, SF_DOUBLE_CHECK);
    };
    open(1); castle(); ep(); state();
    refresh_features(b, c);
    uint8_t planes[64][6] = {};  // 각 칸, 색·정보의 기물 종류 비트
    // 파일 반전시에도 토큰을 동일한 좌표 순서로 정렬한다.
    Bitboard occupied = b.occ();
    if (mirror) {
        occupied = ((occupied & 0x5555555555555555ULL) << 1) | ((occupied >> 1) & 0x5555555555555555ULL);
        occupied = ((occupied & 0x3333333333333333ULL) << 2) | ((occupied >> 2) & 0x3333333333333333ULL);
        occupied = ((occupied & 0x0f0f0f0f0f0f0f0fULL) << 4) | ((occupied >> 4) & 0x0f0f0f0f0f0f0f0fULL);
    }
    while (occupied) {
        const Square s = Square(int(pop_lsb(occupied)) ^ (mirror ? 7 : 0));
        const FeaturePiece& p = c.pieces[int(s)];
        const PieceType pt = type_of(p.pc);
        const Color color = color_of(p.pc);
        const Bitboard x[3] = {square_bb(s), p.move, p.attack};
        if (kind == TK_PIECE) {
            open(2, int(pt) + 8 * int(color), s);
            for (int i = 0; i < 3; ++i)
                for (Bitboard bits = x[i]; bits;)
                    add(int(color) * INFO_NB + i, feat_index(pt, pop_lsb(bits), color, mirror));
        } else {
            for (int i = 0; i < 3; ++i)
                for (Bitboard bits = x[i]; bits;)
                    planes[int(pop_lsb(bits))][int(color) * 3 + i] |= uint8_t(1u << (int(pt) - 1));
        }
    }
    if (kind == TK_SQUARE) {
        for (int q = 0; q < 64; ++q) {
            const Square s = Square(q ^ (mirror ? 7 : 0));
            const Piece pc = c.pieces[int(s)].pc;
            open(2 + q, pc ? int(type_of(pc)) + 8 * int(color_of(pc)) : 0, s);
            for (int t = 0; t < 6; ++t)
                for (Bitboard bits = planes[int(s)][t]; bits;) add(t, int(pop_lsb(bits)));
        }
    }
    f.start[f.slots] = uint16_t(f.n);
}

inline void extract(const Board& b, Features& f, int kind = TK_PIECE, uint32_t infos = FEATURE_MASK,
                    bool mirror = false, FeatureCache* cache = nullptr) {
    if (cache) extract_cached(b, f, kind, infos, mirror, *cache);
    else {
        FeatureCache local;
        extract_cached(b, f, kind, infos, mirror, local);
    }
}

inline const char* const PIECE_NAME[PIECE_TYPE_NB] = {"빈 칸", "폰", "나이트", "비숍", "룩", "퀸", "킹"};
inline std::string sq_name(int s) { return std::string(1, char('a' + (s & 7))) + char('1' + (s >> 3)); }

// 특징 이름 (해석 출력용): "백 룩 a1 이동 칸 a7". slot: 그 특징이 든 슬롯
inline std::string feat_name(const Features& f, int kind, int slot, int k, Color persp) {
    const int t = f.info[k], i = f.idx[k];
    if (t < TOK_CASTLE) {
        const std::string side = t < INFO_NB ? "백 " : "흑 ";
        const char* info = INFO_NAME[t % INFO_NB];
        const bool bySquare = kind == TK_SQUARE;
        const int s = bySquare ? f.square[slot] : (i & 63);
        (void)persp;
        const std::string pn = PIECE_NAME[(bySquare ? i : i / 64) + 1];
        const bool own = kind == TK_PIECE && t % INFO_NB != I_PIECE;
        return side + pn + (own ? " " + sq_name(f.square[slot]) : "") + " " + info + " " + sq_name(s);
    }
    if (t == TOK_CASTLE)
        return std::string(i < 2 ? "백 " : "흑 ") + ((i & 1) ? "퀸" : "킹") + "사이드 캐슬링 권리";
    if (t == TOK_EP) return std::string("앙파상 ") + char('a' + i) + "파일";
    static const char* sn[] = {"백 차례", "흑 차례", "50수 카운터", "반복된 포지션", "체크 중", "더블 체크", "3회 동형"};
    return sn[i];
}

}  // namespace dolus::zero
