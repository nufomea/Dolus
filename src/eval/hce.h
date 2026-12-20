// ======================================================================
// Dolus 3 — src/eval/hce.h
// ======================================================================
// 책임: 수작업 평가. 반환값은 차례 기준 centipawn. 전술 항목과 순환 항목은 제외.
//
// 포함할 내용:
//   - struct EvalInfo (공격 맵, 2중 공격, 킹 존, phase 등 1회 계산 후 재사용)
//   - 카테고리별 함수: king_safety, initiative, mobility, harmony, infiltration, center_control(+space), weakness, material(동적), pawn_structure
//   - Value evaluate_hce(const Position&, PawnCache&) → 차례 기준 cp (분해표는 표시용으로 백/흑/백−흑)
//   - struct HceBreakdown { Value white[CAT_NB], black[CAT_NB], total[CAT_NB]; } evaluate_breakdown(...)
//   - int game_phase(const Position&)
//
// 사용처: eval/evaluate.h, train/selfplay.h(정답값 계산 전용), HCE 모드 엔진, cli(eval 명령)
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "../core/position.h"
#include "hce_weights.h"
#include "pawn_cache.h"

namespace dolus::eval {

using namespace core;

struct HceBreakdown {
    Value white[CAT_NB] = {};  // 배수 적용 + tapered
    Value black[CAT_NB] = {};
    Value total[CAT_NB] = {};  // 백 − 흑
    Value exchange = 0;        // 교환 성향 항 (백 기준, 꺼져 있으면 0)
    Value sum = 0;             // 최종 평가 (표시용, 백 기준)
    int phase = 0;             // 0(엔드게임) ~ 24(중반)
};

namespace hce_detail {

constexpr Bitboard Center4 = (FileBBB << 2 | FileBBB << 3) & (Rank4BB | Rank5BB);  // d4 e4 d5 e5
constexpr Bitboard CenterFiles = (FileABB << 2) | (FileABB << 3) | (FileABB << 4) | (FileABB << 5);  // c~f
constexpr Bitboard Extended = CenterFiles & (Rank3BB | Rank4BB | Rank5BB | Rank6BB) & ~Center4;

inline int mobility_value(int span, int n, int maxMoves) {
    return int(std::lround(span * (std::sqrt(double(n) / maxMoves) - 0.5)));
}

inline Bitboard distance2_mask(Square s) {
    Bitboard b = 0;
    for (Square t = SQ_A1; t <= SQ_H8; ++t)
        if (t != s && distance(s, t) <= 2) b |= square_bb(t);
    return b;
}

struct Tables {
    Bitboard near2[SQUARE_NB];
    bool ready = false;
    void init() {
        if (ready) return;
        for (Square s = SQ_A1; s <= SQ_H8; ++s) near2[s] = distance2_mask(s);
        ready = true;
    }
};
inline Tables tables;

struct EvalInfo {
    Bitboard attackedBy[COLOR_NB][PIECE_TYPE_NB] = {};  // [c][0] = 전체
    Bitboard attackedBy2[COLOR_NB] = {};
    Bitboard mobilityArea[COLOR_NB] = {};
    Bitboard kingRing[COLOR_NB] = {};
    int kingAttackersCount[COLOR_NB] = {};  // c 킹 링을 공격하는 상대 기물 수
    int kingAttackUnits[COLOR_NB] = {};
    int safeChecks[COLOR_NB] = {};          // c 가 상대 킹에 줄 수 있는 안전한 체크 칸 수
    Bitboard pieceAttacks[SQUARE_NB] = {};
    int mobility[SQUARE_NB] = {};
    PawnEntry* pe = nullptr;
};

inline Score piece_material(const HceWeights& w, PieceType pt) {
    switch (pt) {
    case PAWN: return w.pawn;
    case KNIGHT: return w.knight;
    case BISHOP: return w.bishop;
    case ROOK: return w.rook;
    case QUEEN: return w.queen;
    default: return {};
    }
}

inline Score pct(Value v, int percent) { return Score(v * percent / 100, v * percent / 100); }

// ---------------------------------------------------------------- 폰 구조 (캐시 대상)
template <Color Us>
inline void pawn_terms(const Position& pos, const HceWeights& w, PawnEntry& e) {
    constexpr Color Them = ~Us;
    constexpr int Up = Us == WHITE ? NORTH : SOUTH;
    const Bitboard ourPawns = pos.pieces(Us, PAWN), theirPawns = pos.pieces(Them, PAWN);
    Score s;
    e.pawnAttacks[Us] = pawn_attacks_bb<Us>(ourPawns);
    e.passed[Us] = e.weak[Us] = e.supported[Us] = e.pawnAttacksSpan[Us] = 0;

    for (Bitboard b = ourPawns; b;) {
        const Square sq = pop_lsb(b);
        const int f = file_of(sq);
        const int rr = relative_rank(Us, sq);
        e.pawnAttacksSpan[Us] |= pawn_attack_span(Us, sq);

        const Bitboard neighbours = ourPawns & adjacent_files_bb(f);
        const bool supported = PawnAttacks[Them][sq] & ourPawns;
        const bool doubled = forward_file_bb(Us, sq) & ourPawns;
        const bool isolated = !neighbours;
        // 뒤쳐진 폰: 이웃 폰이 모두 앞에 있고, 전진 칸이 상대 폰에게 공격받음
        const bool backward = !isolated && !(neighbours & ~forward_ranks_bb(Us, sq))
                            && (pawn_attacks_bb<Them>(theirPawns) & square_bb(sq + Up));
        const bool passed = !(passed_pawn_span(Us, sq) & theirPawns) && !doubled;

        if (doubled) s -= w.doubled;
        if (isolated) s -= w.isolated;
        if (backward) s -= w.backward;
        if (supported) {
            s += w.chain;
            e.supported[Us] |= square_bb(sq);
        }
        if (isolated || backward) e.weak[Us] |= square_bb(sq);
        if (passed) {
            e.passed[Us] |= square_bb(sq);
            int mg = w.passedMg[rr], eg = w.passedEg[rr];
            // 연결된 통과 폰: 인접 파일에 같은 랭크 또는 한 랭크 뒤의 아군 폰
            const Bitboard rankAndBehind = rank_bb(rank_of(sq)) | rank_bb(rank_of(sq - Up));
            int bonusPct = 0;
            if (neighbours & rankAndBehind) bonusPct += w.passedConnectedPct;
            if (supported) bonusPct += w.passedProtectedPct;
            s += Score(mg + mg * bonusPct / 100, eg + eg * bonusPct / 100);
        }
    }
    e.score[Us] = s;
}

inline PawnEntry* probe_pawns(const Position& pos, const HceWeights& w, PawnCache& cache) {
    PawnEntry* e = cache.slot(pos.pawn_key());
    if (e->valid && e->key == pos.pawn_key()) return e;
    e->key = pos.pawn_key();
    pawn_terms<WHITE>(pos, w, *e);
    pawn_terms<BLACK>(pos, w, *e);
    e->valid = true;
    return e;
}

// ---------------------------------------------------------------- 공격 맵
template <Color Us>
inline void init_attacks(const Position& pos, EvalInfo& ei) {
    constexpr Color Them = ~Us;
    const Square ksq = pos.king_square(Us);
    const Bitboard pawns = pos.pieces(Us, PAWN);
    const Bitboard dblPawn = Us == WHITE ? (shift<NORTH_WEST>(pawns) & shift<NORTH_EAST>(pawns))
                                         : (shift<SOUTH_WEST>(pawns) & shift<SOUTH_EAST>(pawns));
    ei.attackedBy[Us][PAWN] = ei.pe->pawnAttacks[Us];
    ei.attackedBy[Us][KING] = PseudoAttacks[KING][ksq];
    ei.attackedBy[Us][ALL_PIECES] = ei.attackedBy[Us][PAWN] | ei.attackedBy[Us][KING];
    ei.attackedBy2[Us] = dblPawn | (ei.attackedBy[Us][PAWN] & ei.attackedBy[Us][KING]);
    ei.kingRing[Us] = PseudoAttacks[KING][ksq] | square_bb(ksq);
    ei.mobilityArea[Us] = ~pos.pieces(Us) & ~ei.pe->pawnAttacks[Them];
}

template <Color Us, PieceType Pt>
inline void piece_attacks(const Position& pos, const HceWeights& w, EvalInfo& ei) {
    constexpr Color Them = ~Us;
    const Square ksq = pos.king_square(Us);
    const int unit = Pt == KNIGHT ? w.attackUnitN : Pt == BISHOP ? w.attackUnitB : Pt == ROOK ? w.attackUnitR : w.attackUnitQ;
    for (Bitboard bb = pos.pieces(Us, Pt); bb;) {
        const Square s = pop_lsb(bb);
        Bitboard b = attacks_bb<Pt>(s, pos.pieces());
        if (pos.blockers_for_king(Us) & square_bb(s))
            b &= line_bb(ksq, s);  // 핀된 기물은 핀 선 위로만
        ei.pieceAttacks[s] = b;
        ei.attackedBy2[Us] |= ei.attackedBy[Us][ALL_PIECES] & b;
        ei.attackedBy[Us][ALL_PIECES] |= b;
        ei.attackedBy[Us][Pt] |= b;
        ei.mobility[s] = popcount(b & ei.mobilityArea[Us]);
        if (b & ei.kingRing[Them]) {
            ++ei.kingAttackersCount[Them];
            ei.kingAttackUnits[Them] += unit;
        }
    }
}

// ---------------------------------------------------------------- 8. 기물 점수
template <Color Us>
inline Score material(const Position& pos, const HceWeights& w) {
    const int ownPawns = pos.count(Us, PAWN);
    const int centerPawns = popcount(pos.pieces(PAWN) & CenterFiles);
    const int open = std::max(0, 8 - centerPawns);
    const int blocked = popcount(shift<NORTH>(pos.pieces(WHITE, PAWN)) & pos.pieces(BLACK, PAWN));
    const int extraPawns = std::max(0, ownPawns - 5);
    Score s = w.pawn * ownPawns;
    s += (w.knight + w.knightClosedPerPawn * extraPawns + w.knightBlockedPair * blocked) * pos.count(Us, KNIGHT);
    s += (w.bishop + w.bishopOpenPerPawn * open + w.bishopBlockedPair * blocked) * pos.count(Us, BISHOP);
    s += (w.rook + w.rookOpenPerPawn * open + w.rookPawnAdj * extraPawns) * pos.count(Us, ROOK);
    s += w.queen * pos.count(Us, QUEEN);
    return s;
}

// ---------------------------------------------------------------- 1. 킹 안전
template <Color Us>
inline Score king_safety(const Position& pos, const HceWeights& w, EvalInfo& ei) {
    constexpr Color Them = ~Us;
    constexpr int Up = Us == WHITE ? NORTH : SOUTH;
    const Square ksq = pos.king_square(Us);
    Score s;

    // 상대의 안전한 체크 칸 (우리가 지키지 않고 상대 기물이 없는 칸)
    const Bitboard safe = ~pos.pieces(Them) & ~ei.attackedBy[Us][ALL_PIECES];
    const Bitboard rookLines = attacks_bb<ROOK>(ksq, pos.pieces());
    const Bitboard bishopLines = attacks_bb<BISHOP>(ksq, pos.pieces());
    const Bitboard nChecks = PseudoAttacks[KNIGHT][ksq] & ei.attackedBy[Them][KNIGHT] & safe;
    const Bitboard bChecks = bishopLines & ei.attackedBy[Them][BISHOP] & safe;
    const Bitboard rChecks = rookLines & ei.attackedBy[Them][ROOK] & safe;
    const Bitboard qChecks = (rookLines | bishopLines) & ei.attackedBy[Them][QUEEN] & safe;
    ei.safeChecks[Them] = popcount(nChecks) + popcount(bChecks) + popcount(rChecks) + popcount(qChecks);
    if (nChecks) s -= w.safeCheckN;  // M4 비교용 (기본 0)
    if (bChecks) s -= w.safeCheckB;
    if (rChecks) s -= w.safeCheckR;
    if (qChecks) s -= w.safeCheckQ;

    // 킹 링 공격 (공격자 2개 이상일 때만, 비선형). 안전한 체크는 공격 단위로만 더해,
    // 실제 공격이 있을 때만 위험을 키운다 (체크 가능성만으로는 점수가 생기지 않음).
    if (ei.kingAttackersCount[Us] >= 2) {
        int u = ei.kingAttackUnits[Us];
        if (nChecks) u += w.checkUnitN;
        if (bChecks) u += w.checkUnitB;
        if (rChecks) u += w.checkUnitR;
        if (qChecks) u += w.checkUnitQ;
        const int p = std::min(w.kingAttackMax, w.kingAttackScale * u * u);
        s -= Score(p, p / 4);
    }

    // 도주로
    const int esc = popcount(PseudoAttacks[KING][ksq] & ~pos.pieces(Us) & ~ei.attackedBy[Them][ALL_PIECES]);
    if (esc == 0) s -= w.escape0;
    else if (esc == 1) s -= w.escape1;
    else if (esc == 2) s -= w.escape2;

    // 킹 주변 파일
    const int kf = file_of(ksq);
    for (int f = std::max(0, kf - 1); f <= std::min(7, kf + 1); ++f) {
        const Bitboard fb = file_bb(f);
        Score pen;
        if (!(pos.pieces(PAWN) & fb)) pen = w.kingOpenFile;
        else if (!(pos.pieces(Us, PAWN) & fb)) pen = w.kingSemiOpenFile;
        else continue;
        if (pos.pieces(Them, ROOK, QUEEN) & fb) pen = pen * 2;
        s -= pen;
    }

    // 약한 대각선: 폰이 막지 않는 긴 대각선 + 상대에게 그 색 비숍이나 퀸이 있음
    const Bitboard diag = attacks_bb<BISHOP>(ksq, pos.pieces(PAWN));
    if (popcount(diag) >= 4) {
        const Bitboard colorMask = (DarkSquares & square_bb(ksq)) ? DarkSquares : ~DarkSquares;
        if (pos.pieces(Them, QUEEN) || (pos.pieces(Them, BISHOP) & colorMask)) s -= w.weakDiagonal;
    }

    // 폰 방패와 폰 폭풍 (킹 파일 ±1)
    const Bitboard files = file_bb(kf) | adjacent_files_bb(kf);
    const Bitboard front1 = rank_bb(std::clamp(rank_of(ksq) + (Up > 0 ? 1 : -1), 0, 7));
    const Bitboard front2 = rank_bb(std::clamp(rank_of(ksq) + (Up > 0 ? 2 : -2), 0, 7));
    const Bitboard front3 = rank_bb(std::clamp(rank_of(ksq) + (Up > 0 ? 3 : -3), 0, 7));
    const Bitboard ahead = forward_ranks_bb(Us, ksq);
    s += w.shieldPawn * popcount(pos.pieces(Us, PAWN) & files & (front1 | front2) & ahead);
    const Bitboard storm = pos.pieces(Them, PAWN) & files & ahead;
    s -= w.storm1 * popcount(storm & front1);
    s -= w.storm2 * popcount(storm & front2);
    s -= w.storm3 * popcount(storm & front3);

    // mop-up: 재료가 앞설 때 상대 킹을 구석으로, 두 킹을 가깝게 (엔드게임 마무리)
    const int ourMat = pos.non_pawn_material(Us) + 100 * pos.count(Us, PAWN);
    const int theirMat = pos.non_pawn_material(Them) + 100 * pos.count(Them, PAWN);
    if (ourMat - theirMat >= w.mopThreshold) {
        const Square tk = pos.king_square(Them);
        const int cmd = std::max(3 - file_of(tk), file_of(tk) - 4) + std::max(3 - rank_of(tk), rank_of(tk) - 4);
        const int md = std::abs(file_of(ksq) - file_of(tk)) + std::abs(rank_of(ksq) - rank_of(tk));
        s += Score(w.mopCenter.mg * cmd + w.mopKings.mg * (14 - md), w.mopCenter.eg * cmd + w.mopKings.eg * (14 - md));
    }
    return s;
}

// ---------------------------------------------------------------- 2. 주도권
template <Color Us>
inline Score initiative(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    constexpr int Up = Us == WHITE ? NORTH : SOUTH;
    constexpr Bitboard TRank3 = Us == WHITE ? Rank3BB : Rank6BB;
    Score s;
    if (pos.side_to_move() == Us) s += w.tempo;
    s += w.safeCheckAvail * std::min(w.safeCheckCap, ei.safeChecks[Us]);  // M4 비교용 (기본 0)

    const Bitboard theirPieces = pos.pieces(Them) & ~pos.pieces(Them, PAWN, KING);
    s += w.threatPawnOnPiece * popcount(ei.attackedBy[Us][PAWN] & theirPieces);
    s += w.threatMinorOnMajor * popcount((ei.attackedBy[Us][KNIGHT] | ei.attackedBy[Us][BISHOP]) & pos.pieces(Them, ROOK, QUEEN));
    s += w.threatRookOnQueen * popcount(ei.attackedBy[Us][ROOK] & pos.pieces(Them, QUEEN));

    // 안전한 폰 전진으로 기물 위협을 만들 수 있는 수
    Bitboard push = shift<Up>(pos.pieces(Us, PAWN)) & ~pos.pieces();
    push |= shift<Up>(push & TRank3) & ~pos.pieces();
    push &= ~ei.attackedBy[Them][PAWN] & (ei.attackedBy[Us][ALL_PIECES] | ~ei.attackedBy[Them][ALL_PIECES]);
    s += w.pawnPushThreat * popcount(pawn_attacks_bb<Us>(push) & theirPieces);
    return s;
}

// ---------------------------------------------------------------- 3. 기동성
template <Color Us>
inline Score mobility(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    Score s;
    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
        const Score span = pt == KNIGHT ? w.mobSpanN : pt == BISHOP ? w.mobSpanB : pt == ROOK ? w.mobSpanR : w.mobSpanQ;
        const int maxMoves = pt == KNIGHT ? 8 : pt == BISHOP ? 13 : pt == ROOK ? 14 : 27;
        for (Bitboard b = pos.pieces(Us, pt); b;) {
            const Square sq = pop_lsb(b);
            const int n = ei.mobility[sq];
            s += Score(mobility_value(span.mg, n, maxMoves), mobility_value(span.eg, n, maxMoves));
        }
        // 상대 기물 중 안전 이동 칸이 1개 이하(갇힘)
        for (Bitboard b = pos.pieces(Them, pt); b;)
            if (ei.mobility[pop_lsb(b)] <= 1) s += w.trappedEnemy;
    }

    // 핀으로 인한 제한
    const Bitboard ourPieces = pos.pieces(Us) & ~pos.pieces(Us, KING);
    const Bitboard absPinned = pos.blockers_for_king(Us) & ourPieces;
    for (Bitboard b = absPinned; b;) {
        const Square sq = pop_lsb(b);
        s -= pct(PieceValue[type_of(pos.piece_on(sq))], w.pinAbsPct);
    }
    // 상대적 핀: 상대 슬라이더 → 우리 기물 → 더 비싼 우리 기물
    const Bitboard occ = pos.pieces();
    for (Bitboard sl = pos.pieces(Them, BISHOP, ROOK) | pos.pieces(Them, QUEEN); sl;) {
        const Square ss = pop_lsb(sl);
        const PieceType spt = type_of(pos.piece_on(ss));
        const Bitboard direct = attacks_bb(spt, ss, occ);
        for (Bitboard hit = direct & ourPieces & ~absPinned; hit;) {
            const Square ps = pop_lsb(hit);
            const Value pv = PieceValue[type_of(pos.piece_on(ps))];
            const Bitboard behind = attacks_bb(spt, ss, occ ^ square_bb(ps)) & ~direct & ourPieces & line_bb(ss, ps);
            bool rel = false;
            for (Bitboard bh = behind; bh;)
                rel |= PieceValue[type_of(pos.piece_on(pop_lsb(bh)))] > pv;
            if (rel) s -= pct(pv, w.pinRelPct);
        }
    }
    return s;
}

// ---------------------------------------------------------------- 4. 기물 조화
template <Color Us>
inline Score harmony(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    Score s;
    const Bitboard outpostRanks = Us == WHITE ? (Rank4BB | Rank5BB | Rank6BB) : (Rank5BB | Rank4BB | Rank3BB);
    const Bitboard outposts = outpostRanks & ei.attackedBy[Us][PAWN] & ~ei.pe->pawnAttacksSpan[Them];
    s += w.outpostKnight * popcount(pos.pieces(Us, KNIGHT) & outposts);
    s += w.outpostBishop * popcount(pos.pieces(Us, BISHOP) & outposts);

    const Bitboard bishops = pos.pieces(Us, BISHOP);
    if ((bishops & DarkSquares) && (bishops & ~DarkSquares)) s += w.bishopPair;

    int rookLinks = 0;
    for (Bitboard b = pos.pieces(Us, ROOK); b;) {
        const Square sq = pop_lsb(b);
        const Bitboard fb = file_bb(file_of(sq));
        if (!(pos.pieces(PAWN) & fb)) s += w.rookOpenFile;
        else if (!(pos.pieces(Us, PAWN) & fb)) s += w.rookSemiOpenFile;
        rookLinks += popcount(ei.pieceAttacks[sq] & pos.pieces(Us, ROOK));
    }
    s += w.rookBattery * (rookLinks / 2);

    int qb = 0;
    for (Bitboard b = pos.pieces(Us, QUEEN); b;) {
        const Square sq = pop_lsb(b);
        if (attacks_bb<ROOK>(sq, pos.pieces()) & pos.pieces(Us, ROOK)) ++qb;
        if (attacks_bb<BISHOP>(sq, pos.pieces()) & pos.pieces(Us, BISHOP)) ++qb;
    }
    s += w.queenBattery * std::min(qb, 2);

    // 과부하: 공격받는 아군 기물 2개 이상의 유일한 방어자
    int soleDefender[SQUARE_NB] = {};
    for (Bitboard b = pos.pieces(Us) & ~pos.pieces(Us, KING) & ei.attackedBy[Them][ALL_PIECES]; b;) {
        const Square sq = pop_lsb(b);
        const Bitboard def = pos.attackers_to(sq) & pos.pieces(Us);
        if (def && !more_than_one(def)) ++soleDefender[lsb(def)];
    }
    for (int i = 0; i < SQUARE_NB; ++i)
        if (soleDefender[i] >= 2) s -= w.overload;

    // 협공: 상대 기물을 2개 이상이 공격하고 방어 수보다 많음
    int coord = 0;
    for (Bitboard b = pos.pieces(Them) & ~pos.pieces(Them, KING) & ei.attackedBy2[Us]; b;) {
        const Square sq = pop_lsb(b);
        const Bitboard att = pos.attackers_to(sq);
        if (popcount(att & pos.pieces(Us)) > popcount(att & pos.pieces(Them))) ++coord;
    }
    s += w.coordinatedAttack * std::min(coord, w.coordinatedCap);
    return s;
}

// ---------------------------------------------------------------- 5. 기물 침투
template <Color Us>
inline Score infiltration(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    Score s;
    const Bitboard enemyMoves = (ei.attackedBy[Them][KNIGHT] | ei.attackedBy[Them][BISHOP]
                               | ei.attackedBy[Them][ROOK] | ei.attackedBy[Them][QUEEN]) & ~pos.pieces(Them);
    const Bitboard minorsThem = ei.attackedBy[Them][KNIGHT] | ei.attackedBy[Them][BISHOP];

    for (Bitboard b = pos.pieces(Us) & ~pos.pieces(Us, PAWN, KING); b;) {
        const Square sq = pop_lsb(b);
        const int rr = relative_rank(Us, sq);
        if (rr < RANK_5) continue;
        const PieceType pt = type_of(pos.piece_on(sq));
        const Bitboard att = ei.pieceAttacks[sq];
        const bool prot = ei.attackedBy[Us][ALL_PIECES] & square_bb(sq);
        const bool attacked = ei.attackedBy[Them][ALL_PIECES] & square_bb(sq);

        s += rr >= RANK_6 ? w.infilDeep : w.infilRank5;
        if (prot) s += w.infilProtected;
        const Bitboard backward = ~forward_ranks_bb(Us, sq) & ~rank_bb(rank_of(sq));
        if (att & backward & ~pos.pieces(Us) & ~ei.attackedBy[Them][ALL_PIECES]) s += w.infilRetreat;
        if (att & ei.pe->weak[Them]) s += w.infilAttacksWeak;
        if (att & ei.kingRing[Them]) s += w.infilNearKing;
        s += w.infilRestrict * std::min(w.infilRestrictCap, popcount(att & enemyMoves));
        if (!(ei.pe->pawnAttacksSpan[Them] & square_bb(sq))) s += w.infilSustainable;

        Bitboard cheaper = ei.attackedBy[Them][PAWN];
        if (pt >= ROOK) cheaper |= minorsThem;
        if (pt == QUEEN) cheaper |= ei.attackedBy[Them][ROOK];
        if ((cheaper & square_bb(sq)) || (attacked && !prot)) s -= w.infilThreatened;
    }
    return s;
}

// ---------------------------------------------------------------- 6. 중앙 제어
template <Color Us>
inline Score center(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    Score s;
    const Bitboard ourPawns = pos.pieces(Us, PAWN);
    const Bitboard ourPieces = pos.pieces(Us) & ~pos.pieces(Us, PAWN, KING);
    auto half = [](Score x) { return Score(x.mg / 2, x.eg / 2); };

    s += w.centerOccPawn * popcount(ourPawns & Center4) + half(w.centerOccPawn) * popcount(ourPawns & Extended);
    s += w.centerOccPiece * popcount(ourPieces & Center4) + half(w.centerOccPiece) * popcount(ourPieces & Extended);

    const Bitboard minors = ei.attackedBy[Us][KNIGHT] | ei.attackedBy[Us][BISHOP];
    auto attack = [&](Bitboard area) {
        return w.centerAttackPawn * popcount(ei.attackedBy[Us][PAWN] & area)
             + w.centerAttackMinor * popcount(minors & area)
             + w.centerAttackRook * popcount(ei.attackedBy[Us][ROOK] & area)
             + w.centerAttackQueen * popcount(ei.attackedBy[Us][QUEEN] & area);
    };
    s += attack(Center4) + half(attack(Extended));

    const Bitboard unsafe = (Center4 | Extended) & pos.pieces(Us) & ~pos.pieces(Us, KING)
                          & ei.attackedBy[Them][ALL_PIECES] & ~ei.attackedBy[Us][ALL_PIECES];
    s -= w.centerUnsafe * popcount(unsafe);

    // 공간: 상대 진영에서 우리가 더 많이 공격하는 칸
    const Bitboard enemyHalf = Us == WHITE ? (Rank5BB | Rank6BB | Rank7BB | Rank8BB) : (Rank4BB | Rank3BB | Rank2BB | Rank1BB);
    const Bitboard control = (ei.attackedBy[Us][ALL_PIECES] & ~ei.attackedBy[Them][ALL_PIECES])
                           | (ei.attackedBy2[Us] & ~ei.attackedBy2[Them]);
    s += Score(w.space.mg * popcount(control & enemyHalf), w.space.eg * popcount(control & enemyHalf));

    // 아군 폰 뒤의 안전한 칸 (c~f 파일, 상대 랭크 2~4)
    Bitboard behind = ourPawns;
    if (Us == WHITE) { behind |= behind >> 8; behind |= behind >> 16; behind |= behind >> 32; }
    else { behind |= behind << 8; behind |= behind << 16; behind |= behind << 32; }
    const Bitboard zone = CenterFiles & (Us == WHITE ? (Rank2BB | Rank3BB | Rank4BB) : (Rank7BB | Rank6BB | Rank5BB));
    s += w.spaceBehind * popcount(behind & ~ourPawns & zone & ~pos.pieces() & ~ei.attackedBy[Them][PAWN]);
    return s;
}

// ---------------------------------------------------------------- 7. 약점
template <Color Us>
inline Score weakness(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    Score s;
    for (Bitboard b = pos.pieces(Us) & ~pos.pieces(Us, KING); b;) {
        const Square sq = pop_lsb(b);
        const PieceType pt = type_of(pos.piece_on(sq));
        const bool attacked = ei.attackedBy[Them][ALL_PIECES] & square_bb(sq);
        const bool prot = ei.attackedBy[Us][ALL_PIECES] & square_bb(sq);
        if (attacked && !prot) s -= pct(PieceValue[pt], w.hangingPct);
        else if (!prot && pt != PAWN) s -= w.unprotected;
        if (prot && pt != PAWN) s += w.protectedBonus;
        if (pt != PAWN && !prot && !(tables.near2[sq] & pos.pieces(Us))) s -= w.isolatedPiece;
    }
    for (Bitboard mask : {DarkSquares, ~DarkSquares})
        if (!(pos.pieces(Us, BISHOP) & mask) && popcount(pos.pieces(Us, PAWN) & mask) <= 2 && (pos.pieces(Them, BISHOP) & mask))
            s -= w.weakColor;
    const Bitboard region = CenterFiles & (Us == WHITE ? (Rank3BB | Rank4BB) : (Rank6BB | Rank5BB));
    s -= w.hole * popcount(region & ~ei.pe->pawnAttacksSpan[Us]);
    return s;
}

// ---------------------------------------------------------------- 9. 폰 구조 (캐시 + 기물 의존 부분)
template <Color Us>
inline Score pawn_structure(const Position& pos, const HceWeights& w, const EvalInfo& ei) {
    constexpr Color Them = ~Us;
    constexpr int Up = Us == WHITE ? NORTH : SOUTH;
    Score s = ei.pe->score[Us];
    const Square ourK = pos.king_square(Us), theirK = pos.king_square(Them);
    for (Bitboard b = ei.pe->passed[Us]; b;) {
        const Square sq = pop_lsb(b);
        const int rr = relative_rank(Us, sq);
        const Square block = sq + Up;
        const Bitboard path = forward_file_bb(Us, sq);
        const bool free = !(path & pos.pieces());
        if (free) s += Score(w.passedMg[rr] * w.passedFreePct / 100, w.passedEg[rr] * w.passedFreePct / 100);
        if (rr >= RANK_4)
            s += Score(0, (distance(theirK, block) * w.passedKingTheir - distance(ourK, block) * w.passedKingOwn) * (rr - 2));
        // 사각형 규칙: 상대에게 폰 외 기물이 없고 상대 킹이 따라잡지 못함
        if (free && pos.non_pawn_material(Them) == 0) {
            const Square promo = make_square(file_of(sq), Us == WHITE ? RANK_8 : RANK_1);
            int pawnDist = std::min(5, distance(sq, promo));
            if (rr == RANK_2) --pawnDist;
            const int kingDist = std::min(5, distance(theirK, promo)) - (pos.side_to_move() == Them);
            if (kingDist > pawnDist) s += w.unstoppable;
        }
    }
    return s;
}

inline int taper(Score s, int phase) { return (s.mg * phase + s.eg * (24 - phase)) / 24; }

inline Score scaled(Score s, double mul) { return Score(int(std::lround(s.mg * mul)), int(std::lround(s.eg * mul))); }

}  // namespace hce_detail

// 교환 성향 스위치 기본값 (SPRT 로 검증해 정한다; 엔진 옵션 hce_exchange 의 기본값)
inline constexpr bool HceExchangeDefault = true;  // sprt2: +5.6 ± 6.4 Elo, H1

// 교환 성향 항 (백 기준 cp): clamp(D, ±cap) × (24 − phase)/24 × pct/100
inline Value exchange_term(const Position& pos, const HceWeights& w, int phase) {
    auto mat = [&](Color c) {
        return pos.non_pawn_material(c) + PieceValue[PAWN] * pos.count(c, PAWN);
    };
    const int d = std::clamp(int(mat(WHITE) - mat(BLACK)), -w.exchangeCap, w.exchangeCap);
    return Value(d * (24 - phase) * w.exchangePct / (24 * 100));
}

// 수작업 평가. 반환값은 차례 기준 centipawn. 내부 합산은 백−흑으로 한 뒤 마지막에 한 번 부호를 맞춘다.
// exchange: 교환 성향 항을 더할지 (엔진은 EvalContext::exchange 로 넘긴다)
inline Value evaluate_hce(const Position& pos, PawnCache& pawns, HceBreakdown* bd = nullptr,
                          const HceWeights& w = g_hceWeights, bool exchange = HceExchangeDefault) {
    using namespace hce_detail;
    tables.init();
    EvalInfo ei;
    ei.pe = probe_pawns(pos, w, pawns);
    init_attacks<WHITE>(pos, ei);
    init_attacks<BLACK>(pos, ei);
    piece_attacks<WHITE, KNIGHT>(pos, w, ei);
    piece_attacks<BLACK, KNIGHT>(pos, w, ei);
    piece_attacks<WHITE, BISHOP>(pos, w, ei);
    piece_attacks<BLACK, BISHOP>(pos, w, ei);
    piece_attacks<WHITE, ROOK>(pos, w, ei);
    piece_attacks<BLACK, ROOK>(pos, w, ei);
    piece_attacks<WHITE, QUEEN>(pos, w, ei);
    piece_attacks<BLACK, QUEEN>(pos, w, ei);

    Score cat[CAT_NB][COLOR_NB];
    // 킹 안전 먼저 (safeChecks 통계를 채운다)
    cat[CAT_KING_SAFETY][WHITE] = king_safety<WHITE>(pos, w, ei);
    cat[CAT_KING_SAFETY][BLACK] = king_safety<BLACK>(pos, w, ei);
    cat[CAT_INITIATIVE][WHITE] = initiative<WHITE>(pos, w, ei);
    cat[CAT_INITIATIVE][BLACK] = initiative<BLACK>(pos, w, ei);
    cat[CAT_MOBILITY][WHITE] = mobility<WHITE>(pos, w, ei);
    cat[CAT_MOBILITY][BLACK] = mobility<BLACK>(pos, w, ei);
    cat[CAT_HARMONY][WHITE] = harmony<WHITE>(pos, w, ei);
    cat[CAT_HARMONY][BLACK] = harmony<BLACK>(pos, w, ei);
    cat[CAT_INFILTRATION][WHITE] = infiltration<WHITE>(pos, w, ei);
    cat[CAT_INFILTRATION][BLACK] = infiltration<BLACK>(pos, w, ei);
    cat[CAT_CENTER][WHITE] = center<WHITE>(pos, w, ei);
    cat[CAT_CENTER][BLACK] = center<BLACK>(pos, w, ei);
    cat[CAT_WEAKNESS][WHITE] = weakness<WHITE>(pos, w, ei);
    cat[CAT_WEAKNESS][BLACK] = weakness<BLACK>(pos, w, ei);
    cat[CAT_MATERIAL][WHITE] = material<WHITE>(pos, w);
    cat[CAT_MATERIAL][BLACK] = material<BLACK>(pos, w);
    cat[CAT_PAWN_STRUCTURE][WHITE] = pawn_structure<WHITE>(pos, w, ei);
    cat[CAT_PAWN_STRUCTURE][BLACK] = pawn_structure<BLACK>(pos, w, ei);

    int phase = pos.count(WHITE, KNIGHT) + pos.count(BLACK, KNIGHT) + pos.count(WHITE, BISHOP) + pos.count(BLACK, BISHOP)
              + 2 * (pos.count(WHITE, ROOK) + pos.count(BLACK, ROOK)) + 4 * (pos.count(WHITE, QUEEN) + pos.count(BLACK, QUEEN));
    phase = std::min(phase, 24);

    Score total;
    for (int c = 0; c < CAT_NB; ++c) {
        const Score diff = scaled(cat[c][WHITE] - cat[c][BLACK], w.catMul[c]);
        total += diff;
        if (bd) {
            bd->white[c] = taper(scaled(cat[c][WHITE], w.catMul[c]), phase);
            bd->black[c] = taper(scaled(cat[c][BLACK], w.catMul[c]), phase);
            bd->total[c] = taper(diff, phase);
        }
    }
    Value v = taper(total, phase);
    const Value ex = exchange ? exchange_term(pos, w, phase) : 0;
    v += ex;
    v = std::clamp(v, Value(-MATE_IN_MAX_PLY + 1), Value(MATE_IN_MAX_PLY - 1));
    if (bd) {
        bd->exchange = ex;
        bd->sum = v;
        bd->phase = phase;
    }
    return pos.side_to_move() == WHITE ? v : -v;
}

}  // namespace dolus::eval
