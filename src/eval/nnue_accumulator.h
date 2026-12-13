// ======================================================================
// Dolus 3.0 — src/eval/nnue_accumulator.h
// ======================================================================
// 책임: Accumulator와 증분/지연 갱신, 캐시 ("이전 정보 재활용").
//
// 포함할 내용:
//   - struct Network (양자화 가중치 배치, 망 타입 H128·H256; 로드/저장/순전파는 eval/nnue.h), with_hidden(타입별 커널 호출)
//   - struct alignas(64) Accumulator { int16_t v[2][HIDDEN]; bool computed[2]; }
//   - class AccumulatorStack { Accumulator acc[MAX_PLY+1]; push(DirtyPieces), pop(), ensure_computed(pos) (마지막 계산 조상부터 지연 갱신) }
//   - class RootCache { 마지막 전체 계산 accumulator + 비트보드 보관, 새 루트를 차이만 반영해 생성 }
//   - refresh(pos, Color) (처음부터 계산)
//
// 사용처: eval/nnue.h, search/search.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdlib>
#include <memory>
#include <type_traits>

#include "nnue_arch.h"
#include "nnue_features.h"
#include "../core/position.h"
#include "../util/simd.h"

namespace dolus::eval {


// 양자화된 망 가중치. 은닉 크기는 H128·H256 두 타입(hidden)이고, FT 가중치는 특징별 행(H칸)으로 빈틈없이 연속 배치한다.
// 배열은 최대 크기(HIDDEN)로 잡고 앞부분만 쓴다. 로드/저장/순전파는 eval/nnue.h. 엔진 전체가 읽기 전용으로 공유한다.
struct alignas(64) Network {
    alignas(64) int16_t ftW[INPUTS * HIDDEN];
    alignas(64) int16_t ftB[HIDDEN];
    // 출력층: outW[i], [0,H) 차례 쪽 관점, [H,2H) 상대 관점. 단위 QB
    alignas(64) int16_t outW[2 * HIDDEN];
    int32_t outB = 0;        // 단위 QA·QB
    int hidden = HIDDEN;     // 망 타입: HIDDEN_SMALL(128) 또는 HIDDEN(256)
    uint32_t scale = SCALE;  // 파일 헤더의 SCALE
    bool dotFits32 = true;   // Σ QA²·|w| 가 int32 에 들어가면 SIMD int32 경로 (로드 시 계산)

    template <int H>
    const int16_t* row(int feature) const { return ftW + size_t(feature) * H; }
    const int16_t* row(int feature) const { return ftW + size_t(feature) * hidden; }
    void update_bounds() {
        const int64_t lim = 2147483647LL;
        int64_t a = 0, c = 0;
        for (int i = 0; i < hidden; ++i) {
            a += std::abs(int(outW[i]));
            c += std::abs(int(outW[hidden + i]));
        }
        dotFits32 = a * QA * QA <= lim && c * QA * QA <= lim;
    }
};

// 망 타입별 계산 커널 호출: f(std::integral_constant<int, H>) 를 H128·H256 중 하나로 부른다
template <class F>
inline decltype(auto) with_hidden(const Network& net, F&& f) {
    if (net.hidden == HIDDEN_SMALL) return f(std::integral_constant<int, HIDDEN_SMALL>{});
    return f(std::integral_constant<int, HIDDEN>{});
}

struct alignas(64) Accumulator {
    alignas(64) int16_t v[COLOR_NB][HIDDEN];
    bool computed[COLOR_NB] = {false, false};
    const StateInfo* st = nullptr;  // 이 accumulator 가 나타내는 포지션의 상태 (부모와의 차이를 읽는다)
    Key key = 0;                    // 같은 주소의 StateInfo 재사용을 구분하기 위한 포지션 키
};

// 처음부터 계산: bias + 활성 특징 행의 합
template <int H>
inline void refresh_t(const Network& net, const Position& pos, Color persp, Accumulator& acc) {
    int idx[MAX_ACTIVE];
    const int n = active_features(pos, persp, idx);
    int16_t* out = acc.v[persp];
    util::vec_copy_i16(out, net.ftB, H);
    for (int i = 0; i < n; ++i) util::vec_add_i16(out, net.row<H>(idx[i]), H);
    acc.computed[persp] = true;
}
inline void refresh(const Network& net, const Position& pos, Color persp, Accumulator& acc) {
    with_hidden(net, [&](auto h) { refresh_t<decltype(h)::value>(net, pos, persp, acc); });
}

// 부모(sp) → 자식(sc) 사이에서 켜지고 꺼진 특징 목록. 반환 false 면 차이를 알 수 없음(재계산 필요).
struct FeatureDelta {
    int add[8], sub[8];
    int na = 0, ns = 0;
};
inline bool feature_delta(const StateInfo* sp, const StateInfo* sc, Color persp, FeatureDelta& d) {
    d.na = d.ns = 0;
    const DirtyPieces& dp = sc->dirty;
    for (int i = 0; i < dp.n; ++i) {
        if (dp.from[i] != SQ_NONE) d.sub[d.ns++] = psq_index(persp, dp.pc[i], dp.from[i]);
        if (dp.to[i] != SQ_NONE) d.add[d.na++] = psq_index(persp, dp.pc[i], dp.to[i]);
    }
    const int cp = castling_bits(persp, sp->castling), cc = castling_bits(persp, sc->castling);
    if (cp != cc)
        for (int k = 0; k < CASTLING_FEATURES; ++k) {
            const int bit = 1 << k;
            if ((cp & bit) && !(cc & bit)) d.sub[d.ns++] = castling_index(persp, k);
            if (!(cp & bit) && (cc & bit)) d.add[d.na++] = castling_index(persp, k);
        }
    if (sp->epSquare != sc->epSquare) {
        if (sp->epSquare != SQ_NONE) d.sub[d.ns++] = ep_index(persp, file_of(sp->epSquare));
        if (sc->epSquare != SQ_NONE) d.add[d.na++] = ep_index(persp, file_of(sc->epSquare));
    }
    return true;
}

template <int H>
inline void apply_delta(const Network& net, const int16_t* src, int16_t* dst, const FeatureDelta& d) {
    if (d.na == 1 && d.ns == 1) {
        util::vec_add_sub_i16(dst, src, net.row<H>(d.add[0]), net.row<H>(d.sub[0]), H);
        return;
    }
    util::vec_copy_i16(dst, src, H);
    for (int i = 0; i < d.na; ++i) util::vec_add_i16(dst, net.row<H>(d.add[i]), H);
    for (int i = 0; i < d.ns; ++i) util::vec_sub_i16(dst, net.row<H>(d.sub[i]), H);
}

// 루트 캐시: 마지막으로 계산한 전체 포지션의 accumulator 와 기물 배치를 보관한다.
// 새 루트는 기물 비트보드 차이(+캐슬링/앙파상 차이)만 반영해 만든다.
class RootCache {
public:
    // pos 의 양 관점 accumulator 를 out 에 만든다. 반환: 증분으로 만들었으면 true
    template <int H>
    bool build_t(const Network& net, const Position& pos, Accumulator& out) {
        Bitboard bb[PIECE_NB] = {};
        for (Color c : {WHITE, BLACK})
            for (int pt = PAWN; pt <= KING; ++pt) bb[make_piece(c, PieceType(pt))] = pos.pieces(c, PieceType(pt));
        bool incremental = false;
        if (valid_ && net_ == &net) {
            int changes = 0;
            for (int pc = 0; pc < PIECE_NB; ++pc) changes += popcount(bb[pc] ^ bb_[pc]);
            changes += popcount(unsigned(castling_ ^ pos.castling_rights()));
            changes += (ep_ != pos.ep_square()) * 2;
            // 차이가 전체 재계산 비용(활성 특징 수)보다 작을 때만 증분
            incremental = changes < popcount(pos.pieces());
        }
        for (Color persp : {WHITE, BLACK}) {
            if (!incremental) {
                refresh_t<H>(net, pos, persp, acc_);
                continue;
            }
            int16_t* v = acc_.v[persp];
            for (int pc = 0; pc < PIECE_NB; ++pc) {
                if (type_of(Piece(pc)) < PAWN || type_of(Piece(pc)) > KING) continue;
                Bitboard rem = bb_[pc] & ~bb[pc], add = bb[pc] & ~bb_[pc];
                while (rem) util::vec_sub_i16(v, net.row<H>(psq_index(persp, Piece(pc), pop_lsb(rem))), H);
                while (add) util::vec_add_i16(v, net.row<H>(psq_index(persp, Piece(pc), pop_lsb(add))), H);
            }
            const int cp = castling_bits(persp, castling_), cc = castling_bits(persp, pos.castling_rights());
            for (int k = 0; k < CASTLING_FEATURES; ++k) {
                const int bit = 1 << k;
                if ((cp & bit) && !(cc & bit)) util::vec_sub_i16(v, net.row<H>(castling_index(persp, k)), H);
                if (!(cp & bit) && (cc & bit)) util::vec_add_i16(v, net.row<H>(castling_index(persp, k)), H);
            }
            if (ep_ != pos.ep_square()) {
                if (ep_ != SQ_NONE) util::vec_sub_i16(v, net.row<H>(ep_index(persp, file_of(ep_))), H);
                if (pos.ep_square() != SQ_NONE)
                    util::vec_add_i16(v, net.row<H>(ep_index(persp, file_of(pos.ep_square()))), H);
            }
        }
        for (int pc = 0; pc < PIECE_NB; ++pc) bb_[pc] = bb[pc];
        castling_ = pos.castling_rights();
        ep_ = pos.ep_square();
        net_ = &net;
        valid_ = true;
        if (incremental) ++hits_;
        else ++misses_;
        for (Color c : {WHITE, BLACK}) util::vec_copy_i16(out.v[c], acc_.v[c], H);
        out.computed[WHITE] = out.computed[BLACK] = true;
        return incremental;
    }

    bool build(const Network& net, const Position& pos, Accumulator& out) {
        return with_hidden(net, [&](auto h) { return build_t<decltype(h)::value>(net, pos, out); });
    }
    void clear() { valid_ = false; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    Accumulator acc_;
    Bitboard bb_[PIECE_NB] = {};
    int castling_ = 0;
    Square ep_ = SQ_NONE;
    const Network* net_ = nullptr;
    bool valid_ = false;
    uint64_t hits_ = 0, misses_ = 0;
};

// 탐색 쓰레드별 accumulator 스택. 인덱스 0 이 루트.
//   - reset(): 루트를 루트 캐시로 만든다 (탐색 시작 시)
//   - push(): do_move/do_null_move 직후. 상태 포인터만 기록하고 "미계산" 표시 (비용 0)
//   - pop(): undo 직후
//   - top(): 평가 시점에 마지막으로 계산된 조상부터 지연 갱신해 현재 accumulator 를 돌려준다
class AccumulatorStack {
public:
    AccumulatorStack() : acc_(new Accumulator[MAX_PLY + 4]) {}

    void reset(const Network& net, const Position& pos, RootCache* cache) {
        idx_ = 0;
        Accumulator& a = acc_[0];
        if (cache) cache->build(net, pos, a);
        else {
            refresh(net, pos, WHITE, a);
            refresh(net, pos, BLACK, a);
        }
        a.st = pos.state();
        a.key = pos.key();
        net_ = &net;
    }
    void push(const Position& pos) {
        Accumulator& a = acc_[++idx_];
        a.computed[WHITE] = a.computed[BLACK] = false;
        a.st = pos.state();
        a.key = pos.key();
    }
    void pop() { --idx_; }
    int size() const { return idx_ + 1; }

    // 스택 최상단이 pos 와 같은 상태를 가리키는가 (아니면 평가 전에 reset 필요)
    bool in_sync(const Network& net, const Position& pos) const {
        return net_ == &net && idx_ >= 0 && acc_[idx_].st == pos.state() && acc_[idx_].key == pos.key();
    }

    // 현재(최상단) accumulator 를 계산해 돌려준다
    template <int H>
    const Accumulator& top_t(const Network& net, const Position& pos) {
        Accumulator& cur = acc_[idx_];
        for (Color persp : {WHITE, BLACK}) {
            if (cur.computed[persp]) continue;
            // 계산된 조상 찾기 + 경로상 변경 수 추정
            int j = idx_, cost = 0;
            while (j > 0 && !acc_[j].computed[persp]) {
                cost += acc_[j].st->dirty.n + 1;
                --j;
            }
            if (!acc_[j].computed[persp] || cost > popcount(pos.pieces())) {
                // 갱신 경로가 전체 재계산보다 비싸면 최상단만 처음부터 계산
                refresh_t<H>(net, pos, persp, cur);
                ++refreshes_;
                continue;
            }
            FeatureDelta d;
            for (int k = j + 1; k <= idx_; ++k) {
                feature_delta(acc_[k - 1].st, acc_[k].st, persp, d);
                apply_delta<H>(net, acc_[k - 1].v[persp], acc_[k].v[persp], d);
                acc_[k].computed[persp] = true;
                ++updates_;
            }
        }
        return cur;
    }

    const Accumulator& top(const Network& net, const Position& pos) {
        return with_hidden(net, [&](auto h) -> const Accumulator& { return top_t<decltype(h)::value>(net, pos); });
    }

    uint64_t updates() const { return updates_; }
    uint64_t refreshes() const { return refreshes_; }

private:
    std::unique_ptr<Accumulator[]> acc_;
    int idx_ = -1;
    const Network* net_ = nullptr;
    uint64_t updates_ = 0, refreshes_ = 0;
};

}  // namespace dolus::eval
