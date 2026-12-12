// ======================================================================
// Dolus 3.0 — src/search/tt.h
// ======================================================================
// 책임: 트랜스포지션 테이블 (Lazy SMP 공유, 대국 간 유지).
//
// 포함할 내용:
//   - struct TTEntry { uint16_t key16, move; int16_t value, eval; uint8_t depth, genBound; } (10B)
//   - struct TTCluster { TTEntry e[3]; char pad[2]; } (32B)
//   - class TranspositionTable { resize(mb), clear(), new_search() (세대 증가), TTEntry* probe(key, bool& found), store(...), hashfull() }
//   - 교체: 같은 키 → 더 깊음/EXACT/다른 세대일 때, 아니면 depth - 8*age 최소 엔트리
//   - value_to_tt(v, ply) / value_from_tt(v, ply) (mate 보정)
//   - 색 반전 공유 없음
//
// 사용처: search/search.h, search/engine.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../core/types.h"

namespace dolus::search {

using namespace core;

constexpr int DEPTH_QS = 0;
constexpr int DEPTH_ENTRY_OFFSET = -8;  // depth8 = depth - offset, 0 이면 빈 엔트리

constexpr int GENERATION_BITS = 3;                       // 하위 3비트: PV(1) + bound(2)
constexpr int GENERATION_DELTA = 1 << GENERATION_BITS;   // 세대 1 증가 = 8
constexpr int GENERATION_CYCLE = 255 + GENERATION_DELTA;
constexpr int GENERATION_MASK = (0xFF << GENERATION_BITS) & 0xFF;

struct TTEntry {
    Move move() const { return Move(move16); }
    Value value() const { return value16; }
    Value eval() const { return eval16; }
    Depth depth() const { return Depth(depth8) + DEPTH_ENTRY_OFFSET; }
    bool is_pv() const { return genBound8 & 0x4; }
    Bound bound() const { return Bound(genBound8 & 0x3); }
    bool occupied() const { return depth8 != 0; }

    // 세대 차이 × 8
    uint8_t relative_age(uint8_t generation8) const {
        return uint8_t((GENERATION_CYCLE + generation8 - genBound8) & GENERATION_MASK);
    }

    void save(Key k, Value v, bool pv, Bound b, Depth d, Move m, Value ev, uint8_t generation8) {
        const uint16_t k16 = uint16_t(k);
        if (m || k16 != key16) move16 = m;
        if (b == BOUND_EXACT || k16 != key16 || d - DEPTH_ENTRY_OFFSET + 2 * pv > depth8 - 4 || relative_age(generation8)) {
            key16 = k16;
            value16 = int16_t(v);
            eval16 = int16_t(ev);
            depth8 = uint8_t(d - DEPTH_ENTRY_OFFSET);
            genBound8 = uint8_t(generation8 | (uint8_t(pv) << 2) | b);
        }
    }

    uint16_t key16;
    uint16_t move16;
    int16_t value16;
    int16_t eval16;
    uint8_t depth8;
    uint8_t genBound8;
};

struct TTCluster {
    TTEntry entry[3];
    char padding[2];
};
static_assert(sizeof(TTCluster) == 32, "TT 클러스터는 32바이트");

// 64x64 → 상위 64비트 (32비트 플랫폼에서도 동작)
inline uint64_t mul_hi64(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 u128;
    return uint64_t((u128(a) * u128(b)) >> 64);
#else
    const uint64_t aL = uint32_t(a), aH = a >> 32, bL = uint32_t(b), bH = b >> 32;
    const uint64_t c1 = (aL * bL) >> 32, c2 = aH * bL + c1, c3 = aL * bH + uint32_t(c2);
    return aH * bH + (c2 >> 32) + (c3 >> 32);
#endif
}

class TranspositionTable {
public:
    TranspositionTable() { resize(16); }

    void resize(size_t mb) {
        if (mb < 1) mb = 1;
        clusterCount_ = mb * 1024 * 1024 / sizeof(TTCluster);
        table_.assign(clusterCount_, TTCluster{});
        mb_ = mb;
        generation8_ = 0;
    }
    size_t size_mb() const { return mb_; }

    void clear() {
        std::memset(static_cast<void*>(table_.data()), 0, table_.size() * sizeof(TTCluster));
        generation8_ = 0;
    }

    void new_search() { generation8_ = uint8_t(generation8_ + GENERATION_DELTA); }
    uint8_t generation() const { return generation8_; }

    // 같은 키 엔트리가 있으면 found=true 와 그 엔트리, 없으면 교체할 엔트리
    TTEntry* probe(Key key, bool& found) {
        TTEntry* const tte = &table_[mul_hi64(key, clusterCount_)].entry[0];
        const uint16_t key16 = uint16_t(key);
        for (int i = 0; i < 3; ++i)
            if (tte[i].key16 == key16 && tte[i].occupied()) {
                tte[i].genBound8 = uint8_t(generation8_ | (tte[i].genBound8 & (GENERATION_DELTA - 1)));
                found = true;
                return &tte[i];
            }
        // 교체 대상: depth - 8·age 최소
        TTEntry* replace = tte;
        for (int i = 1; i < 3; ++i)
            if (replace->depth8 - replace->relative_age(generation8_) > tte[i].depth8 - tte[i].relative_age(generation8_))
                replace = &tte[i];
        found = false;
        return replace;
    }

    // 현재 세대 엔트리 비율 (‰)
    int hashfull() const {
        int cnt = 0;
        const size_t n = clusterCount_ < 1000 ? clusterCount_ : 1000;
        for (size_t i = 0; i < n; ++i)
            for (const TTEntry& e : table_[i].entry)
                cnt += e.occupied() && (e.genBound8 & GENERATION_MASK) == generation8_;
        return n ? int(cnt * 1000 / (3 * n)) : 0;
    }

private:
    std::vector<TTCluster> table_;
    size_t clusterCount_ = 0;
    size_t mb_ = 0;
    uint8_t generation8_ = 0;
};

// mate 점수는 "현재 노드부터의 거리"로 저장한다
inline Value value_to_tt(Value v, int ply) {
    if (v == VALUE_NONE) return v;
    return v >= MATE_IN_MAX_PLY ? v + ply : v <= MATED_IN_MAX_PLY ? v - ply : v;
}
inline Value value_from_tt(Value v, int ply) {
    if (v == VALUE_NONE) return v;
    return v >= MATE_IN_MAX_PLY ? v - ply : v <= MATED_IN_MAX_PLY ? v + ply : v;
}

}  // namespace dolus::search
