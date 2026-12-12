// ======================================================================
// Dolus 3.0 — src/eval/pawn_cache.h
// ======================================================================
// 책임: 폰 구조 평가 캐시 (pawnKey → 결과).
//
// 포함할 내용:
//   - struct PawnEntry { Key key; Score score[2]; Bitboard passed[2], pawnAttacksSpan[2]; uint8_t semiOpenFiles[2]; }
//   - class PawnCache { PawnEntry* probe(Key) } (쓰레드별 1개, 기본 16K 엔트리)
//
// 사용처: eval/hce.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>
#include <vector>

#include "../core/types.h"
#include "hce_weights.h"

namespace dolus::eval {

using namespace core;

// 폰 배치에만 의존하는 결과 (pawnKey 기준 캐시)
struct PawnEntry {
    Key key = 0;
    bool valid = false;
    Score score[COLOR_NB];             // 폰 구조 카테고리의 폰 전용 부분 (배수 적용 전)
    Bitboard passed[COLOR_NB] = {};    // 통과 폰
    Bitboard weak[COLOR_NB] = {};      // 고립·뒤쳐진 폰 (침투 항목에서 공격 대상)
    Bitboard pawnAttacks[COLOR_NB] = {};
    Bitboard pawnAttacksSpan[COLOR_NB] = {};  // 폰이 전진하며 언젠가 공격할 수 있는 칸
    Bitboard supported[COLOR_NB] = {};        // 아군 폰이 보호하는 폰
};

class PawnCache {
public:
    explicit PawnCache(size_t entries = 16384) : table_(entries) {}
    PawnEntry* slot(Key key) { return &table_[key & (table_.size() - 1)]; }
    void clear() {
        for (PawnEntry& e : table_) e.valid = false;
    }

private:
    std::vector<PawnEntry> table_;  // 크기는 2의 거듭제곱
};

}  // namespace dolus::eval
