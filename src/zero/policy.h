// ======================================================================
// Dolus 4 — src/zero/policy.h
// ======================================================================
// 책임: 절대 좌표의 합법수 정책 인덱스와 희소 지도 목표.
// 퀸/나이트 이동 기하(승격 아닌 수) + 양방향 승격 4종을 독립 분류한다.
// 캡처·앙파상은 기하에서 구분한다. 캐슬링은 Chess960의 제자리/겹치는 킹 이동과 구별되는 별도 클래스.
// ======================================================================
#pragma once
#include <array>
#include <vector>
#include <utility>
#include <cstdlib>
#include "../core/types.h"

namespace dolus::zero {
using namespace core;
using PolicyTarget = std::vector<std::pair<Move, float>>;
constexpr int POLICY_GEOMETRY_NB = 1968;  // 1792 일반 기하 + 176 승격 (양쪽 각 22×4)
constexpr int POLICY_NB = POLICY_GEOMETRY_NB + 32;  // 양쪽 백랭크 출발 8칸×캐슬링 방향 2
struct PolicyIndices {
    std::array<int16_t, 64 * 64 * 5> index{};
    int count = 0;
    PolicyIndices() {
        index.fill(-1);
        for (int f = 0; f < 64; ++f) for (int t = 0; t < 64; ++t) {
            const int dx = std::abs((f & 7) - (t & 7)), dy = std::abs((f >> 3) - (t >> 3));
            if (f != t && (dx == 0 || dy == 0 || dx == dy || dx * dy == 2)) index[(f * 64 + t) * 5] = int16_t(count++);
            if (dx <= 1 && ((f / 8 == 6 && t / 8 == 7) || (f / 8 == 1 && t / 8 == 0)))
                for (int p = 1; p <= 4; ++p) index[(f * 64 + t) * 5 + p] = int16_t(count++);
        }
    }
};
inline int policy_index(Move m) {
    if (is_castle(m)) {
        const int from = int(from_sq(m)), rank = from / 8;
        if (rank != 0 && rank != 7) return -1;
        return POLICY_GEOMETRY_NB + (rank == 7 ? 16 : 0) + (from & 7) * 2 + (move_flags(m) == FLAG_QUEEN_CASTLE);
    }
    static const PolicyIndices map;
    const int promotion = is_promotion(m) ? int(promotion_type(m)) - int(KNIGHT) + 1 : 0;
    return map.index[(int(from_sq(m)) * 64 + int(to_sq(m))) * 5 + promotion];
}
inline Move mirror_move(Move m) {
    // 캐슬링 권한을 가진 학습 샘플은 좌우 반전을 하지 않는다.
    return make_move(Square(int(from_sq(m)) ^ 7), Square(int(to_sq(m)) ^ 7), move_flags(m));
}
}  // namespace dolus::zero
