// ======================================================================
// Dolus 4 — src/zero/puzzle_policy.h
// ======================================================================
// 책임: 사전학습 퍼즐에서 정확히 증명된 최적 합법수의 균등 분포를 만든다.
// 승리는 최단 강제 메이트, 패배는 최장 저항, 무승부는 확정 무승부 보존.
// 제한 깊이·노드에서 최적 수 집합을 완성하지 못하면 학습에서 제외한다.
// WDL·Progress 정답은 바꾸지 않는다. 엔진의 휴리스틱 평가·PV는 쓰지 않는다.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once


#include "proofs.h"

namespace dolus::zero {
using PolicyTarget = std::vector<std::pair<core::Move, float>>;

// 퍼즐의 DTM(남은 반수)이 알려졌다면 그 깊이만큼 검증한다. DTM이 없는
// 테이블베이스 자료는 짧은 규칙 증명으로 정확한 수 집합을 얻을 때만 쓴다.
// 노드 예산은 모든 자식에 공통이며 일부 자식만 탐색하고 Policy를 만들지 않는다.
// stop은 자식별 계산 전 확인한다; 한 자식의 계산량도 남은 노드 예산 이내이다.
inline PolicyTarget puzzle_policy(const train::PackedSample& s, int node_budget = 20000,
                                  const std::function<bool()>& stop = {}) {
    if (s.result < -1 || s.result > 1 || s.trap || node_budget <= 0 || (stop && stop())) return {};
    const bool exactDistance = s.plies_to_end != std::numeric_limits<uint16_t>::max() && s.result != 0;
    // prove_position의 깊이 범위 밖 DTM 자료는 기존 WDL·Progress에만 사용.
    if (exactDistance && (s.plies_to_end == 0 || s.plies_to_end > 16)) return {};
    int horizon = exactDistance ? int(s.plies_to_end) : 4;
    Position pos;
    StateInfo state;
    if (!train::unpack(s, pos, state) || proof_terminal(pos).known()) return {};
    const MoveList<LEGAL> moves(pos);
    int bestDistance = s.result > 0 ? std::numeric_limits<int>::max() : -1;
    PolicyTarget out;
    bool exhausted = false;
    // 체크 수 우선은 증명 깊이를 줄이기 위함이다. 같은 최단 메이트 수까지
    // 전부 찾으려면 이후 자식도 bestDistance - 1 깊이로 검사해야 한다.
    for (bool checks : {true, false}) {
        for (const ExtMove& e : moves) {
            if (pos.gives_check(e.move) != checks) continue;
            if (stop && stop()) return {};
            int childDepth = horizon - 1;
            if (s.result == 1 && bestDistance != std::numeric_limits<int>::max())
                childDepth = std::min(childDepth, bestDistance - 1);
            StateInfo child;
            pos.do_move(e.move, child);
            const ProofResult p = proof_detail::solve(pos, childDepth, node_budget, exhausted);
            pos.undo_move(e.move);
            // 깊이 제한은 최단 메이트를 찾을 때만 안전한 제외 이유이다.
            // 예산 고갈은 탐색을 끝내지 못했다는 뜻이므로 모든 Policy 정답을 버린다.
            if (exhausted) return {};
            if (s.result == 1) {
                if (p.result != -1) continue;
                const int d = p.plies + 1;
                if (d < bestDistance) {
                    bestDistance = d;
                    out.clear();
                }
                if (d == bestDistance) out.emplace_back(e.move, 0.0f);
            } else if (s.result == -1) {
                // 패배는 모든 합법수가 상대 강제 승리여야 증명할 수 있다.
                if (p.result != 1) return {};
                const int d = p.plies + 1;
                if (d > bestDistance) {
                    bestDistance = d;
                    out.clear();
                }
                if (d == bestDistance) out.emplace_back(e.move, 0.0f);
            } else {
                // 무승부를 보장하는 수뿐 아니라 다른 수의 열등함도 증명해야
                // 완전한 확률 분포를 만들 수 있다. 미증명 수가 있으면 전부 마스킹.
                if (!p.known() || p.result == -1) return {};
                if (p.result == 0) out.emplace_back(e.move, 0.0f);
            }
        }
    }
    if (out.empty() || (exactDistance && bestDistance != s.plies_to_end)) return {};
    // 합법수의 순서와 관계없이 정규화된 같은 목표. 승격 수의 종류도 Move에 보존.
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    const float prob = 1.0f / float(out.size());
    for (auto& item : out) item.second = prob;
    return out;
}

inline bool puzzle_policy_tests(std::ostream& out) {
    bool ok = true;
    auto require = [&](bool condition, const char* what) {
        if (!condition) { out << "  FAIL puzzle policy: " << what << '\n'; ok = false; }
    };
    Position pos;
    StateInfo si;
    auto sample = [&](const char* fen, int result, uint16_t plies) {
        require(pos.set(fen, si), "legal test FEN");
        auto s = train::pack(pos);
        s.result = int8_t(result);
        s.plies_to_end = plies;
        return s;
    };
    auto check_targets = [&](const PolicyTarget& targets, int result, int plies, int horizon) {
        require(!targets.empty(), "nonempty certified targets");
        std::vector<Move> expected, got;
        for (const ExtMove& e : MoveList<LEGAL>(pos)) {
            StateInfo child;
            pos.do_move(e.move, child);
            ProofResult p = prove_position(pos, horizon - 1, 500000);
            pos.undo_move(e.move);
            if (p.result == -result && (result == 0 || p.plies + 1 == plies)) expected.push_back(e.move);
        }
        float sum = 0;
        for (const auto& target : targets) {
            require(target.second > 0 && std::abs(target.second - 1.0f / float(targets.size())) < 1e-6f, "uniform probability");
            sum += target.second;
            got.push_back(target.first);
        }
        std::sort(expected.begin(), expected.end());
        std::sort(got.begin(), got.end());
        require(got == expected && std::abs(sum - 1.f) < 1e-6f, "all and only optimal legal moves");
    };
    auto s = sample("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", 1, 1);
    check_targets(puzzle_policy(s), 1, 1, 1);
    require(puzzle_policy(s, 1).empty(), "node cap masks incomplete target");
    require(puzzle_policy(s, 20000, [] { return true; }).empty(), "cancellation");
    s.plies_to_end = 3;
    require(puzzle_policy(s).empty(), "inconsistent claimed distance");
    s.plies_to_end = 21;
    require(puzzle_policy(s).empty(), "deep DTM not guessed");
    s = sample("2r5/K7/8/1k6/8/8/8/8 b - - 1 1", 1, 3);
    check_targets(puzzle_policy(s, 200000), 1, 3, 3);
    s = sample("8/8/1R5k/8/6K1/8/R7/8 b - - 0 1", -1, 4);
    check_targets(puzzle_policy(s, 200000), -1, 4, 4);
    // 반수 카운터가 99이면 조용한 수는 즉시 50수 무승부; 모든 합법수가
    // 정확히 검증된 draw이므로 전부 policy 정답이다.
    s = sample("8/8/1R5k/8/6K1/8/R7/8 b - - 99 1", 0, std::numeric_limits<uint16_t>::max());
    check_targets(puzzle_policy(s), 0, 0, 1);
    s = sample(StartFEN, 0, std::numeric_limits<uint16_t>::max());
    require(puzzle_policy(s, 2000).empty(), "unresolved draw does not create target");
    if (ok) out << "  exact puzzle policy OK\n";
    return ok;
}

}  // namespace dolus::zero
