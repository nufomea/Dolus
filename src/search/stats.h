// ======================================================================
// Dolus 3.0 — src/search/stats.h
// ======================================================================
// 책임: 탐색·대국 통계 수집과 출력 포맷.
//
// 포함할 내용:
//   - struct IterationInfo { depth, seldepth; Value score_stm; Color stm; Bound bound; uint64_t nodes, nps; int64_t time_ms; int hashfull; std::vector<Move> pv; }
//   - struct SearchStats { tt_probes, tt_hits, tt_cuts, first_move_cutoffs, cutoffs, nmp_tries, nmp_cuts, nmp_verify_fail, lmr_count, lmr_research, qnodes, per_thread_nodes, ebf; 선택 결과(chosen, original_best, candidates) }
//   - struct GameStats { 수별 eval/depth/nodes/time 이력 }
//   - format_cli(...), format_uci_info(...), format_eval_graph(...)
//
// 사용처: search/search.h, cli/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../core/types.h"

namespace dolus::search {

using namespace core;

struct IterationInfo {
    int depth = 0;
    int seldepth = 0;
    Value score_stm = 0;    // 차례 기준
    Color stm = WHITE;      // 루트 차례 (표시용 변환에만 사용)
    Bound bound = BOUND_EXACT;
    uint64_t nodes = 0;
    uint64_t nps = 0;
    int64_t time_ms = 0;
    int hashfull = 0;       // ‰
    double tt_hit_rate = 0; // %
    std::vector<Move> pv;
};

struct SearchStats {
    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    uint64_t tt_probes = 0, tt_hits = 0, tt_cuts = 0;
    uint64_t beta_cutoffs = 0, first_move_cutoffs = 0;
    uint64_t nmp_tries = 0, nmp_cuts = 0, nmp_verify_fail = 0;  // M5
    uint64_t lmr_count = 0, lmr_research = 0;                   // M5
    uint64_t asp_fail_low = 0, asp_fail_high = 0;               // M5
    int seldepth = 0;
    int64_t time_ms = 0;
    std::vector<uint64_t> per_thread_nodes;                     // M6
    std::vector<IterationInfo> iterations;
    // 랜덤 선택 결과 (M6)
    Move chosen = MOVE_NONE, original_best = MOVE_NONE;
    int candidates = 0;

    void reset() { *this = SearchStats(); }
    double tt_hit_rate() const { return tt_probes ? 100.0 * double(tt_hits) / double(tt_probes) : 0.0; }
    double first_move_cutoff_rate() const { return beta_cutoffs ? 100.0 * double(first_move_cutoffs) / double(beta_cutoffs) : 0.0; }
    // 유효 분기율: 마지막 두 반복의 노드 비율
    double ebf() const {
        if (iterations.size() < 2) return 0.0;
        const auto& a = iterations[iterations.size() - 2];
        const auto& b = iterations.back();
        return a.nodes ? double(b.nodes) / double(a.nodes) : 0.0;
    }
};

// 대국 통계: 엔진이 둔 수마다 한 줄
struct GameStatEntry {
    int ply = 0;
    std::string san;
    Color mover = WHITE;    // 이 수를 둔 쪽
    Value score_mover = 0;  // 표시용 기록 (둔 쪽 입장 = 그 탐색의 차례 기준 점수)
    int depth = 0;
    uint64_t nodes = 0;
    int64_t time_ms = 0;
};

// ---------------------------------------------------------------- 포맷
// 차례 기준 → 백 기준 (조기 판정 등 백 기준이 필요한 곳용; CLI 표시는 차례(둔 쪽) 기준 그대로 쓴다)
inline Value white_view(Value v, Color stm) { return stm == WHITE ? v : -v; }

// 표시 관점 이름: "백 입장" / "흑 입장"
inline const char* side_label(Color c) { return c == WHITE ? "백 입장" : "흑 입장"; }

// 점수 문자열 (호출자가 넘긴 관점 그대로; CLI 는 차례 기준을 넘긴다): "+0.45", 메이트는 "#3" / "#-3"
inline std::string format_score(Value white) {
    char buf[32];
    if (white >= MATE_IN_MAX_PLY) {
        std::snprintf(buf, sizeof(buf), "#%d", (VALUE_MATE - white + 1) / 2);
    } else if (white <= MATED_IN_MAX_PLY) {
        std::snprintf(buf, sizeof(buf), "#-%d", (VALUE_MATE + white + 1) / 2);
    } else {
        std::snprintf(buf, sizeof(buf), "%+.2f", white / 100.0);
    }
    return buf;
}

inline std::string format_count(uint64_t n) {
    std::string s = std::to_string(n), out;
    int c = 0;
    for (size_t i = s.size(); i-- > 0;) {
        out.insert(out.begin(), s[i]);
        if (++c % 3 == 0 && i) out.insert(out.begin(), ',');
    }
    return out;
}

inline std::string format_nps(uint64_t nps) {
    char buf[32];
    if (nps >= 1000000) std::snprintf(buf, sizeof(buf), "%.2fM", nps / 1e6);
    else if (nps >= 1000) std::snprintf(buf, sizeof(buf), "%.0fk", nps / 1e3);
    else std::snprintf(buf, sizeof(buf), "%llu", (unsigned long long)nps);
    return buf;
}

// pvText: SAN 으로 변환된 수순 (호출자가 포지션으로 만든다)
inline std::string format_iteration_cli(const IterationInfo& it, const std::string& pvText) {
    char buf[256];
    const char* bound = it.bound == BOUND_LOWER ? " (하한)" : it.bound == BOUND_UPPER ? " (상한)" : "";
    std::snprintf(buf, sizeof(buf), "d %d/%d  %s%s (%s)  nodes %s  nps %s  %.2fs  hash %.1f%%  tt %.0f%%",
                  it.depth, it.seldepth, format_score(it.score_stm).c_str(), bound, side_label(it.stm),
                  format_count(it.nodes).c_str(), format_nps(it.nps).c_str(), it.time_ms / 1000.0,
                  it.hashfull / 10.0, it.tt_hit_rate);
    return std::string(buf) + "\n  pv: " + pvText;
}

inline std::string format_stats_cli(const SearchStats& s) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "탐색 통계\n"
                  "  노드          %s (QS %.1f%%)\n"
                  "  시간          %.2fs, NPS %s\n"
                  "  최대 깊이     %d (seldepth %d)\n"
                  "  TT            조회 %s, 적중 %.1f%%, 컷 %s\n"
                  "  베타 컷       %s, 첫 수 컷 비율 %.1f%%\n"
                  "  유효 분기율   %.2f\n"
                  "  Null move     시도 %s, 컷 %s, 검증 실패 %s\n"
                  "  LMR           %s 회, 재탐색 %.1f%%\n"
                  "  Aspiration    fail low %s, fail high %s\n",
                  format_count(s.nodes).c_str(), s.nodes ? 100.0 * double(s.qnodes) / double(s.nodes) : 0.0,
                  s.time_ms / 1000.0, format_nps(s.time_ms ? s.nodes * 1000 / uint64_t(s.time_ms) : s.nodes).c_str(),
                  s.iterations.empty() ? 0 : s.iterations.back().depth, s.seldepth,
                  format_count(s.tt_probes).c_str(), s.tt_hit_rate(), format_count(s.tt_cuts).c_str(),
                  format_count(s.beta_cutoffs).c_str(), s.first_move_cutoff_rate(), s.ebf(),
                  format_count(s.nmp_tries).c_str(), format_count(s.nmp_cuts).c_str(), format_count(s.nmp_verify_fail).c_str(),
                  format_count(s.lmr_count).c_str(), s.lmr_count ? 100.0 * double(s.lmr_research) / double(s.lmr_count) : 0.0,
                  format_count(s.asp_fail_low).c_str(), format_count(s.asp_fail_high).c_str());
    return buf;
}

}  // namespace dolus::search
