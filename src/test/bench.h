// ======================================================================
// Dolus 3.0 — src/test/bench.h
// ======================================================================
// 책임: 고정 포지션 벤치마크 (노드 서명 + NPS).
//
// 포함할 내용:
//   - bool run_bench(int depth, const std::string& epd = "data/bench.epd", uint64_t expected_signature = 0)
//
// 사용처: test/test_runner.h, cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::test, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../search/engine.h"
#include "../util/timer.h"

namespace dolus::test {

// 벤치 기본값. 탐색·평가를 바꾸면 `test bench` 를 실행해 서명을 확인하고 BenchSignature 를 갱신한다.
// 평가 모드는 NNUE(M7) 전까지 HCE 로 고정한다. (M7 이후 NNUE 기준으로 서명을 다시 정한다)
inline constexpr int BenchDepth = 9;
inline constexpr uint64_t BenchSignature = 1851304;  // M6 (HCE v0.6 안전한 체크 수정, 깊이 9, 1 쓰레드)

inline std::vector<std::string> load_bench_fens(const std::string& path) {
    std::vector<std::string> fens;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        fens.push_back(line);
    }
    return fens;
}

struct BenchResult {
    bool ok = false;
    uint64_t nodes = 0;   // 서명
    int64_t time_ms = 0;
    int positions = 0;
};

// 포지션마다 새 대국처럼(TT·캐시 비움) 고정 깊이 탐색. 노드 합계가 서명이다 (결정적).
inline BenchResult run_bench(int depth, const std::string& path, std::ostream& out, bool verbose = true) {
    BenchResult br;
    const std::vector<std::string> fens = load_bench_fens(path);
    if (fens.empty()) {
        out << "벤치 포지션 파일을 읽을 수 없음: " << path << "\n";
        return br;
    }
    search::Engine engine;
    search::EngineOptions o = engine.options();
    o.eval_mode = eval::EvalMode::HCE;
    o.hash_mb = 16;
    o.threads = 1;
    engine.set_options(o);
    search::SearchLimits lim;
    lim.depth = depth;
    util::Stopwatch sw;
    for (const std::string& f : fens) {
        engine.clear_hash();
        const search::SearchResult r = engine.go(f, {}, lim);
        if (!r.ok) {
            out << "벤치 실패: " << r.error << " : " << f << "\n";
            return br;
        }
        br.nodes += r.stats.nodes;
        ++br.positions;
        if (verbose)
            out << "  " << br.positions << ". d" << r.last.depth << "  " << search::format_count(r.stats.nodes) << " 노드  "
                << r.stats.time_ms << "ms  " << f << "\n";
    }
    br.time_ms = sw.elapsed_ms();
    br.ok = true;
    out << "벤치: 깊이 " << depth << ", " << br.positions << "개 포지션, 노드(서명) " << br.nodes << ", "
        << br.time_ms << " ms, NPS " << search::format_nps(br.time_ms ? br.nodes * 1000 / uint64_t(br.time_ms) : br.nodes)
        << "\n";
    return br;
}

}  // namespace dolus::test
