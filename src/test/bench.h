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
#include <memory>
#include <iostream>
#include <string>
#include <vector>

#include "../search/engine.h"
#include "../util/timer.h"

namespace dolus::test {

// 벤치 기본값. 탐색·평가를 바꾸면 `test bench` 를 실행해 서명을 확인하고 BenchSignature 를 갱신한다.
// 기본 벤치는 HCE 모드. NNUE 벤치(bench-nnue)는 학습 망이 생기기 전까지 고정 시드 무작위 망
// (make_random_network(7))으로 NNUE 경로(증분 갱신·순전파·탐색 연동)의 회귀와 속도를 본다.
inline constexpr int BenchDepth = 9;
inline constexpr uint64_t BenchSignature = 234064;  // 3.1 (Phase 2: rfp·iir·lmp·futility·see 켬, HCE, 깊이 9, 1 쓰레드)
inline constexpr uint64_t NnueBenchSignature = 187998;    // 3.1 (Phase 2 켬, iir·see 포함, 무작위 망 seed 7, 깊이 9, 1 쓰레드)
inline constexpr uint64_t NnueBenchSeed = 7;
inline constexpr uint64_t NnueBenchSignature128 = 397503;  // H128 시험 망 (같은 시드, 깊이 9, 1 쓰레드)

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
// nnue: 고정 시드 무작위 시험 망으로 (hidden: 망 타입 128 | 256)
inline BenchResult run_bench(int depth, const std::string& path, std::ostream& out, bool verbose = true, bool nnue = false,
                             int hidden = eval::HIDDEN) {
    BenchResult br;
    // NNUE 벤치: 공유 망을 시험 망으로 잠시 바꾸고 끝나면 되돌린다
    struct Restore {
        std::shared_ptr<const eval::Network> net;
        std::string path;
        bool active = false;
        ~Restore() {
            if (active) eval::set_network(net, path);
        }
    } restore;
    if (nnue) {
        restore.net = eval::current_network();
        restore.path = eval::current_network_path();
        restore.active = true;
        eval::set_network(std::shared_ptr<const eval::Network>(eval::make_random_network(NnueBenchSeed, hidden)), "<bench>");
    }
    const std::vector<std::string> fens = load_bench_fens(path);
    if (fens.empty()) {
        out << "벤치 포지션 파일을 읽을 수 없음: " << path << "\n";
        return br;
    }
    search::Engine engine;
    search::EngineOptions o = engine.options();
    o.eval_mode = nnue ? eval::EvalMode::NNUE : eval::EvalMode::HCE;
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
    out << (nnue ? "NNUE 벤치 (무작위 시험 망 H" + std::to_string(hidden) + ", " + std::string(util::SIMD_NAME) + "): 깊이 " : "벤치 (HCE): 깊이 ") << depth << ", " << br.positions << "개 포지션, 노드(서명) " << br.nodes << ", "
        << br.time_ms << " ms, NPS " << search::format_nps(br.time_ms ? br.nodes * 1000 / uint64_t(br.time_ms) : br.nodes)
        << "\n";
    return br;
}

}  // namespace dolus::test
