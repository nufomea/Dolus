// ======================================================================
// Dolus 3.0 — src/test/test_runner.h
// ======================================================================
// 책임: `test ...` 명령 진입점.
//
// 포함할 내용:
//   - int run_test_command(const std::vector<std::string>& args) : perft, divide, perft-suite, unit, random-pos, bench, match, all
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::test, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <iostream>
#include <string>
#include <vector>

#include "perft.h"
#include "unit_tests.h"
#include "bench.h"
#include "../game/match.h"

namespace dolus::test {

// 데이터 파일 위치: 프로젝트 루트에서 실행하면 data/, src/ 에서 실행하면 ../data/
inline std::string data_path(const std::string& file) {
    for (const std::string& prefix : {std::string("data/"), std::string("../data/")}) {
        std::ifstream f(prefix + file);
        if (f.good()) return prefix + file;
    }
    return "data/" + file;
}

inline void print_test_help(std::ostream& out) {
    out << "test perft <깊이> [FEN]      현재(또는 지정) 포지션 perft\n"
           "test divide <깊이> [FEN]     수별 perft\n"
           "test perft-suite [최대깊이]  data/perft_suite.epd 검증\n"
           "test unit [그룹]             단위 테스트 (core, movegen, rules, perft)\n"
           "test all                     perft-suite + unit\n";
}

// args[0] == "test"
inline int run_test_command(const std::vector<std::string>& args, std::ostream& out = std::cout) {
    if (args.size() < 2) {
        print_test_help(out);
        return 0;
    }
    const std::string& cmd = args[1];

    auto fen_from = [&](size_t start) {
        if (args.size() <= start) return std::string(StartFEN);
        std::string f;
        for (size_t i = start; i < args.size(); ++i) f += (i > start ? " " : "") + args[i];
        return f;
    };

    if (cmd == "perft" || cmd == "divide") {
        const int depth = args.size() > 2 ? std::stoi(args[2]) : 5;
        Position pos;
        StateInfo si;
        std::string err;
        if (!pos.set(fen_from(3), si, &err)) {
            out << "FEN 오류: " << err << "\n";
            return 1;
        }
        util::Stopwatch sw;
        const uint64_t n = cmd == "perft" ? perft(pos, depth) : divide(pos, depth, out);
        const auto ms = sw.elapsed_ms();
        out << "perft(" << depth << ") = " << n << "  " << ms << " ms  "
            << (ms > 0 ? n / uint64_t(ms) : n) << " knps\n";
        return 0;
    }
    if (cmd == "perft-suite") {
        const int maxDepth = args.size() > 2 ? std::stoi(args[2]) : 0;
        return run_perft_suite(data_path("perft_suite.epd"), maxDepth, out) ? 0 : 1;
    }
    if (cmd == "unit")
        return run_unit_tests(args.size() > 2 ? args[2] : "", out) == 0 ? 0 : 1;
    if (cmd == "all") {
        const bool a = run_perft_suite(data_path("perft_suite.epd"), 0, out);
        const bool b = run_unit_tests("", out) == 0;
        out << "test all: " << (a && b ? "전부 통과" : "실패 있음") << "\n";
        return a && b ? 0 : 1;
    }
    out << "알 수 없는 테스트 명령: " << cmd << "\n";
    print_test_help(out);
    return 1;
}

}  // namespace dolus::test
