// ======================================================================
// Dolus 3.0 — src/test/perft.h
// ======================================================================
// 책임: perft / divide / 스위트 실행.
//
// 포함할 내용:
//   - uint64_t perft(Position&, int depth) (리프 bulk counting 선택)
//   - void divide(Position&, int depth, std::ostream&)
//   - bool run_perft_suite(path = "data/perft_suite.epd")
//
// 사용처: test/test_runner.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::test, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../core/movegen.h"
#include "../util/timer.h"

namespace dolus::test {

using namespace core;

// 리프 직전에서 합법수 개수를 바로 더하는 bulk counting
inline uint64_t perft(Position& pos, int depth) {
    if (depth <= 0)
        return 1;
    const MoveList<LEGAL> moves(pos);
    if (depth == 1)
        return moves.size();
    uint64_t nodes = 0;
    StateInfo st;
    for (const ExtMove& em : moves) {
        pos.do_move(em.move, st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(em.move);
    }
    return nodes;
}

inline std::string move_to_uci(Move m) {
    std::string s;
    s += char('a' + file_of(from_sq(m)));
    s += char('1' + rank_of(from_sq(m)));
    s += char('a' + file_of(to_sq(m)));
    s += char('1' + rank_of(to_sq(m)));
    if (is_promotion(m))
        s += " nbrq"[promotion_type(m) - KNIGHT + 1];
    return s;
}

inline uint64_t divide(Position& pos, int depth, std::ostream& out) {
    uint64_t total = 0;
    StateInfo st;
    for (const ExtMove& em : MoveList<LEGAL>(pos)) {
        pos.do_move(em.move, st);
        const uint64_t n = perft(pos, depth - 1);
        pos.undo_move(em.move);
        out << move_to_uci(em.move) << ": " << n << "\n";
        total += n;
    }
    out << "합계: " << total << "\n";
    return total;
}

struct PerftCase {
    std::string fen;
    std::vector<uint64_t> expected;  // expected[d-1] = 깊이 d 노드 수
};

// 형식: FEN ;D1 n ;D2 n ...   ('#' 주석)
inline std::vector<PerftCase> load_perft_suite(const std::string& path) {
    std::vector<PerftCase> cases;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream ss(line);
        std::string part;
        PerftCase pc;
        std::getline(ss, pc.fen, ';');
        while (!pc.fen.empty() && pc.fen.back() == ' ') pc.fen.pop_back();
        while (std::getline(ss, part, ';')) {
            std::istringstream ps(part);
            std::string tag;
            uint64_t n;
            if (ps >> tag >> n) pc.expected.push_back(n);
        }
        cases.push_back(pc);
    }
    return cases;
}

// maxDepth: 이 깊이까지만 검사 (0 = 파일에 있는 모든 깊이)
inline bool run_perft_suite(const std::string& path, int maxDepth, std::ostream& out) {
    const auto cases = load_perft_suite(path);
    if (cases.empty()) {
        out << "perft 스위트를 읽을 수 없음: " << path << "\n";
        return false;
    }
    bool allOk = true;
    uint64_t totalNodes = 0;
    util::Stopwatch sw;
    for (const auto& c : cases) {
        Position pos;
        StateInfo si;
        std::string err;
        if (!pos.set(c.fen, si, &err)) {
            out << "FEN 오류 (" << err << "): " << c.fen << "\n";
            allOk = false;
            continue;
        }
        for (size_t d = 1; d <= c.expected.size(); ++d) {
            if (maxDepth > 0 && int(d) > maxDepth)
                break;
            const uint64_t n = perft(pos, int(d));
            totalNodes += n;
            const bool ok = n == c.expected[d - 1];
            allOk &= ok;
            if (!ok)
                out << "실패 D" << d << " 기대 " << c.expected[d - 1] << " 실제 " << n << " : " << c.fen << "\n";
        }
    }
    const auto ms = sw.elapsed_ms();
    out << "perft 스위트: " << (allOk ? "통과" : "실패") << " (" << cases.size() << "개 포지션, "
        << totalNodes << " 노드, " << ms << " ms, "
        << (ms > 0 ? totalNodes / uint64_t(ms) : totalNodes) << " knps)\n";
    return allOk;
}

}  // namespace dolus::test
