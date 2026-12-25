// ======================================================================
// Dolus 3 — src/test/unit_tests.h
// ======================================================================
// 책임: 단위 테스트 모음 (그룹: core, movegen, rules, notation, game, eval, nnue, search, smp, train, perft). DESIGN §8 참조.
//
// 포함할 내용:
//   - struct TestCase { group, name, std::function<bool(std::string& msg)> fn }
//   - std::vector<TestCase>& registry(); int run_unit_tests(group = "")
//   - CHECK/CHECK_EQ 매크로 (예외 없이 메시지 수집)
//
// 사용처: test/test_runner.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::test, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <sstream>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "../core/movegen.h"
#include "../eval/evaluate.h"
#include "../search/engine.h"
#include "../game/notation.h"
#include "../game/game.h"
#include "../game/random_pos.h"
#include "../train/dataformat.h"
#include "../train/checkpoint.h"
#include "../train/train_loop.h"
#include "../util/rng.h"
#include "../util/version.h"
#include "perft.h"
#include "bench.h"
#include "../game/match.h"
#include "../zero/explain.h"

namespace dolus::test {

using namespace core;

struct TestCase {
    std::string group;
    std::string name;
    std::function<bool(std::string& msg)> fn;
};

#define DOLUS_CHECK(cond)                                                       \
    do {                                                                        \
        if (!(cond)) {                                                          \
            msg = std::string("CHECK(" #cond ") 실패, line ") + std::to_string(__LINE__); \
            return false;                                                       \
        }                                                                       \
    } while (0)

#define DOLUS_CHECK_MSG(cond, extra)                                            \
    do {                                                                        \
        if (!(cond)) {                                                          \
            msg = std::string("CHECK(" #cond ") 실패, line ") + std::to_string(__LINE__) + " : " + (extra); \
            return false;                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------- 테스트 데이터
inline const std::vector<std::string>& base_fens() {
    static const std::vector<std::string> fens = {
        StartFEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1",       // 앙파상으로 체크 해소
        "4k3/8/8/K1pP3r/8/8/8/8 w - c6 0 1",        // 수평 핀 때문에 앙파상 불가
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",     // 캐슬링
        "4k3/1P6/8/8/8/8/6p1/4K2R w K - 0 1",       // 프로모션
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9",  // Chess960
        "1rqbkrbn/1ppppp1p/1n6/p1N3p1/8/2P4P/PP1PPPP1/1RQBKRBN w FBfb - 0 9", // Chess960 (안쪽 룩 b/f)
    };
    return fens;
}

// 기본 포지션들에서 무작위로 수를 두어 다양한 포지션의 FEN을 모은다.
inline std::vector<std::string> playout_fens(int perBase, int maxPlies, uint64_t seed) {
    std::vector<std::string> out;
    util::Rng rng(seed);
    for (const std::string& base : base_fens()) {
        for (int g = 0; g < perBase; ++g) {
            Position pos;
            std::vector<StateInfo> states(maxPlies + 1);
            if (!pos.set(base, states[0]))
                continue;  // 잘못된 기본 FEN은 FEN 왕복 테스트에서 따로 잡힌다
            out.push_back(pos.fen());
            for (int ply = 0; ply < maxPlies; ++ply) {
                const MoveList<LEGAL> ml(pos);
                if (ml.size() == 0)
                    break;
                const Move m = ml.begin()[rng.uniform(ml.size())].move;
                pos.do_move(m, states[ply + 1]);
                out.push_back(pos.fen());
            }
        }
    }
    return out;
}

inline const std::vector<std::string>& sample_fens() {
    static const std::vector<std::string> fens = playout_fens(6, 60, 20261212);
    return fens;
}


// 공유 NNUE 망을 테스트 동안 바꾸고 끝나면 되돌린다
struct NetGuard {
    std::shared_ptr<const eval::Network> prevNet;
    std::string prevPath;
    explicit NetGuard(std::shared_ptr<const eval::Network> n, const std::string& path = "<test>") {
        prevNet = eval::current_network();
        prevPath = eval::current_network_path();
        eval::set_network(std::move(n), path);
    }
    ~NetGuard() { eval::set_network(prevNet, prevPath); }
};

inline std::shared_ptr<const eval::Network> test_network(uint64_t seed = 7) {
    static std::shared_ptr<const eval::Network> cached;
    if (seed == 7) {
        if (!cached) cached = eval::make_random_network(7);
        return cached;
    }
    return eval::make_random_network(seed);
}

// 부동소수 기준 순전파 (양자화 망을 실수로 되돌려 계산). 정수 경로와 cp 차이 검증용
inline double float_reference_cp(const eval::Network& net, const Position& pos) {
    using namespace eval;
    const int H = net.hidden;
    std::vector<double> acc[2];
    for (Color persp : {WHITE, BLACK}) {
        acc[persp].assign(H, 0.0);
        int idx[MAX_ACTIVE];
        const int n = active_features(pos, persp, idx);
        for (int i = 0; i < H; ++i) {
            double v = net.ftB[i];
            for (int k = 0; k < n; ++k) v += net.row(idx[k])[i];
            acc[persp][i] = v / QA;
        }
    }
    const Color us = pos.side_to_move();
    double out = 0;
    for (int i = 0; i < H; ++i) {
        const double a = std::clamp(acc[us][i], 0.0, 1.0), b = std::clamp(acc[~us][i], 0.0, 1.0);
        out += a * a * net.outW[i] / QB + b * b * net.outW[H + i] / QB;
    }
    out += double(net.outB) / (double(QA) * QB);
    return out * net.scale;
}

inline int16_t clamp_i16_test(int v) { return int16_t(std::max(-32000, std::min(32000, v))); }

// ---------------------------------------------------------------- 테스트 목록
inline std::vector<TestCase> all_tests() {
    std::vector<TestCase> t;

    // ================================================================ core
    t.push_back({"core", "FEN 왕복", [](std::string& msg) {
        for (const auto& f : base_fens()) {
            Position pos;
            StateInfo si;
            std::string err;
            DOLUS_CHECK_MSG(pos.set(f, si, &err), err + " : " + f);
        }
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si;
            DOLUS_CHECK_MSG(pos.set(f, si), f);
            DOLUS_CHECK_MSG(pos.fen() == f, f + " -> " + pos.fen());
            std::string why;
            DOLUS_CHECK_MSG(pos.pos_is_ok(&why), why + " : " + f);
        }
        return true;
    }});

    t.push_back({"core", "잘못된 FEN 거부", [](std::string& msg) {
        const char* bad[] = {
            "8/8/8/8/8/8/8/8 w - - 0 1",                        // 킹 없음
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN w KQkq - 0 1",  // 랭크 길이
            "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",                   // 1랭크 폰
            "4k3/8/8/8/8/8/8/4K2R b - - 0 1",                   // (정상) 대조군
            "4k2R/8/8/8/8/8/8/4K3 w - - 0 1",                   // 비차례 킹 체크
        };
        Position pos;
        StateInfo si;
        DOLUS_CHECK(!pos.set(bad[0], si));
        DOLUS_CHECK(!pos.set(bad[1], si));
        DOLUS_CHECK(!pos.set(bad[2], si));
        DOLUS_CHECK(pos.set(bad[3], si));
        DOLUS_CHECK(!pos.set(bad[4], si));
        return true;
    }});

    t.push_back({"core", "do/undo 완전 복원 + 증분 키 == 재계산", [](std::string& msg) {
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si, st;
            pos.set(f, si);
            const Key k = pos.key(), pk = pos.pawn_key(), mk = pos.material_key();
            const Bitboard ch = pos.checkers();
            for (const ExtMove& em : MoveList<LEGAL>(pos)) {
                pos.do_move(em.move, st);
                std::string why;
                DOLUS_CHECK_MSG(pos.pos_is_ok(&why), why + " : " + f + " " + move_to_uci(em.move));
                pos.undo_move(em.move);
                DOLUS_CHECK_MSG(pos.fen() == f, f + " " + move_to_uci(em.move));
                DOLUS_CHECK(pos.key() == k && pos.pawn_key() == pk && pos.material_key() == mk);
                DOLUS_CHECK(pos.checkers() == ch);
            }
        }
        return true;
    }});

    t.push_back({"core", "null move 복원과 키", [](std::string& msg) {
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si, st;
            pos.set(f, si);
            if (pos.checkers())
                continue;
            const Key k = pos.key();
            pos.do_null_move(st);
            DOLUS_CHECK_MSG(pos.key() == pos.compute_key(), f);
            pos.undo_null_move();
            DOLUS_CHECK(pos.key() == k && pos.fen() == f);
        }
        return true;
    }});

    t.push_back({"core", "gives_check == 실제 체크", [](std::string& msg) {
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si, st;
            pos.set(f, si);
            for (const ExtMove& em : MoveList<LEGAL>(pos)) {
                const bool predicted = pos.gives_check(em.move);
                pos.do_move(em.move, st);
                const bool actual = pos.checkers() != 0;
                pos.undo_move(em.move);
                DOLUS_CHECK_MSG(predicted == actual, f + " " + move_to_uci(em.move));
            }
        }
        return true;
    }});

    t.push_back({"core", "is_pseudo_legal && is_legal == 합법수 (65536 전수)", [](std::string& msg) {
        const auto& fens = sample_fens();
        for (size_t i = 0; i < fens.size(); i += 3) {
            Position pos;
            StateInfo si;
            pos.set(fens[i], si);
            const MoveList<LEGAL> legal(pos);
            size_t found = 0;
            for (uint32_t m = 0; m < 65536; ++m) {
                const Move mv = Move(m);
                const bool ok = pos.is_pseudo_legal(mv) && pos.is_legal(mv);
                const bool inList = legal.contains(mv);
                DOLUS_CHECK_MSG(ok == inList, fens[i] + " " + move_to_uci(mv) + " flags " + std::to_string(move_flags(mv)));
                found += ok;
            }
            DOLUS_CHECK(found == legal.size());
        }
        return true;
    }});

    t.push_back({"core", "SEE", [](std::string& msg) {
        Position pos;
        StateInfo si;
        // 방어 없는 폰 잡기: +100
        pos.set("4k3/8/8/4p3/8/8/8/4R1K1 w - - 0 1", si);
        Move m = make_move(SQ_E1, SQ_E5, FLAG_CAPTURE);
        DOLUS_CHECK(pos.see_ge(m, 100) && !pos.see_ge(m, 101));
        // 폰이 지키는 폰을 룩으로 잡기: 100 - 480 = -380
        pos.set("4k3/8/3p4/4p3/8/8/8/4R1K1 w - - 0 1", si);
        DOLUS_CHECK(pos.see_ge(m, -380) && !pos.see_ge(m, -379) && !pos.see_ge(m, 0));
        // 조용한 수: 안전한 칸 0, 폰에 잡히는 칸 -310
        pos.set("4k3/8/8/3p4/8/8/8/1N2K3 w - - 0 1", si);
        DOLUS_CHECK(pos.see_ge(make_move(SQ_B1, SQ_C3, FLAG_QUIET), 0));
        pos.set("4k3/8/8/3p4/8/8/1N6/4K3 w - - 0 1", si);
        const Move nc4 = make_move(SQ_B2, SQ_C4, FLAG_QUIET);
        DOLUS_CHECK(pos.see_ge(nc4, -310) && !pos.see_ge(nc4, -309));
        return true;
    }});

    t.push_back({"core", "색 반전 FEN 왕복 + perft 동일", [](std::string& msg) {
        for (const auto& f : base_fens()) {
            const std::string ff = Position::flip_fen(f);
            DOLUS_CHECK_MSG(Position::flip_fen(ff) == f, f);
            Position a, b;
            StateInfo sa, sb;
            DOLUS_CHECK_MSG(a.set(f, sa) && b.set(ff, sb), ff);
            DOLUS_CHECK_MSG(perft(a, 3) == perft(b, 3), f);
        }
        return true;
    }});

    // ================================================================ movegen
    t.push_back({"movegen", "CAPTURES ∪ QUIETS == NON_EVASIONS (중복 없음)", [](std::string& msg) {
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si;
            pos.set(f, si);
            if (pos.checkers())
                continue;
            std::multiset<Move> a, b;
            for (const ExtMove& em : MoveList<CAPTURES>(pos)) a.insert(em.move);
            for (const ExtMove& em : MoveList<QUIETS>(pos)) a.insert(em.move);
            for (const ExtMove& em : MoveList<NON_EVASIONS>(pos)) b.insert(em.move);
            DOLUS_CHECK_MSG(a == b, f);
            DOLUS_CHECK_MSG(std::set<Move>(a.begin(), a.end()).size() == a.size(), f);
            for (const ExtMove& em : MoveList<CAPTURES>(pos))
                DOLUS_CHECK_MSG(is_capture(em.move) || promotion_type(em.move) == QUEEN, f);
            for (const ExtMove& em : MoveList<QUIETS>(pos))
                DOLUS_CHECK_MSG(!is_capture(em.move) || (is_promotion(em.move) && promotion_type(em.move) != QUEEN), f);
        }
        return true;
    }});

    t.push_back({"movegen", "체크 중: 합법 EVASIONS == LEGAL", [](std::string& msg) {
        int checked = 0;
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si;
            pos.set(f, si);
            if (!pos.checkers())
                continue;
            ++checked;
            std::set<Move> ev, lg;
            for (const ExtMove& em : MoveList<EVASIONS>(pos))
                if (pos.is_legal(em.move)) ev.insert(em.move);
            for (const ExtMove& em : MoveList<LEGAL>(pos)) lg.insert(em.move);
            DOLUS_CHECK_MSG(ev == lg, f);
        }
        DOLUS_CHECK(checked > 0);
        return true;
    }});

    t.push_back({"movegen", "QUIET_CHECKS ⊂ 체크 주는 조용한 수", [](std::string& msg) {
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si;
            pos.set(f, si);
            if (pos.checkers())
                continue;
            std::set<Move> qc, expect;
            for (const ExtMove& em : MoveList<QUIET_CHECKS>(pos)) qc.insert(em.move);
            for (const ExtMove& em : MoveList<QUIETS>(pos))
                if (!is_promotion(em.move) && pos.gives_check(em.move)) expect.insert(em.move);
            DOLUS_CHECK_MSG(qc == expect, f);
        }
        return true;
    }});

    t.push_back({"movegen", "has_legal_move / count_legal 일치", [](std::string& msg) {
        for (const auto& f : sample_fens()) {
            Position pos;
            StateInfo si;
            pos.set(f, si);
            DOLUS_CHECK_MSG(has_legal_move(pos) == (count_legal(pos) > 0), f);
        }
        return true;
    }});

    t.push_back({"movegen", "앙파상 특수 상황", [](std::string& msg) {
        Position pos;
        StateInfo si;
        // 체크를 준 폰을 앙파상으로 잡아 체크 해소
        pos.set("8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1", si);
        DOLUS_CHECK(pos.checkers());
        DOLUS_CHECK(MoveList<LEGAL>(pos).contains(make_move(SQ_E4, SQ_D3, FLAG_EP)));
        // 수평 핀: 앙파상 칸 자체가 설정되지 않는다
        pos.set("4k3/8/8/K1pP3r/8/8/8/8 w - c6 0 1", si);
        DOLUS_CHECK(pos.ep_square() == SQ_NONE);
        DOLUS_CHECK(pos.fen() == "4k3/8/8/K1pP3r/8/8/8/8 w - - 0 1");
        // 2칸 전진 후 잡을 폰이 없으면 앙파상 칸 없음 (해시 일관성)
        pos.set(StartFEN, si);
        StateInfo st;
        pos.do_move(make_move(SQ_E2, SQ_E4, FLAG_DOUBLE_PUSH), st);
        DOLUS_CHECK(pos.ep_square() == SQ_NONE);
        return true;
    }});

    // ================================================================ rules
    t.push_back({"rules", "기물 불충분", [](std::string& msg) {
        auto insuff = [](const char* f) {
            Position pos;
            StateInfo si;
            pos.set(f, si);
            return pos.has_insufficient_material();
        };
        DOLUS_CHECK(insuff("8/8/8/8/8/8/8/K6k w - - 0 1"));        // KvK
        DOLUS_CHECK(insuff("8/8/8/8/8/8/8/KN5k w - - 0 1"));       // KNvK
        DOLUS_CHECK(insuff("8/8/8/8/8/8/8/KB5k w - - 0 1"));       // KBvK
        DOLUS_CHECK(insuff("8/8/8/8/8/8/8/KB3b1k w - - 0 1"));     // 같은 색 비숍 (b1, f1)
        DOLUS_CHECK(!insuff("8/8/8/8/8/8/8/KB2b2k w - - 0 1"));    // 다른 색 비숍
        DOLUS_CHECK(!insuff("8/8/8/8/8/8/8/KN3n1k w - - 0 1"));    // KN v KN
        DOLUS_CHECK(!insuff("8/8/8/8/8/8/P7/K6k w - - 0 1"));      // 폰
        DOLUS_CHECK(!insuff("8/8/8/8/8/8/8/KR5k w - - 0 1"));      // 룩
        return true;
    }});

    t.push_back({"rules", "50수 규칙 (체크메이트 우선)", [](std::string& msg) {
        Position pos;
        StateInfo si;
        pos.set("8/8/8/8/8/8/R7/K6k w - - 100 80", si);
        DOLUS_CHECK(pos.is_draw(0));
        pos.set("8/8/8/8/8/8/R7/K6k w - - 99 80", si);
        DOLUS_CHECK(!pos.is_draw(0));
        pos.set("k7/1Q6/1K6/8/8/8/8/8 b - - 100 80", si);  // 체크메이트
        DOLUS_CHECK(pos.checkers() && !has_legal_move(pos));
        DOLUS_CHECK(!pos.is_draw(0));
        return true;
    }});

    t.push_back({"rules", "3회 동형 / 탐색 내 반복", [](std::string& msg) {
        Position pos;
        std::vector<StateInfo> st(10);
        pos.set(StartFEN, st[0]);
        const Move seq[4] = {make_move(SQ_G1, SQ_F3, FLAG_QUIET), make_move(SQ_G8, SQ_F6, FLAG_QUIET),
                             make_move(SQ_F3, SQ_G1, FLAG_QUIET), make_move(SQ_F6, SQ_G8, FLAG_QUIET)};
        for (int i = 0; i < 8; ++i) {
            pos.do_move(seq[i % 4], st[i + 1]);
            if (i == 3) {
                DOLUS_CHECK(!pos.is_threefold());  // 2회째
                DOLUS_CHECK(pos.is_draw(5));       // 탐색 트리 안의 반복(루트에서 5 ply)
                DOLUS_CHECK(!pos.is_draw(4));      // 반복 대상이 루트 이전이면 2회로는 무승부 아님
            }
        }
        DOLUS_CHECK(pos.is_threefold());  // 3회째
        DOLUS_CHECK(pos.is_draw(0));
        return true;
    }});

    t.push_back({"rules", "스테일메이트 / 체크메이트 판정 재료", [](std::string& msg) {
        Position pos;
        StateInfo si;
        pos.set("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", si);
        DOLUS_CHECK(!pos.checkers() && !has_legal_move(pos));  // 스테일메이트
        pos.set("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1", si);
        DOLUS_CHECK(pos.checkers() && !has_legal_move(pos));   // 체크메이트
        return true;
    }});

    // ================================================================ notation
    auto setp = [](Position& pos, StateInfo& si, const std::string& f) { return pos.set(f, si); };
    (void)setp;

    t.push_back({"notation", "SAN 왕복 (샘플 국면 전체 합법수)", [](std::string& msg) {
        for (const std::string& f : sample_fens()) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK_MSG(pos.set(f, si), f);
            for (const ExtMove& em : MoveList<LEGAL>(pos)) {
                const std::string san = game::to_san(pos, em.move);
                DOLUS_CHECK_MSG(game::from_san(pos, san) == em.move, f + " " + san);
                DOLUS_CHECK_MSG(game::from_uci(pos, game::to_uci(em.move)) == em.move, f + " " + game::to_uci(em.move));
                DOLUS_CHECK_MSG(pos.fen() == f, f);
            }
        }
        return true;
    }});

    t.push_back({"notation", "SAN 모호성 해소·승진·체크 표기", [](std::string& msg) {
        auto san_of = [](const std::string& f, const std::string& uci) {
            StateInfo si;
            Position pos;
            if (!pos.set(f, si)) return std::string("<bad fen>");
            const Move m = game::from_uci(pos, uci);
            return m == MOVE_NONE ? std::string("<illegal>") : game::to_san(pos, m);
        };
        std::string s;
        s = san_of("4k3/8/8/8/8/8/8/R4RK1 w - - 0 1", "a1d1");
        DOLUS_CHECK_MSG(s == "Rad1", s);
        s = san_of("4k3/8/8/8/8/8/8/R4RK1 w - - 0 1", "f1d1");
        DOLUS_CHECK_MSG(s == "Rfd1", s);
        s = san_of("4k3/8/8/R7/8/8/8/R5K1 w - - 0 1", "a1a2");
        DOLUS_CHECK_MSG(s == "R1a2", s);
        s = san_of("4k3/8/8/R7/8/8/8/R5K1 w - - 0 1", "a5a2");
        DOLUS_CHECK_MSG(s == "R5a2", s);
        s = san_of("4k3/1P6/8/8/8/8/8/6K1 w - - 0 1", "b7b8q");
        DOLUS_CHECK_MSG(s == "b8=Q+", s);
        s = san_of("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "e5d6");
        DOLUS_CHECK_MSG(s == "exd6", s);
        s = san_of("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1");
        DOLUS_CHECK_MSG(s == "O-O-O", s);
        s = san_of("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8");
        DOLUS_CHECK_MSG(s == "Rd8#", s);
        // 입력 변형 허용
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set("r3k2r/1P6/8/8/8/8/8/R3K2R w KQkq - 0 1", si));
        DOLUS_CHECK(game::parse_move(pos, "0-0") == make_move(SQ_E1, SQ_G1, FLAG_KING_CASTLE));
        DOLUS_CHECK(game::parse_move(pos, "O-O-O+") == make_move(SQ_E1, SQ_C1, FLAG_QUEEN_CASTLE));
        DOLUS_CHECK(game::parse_move(pos, "bxa8=Q") == game::parse_move(pos, "b7a8q"));
        DOLUS_CHECK(game::parse_move(pos, "bxa8Q!?") == game::parse_move(pos, "b7a8q"));
        DOLUS_CHECK(game::parse_move(pos, "b8=n") == game::parse_move(pos, "b7b8n"));
        DOLUS_CHECK(game::parse_move(pos, "b8=N") != MOVE_NONE);
        DOLUS_CHECK(game::parse_move(pos, "Ke3") == MOVE_NONE);
        DOLUS_CHECK(game::parse_move(pos, "zz") == MOVE_NONE);
        return true;
    }});

    // ================================================================ game
    t.push_back({"game", "바보 메이트: 종료·결과·PGN", [](std::string& msg) {
        game::Game g;
        DOLUS_CHECK(g.start(StartFEN));
        for (const char* s : {"f3", "e5", "g4", "Qh4#"})
            DOLUS_CHECK_MSG(g.play(game::parse_move(g.pos(), s)), s);
        DOLUS_CHECK(g.over() && g.termination() == game::Termination::CHECKMATE);
        DOLUS_CHECK(g.result_string() == "0-1");
        const std::string pgn = g.pgn();
        DOLUS_CHECK_MSG(pgn.find("1. f3 e5 2. g4 Qh4# 0-1") != std::string::npos, pgn);
        DOLUS_CHECK_MSG(pgn.find("[FEN") == std::string::npos, pgn);
        DOLUS_CHECK(!g.play(game::parse_move(g.pos(), "a3")));  // 종료 후 착수 불가
        // 무르면 다시 진행 중
        DOLUS_CHECK(g.undo(1) == 1 && !g.over());
        DOLUS_CHECK(g.redo(1) == 1 && g.over());
        return true;
    }});

    t.push_back({"game", "종료 시 수순(movetext): 번호·흑 선수·결과, 기권", [](std::string& msg) {
        game::Game g;
        DOLUS_CHECK(g.start("6k1/5ppp/8/8/8/8/8/R5K1 b - - 0 30"));
        DOLUS_CHECK(g.play(game::parse_move(g.pos(), "Kh8")) && g.play(game::parse_move(g.pos(), "Ra8#")));
        DOLUS_CHECK_MSG(g.movetext() == "30... Kh8 31. Ra8# 1-0\n", g.movetext());
        game::Game h;
        h.start(StartFEN);
        for (const char* m : {"e4", "e5", "Nf3", "Nc6"}) DOLUS_CHECK(h.play(game::parse_move(h.pos(), m)));
        h.resign(WHITE);
        DOLUS_CHECK_MSG(h.movetext() == "1. e4 e5 2. Nf3 Nc6 0-1\n", h.movetext());
        // 줄바꿈: 각 줄이 폭을 넘지 않는다
        game::Game k;
        k.start(StartFEN);
        for (int i = 0; i < 40; ++i) {
            MoveList<LEGAL> ml(k.pos());
            if (ml.size() == 0 || k.over()) break;
            k.play(ml.begin()->move);
        }
        std::istringstream is(k.movetext(30));
        std::string line;
        int lines = 0;
        while (std::getline(is, line)) {
            DOLUS_CHECK(line.size() <= 30);
            ++lines;
        }
        DOLUS_CHECK(lines > 2);
        return true;
    }});

    t.push_back({"game", "무승부 규칙 (스테일메이트·불충분·3회·50수)", [](std::string& msg) {
        {
            game::Game h;
            DOLUS_CHECK(h.start("7k/8/8/5Q2/8/8/8/6K1 w - - 0 1"));
            DOLUS_CHECK(h.play(game::parse_move(h.pos(), "Qf7")));
            DOLUS_CHECK(h.termination() == game::Termination::STALEMATE && h.result_string() == "1/2-1/2");
        }
        {
            game::Game g;
            DOLUS_CHECK(g.start("7k/8/8/8/8/8/6q1/6K1 w - - 0 1"));
            DOLUS_CHECK(g.play(game::parse_move(g.pos(), "Kxg2")));
            DOLUS_CHECK(g.termination() == game::Termination::INSUFFICIENT);
        }
        {
            game::Game g;
            DOLUS_CHECK(g.start(StartFEN));
            for (int i = 0; i < 2; ++i)
                for (const char* s : {"Nf3", "Nf6", "Ng1", "Ng8"})
                    DOLUS_CHECK_MSG(g.play(game::parse_move(g.pos(), s)), s);
            DOLUS_CHECK_MSG(g.termination() == game::Termination::THREEFOLD, game::termination_name(g.termination()));
            DOLUS_CHECK(g.undo(1) == 1 && !g.over());
        }
        {
            game::Game g;
            DOLUS_CHECK(g.start("7k/8/8/8/8/8/R7/6K1 w - - 99 80"));
            DOLUS_CHECK(g.play(game::parse_move(g.pos(), "Ra3")));
            DOLUS_CHECK_MSG(g.termination() == game::Termination::FIFTY_MOVES, game::termination_name(g.termination()));
            game::Game m;  // 50수째 수가 메이트면 메이트 우선
            DOLUS_CHECK(m.start("7k/8/6K1/8/8/8/8/R7 w - - 99 80"));
            DOLUS_CHECK(m.play(game::parse_move(m.pos(), "Ra8#")));
            DOLUS_CHECK(m.termination() == game::Termination::CHECKMATE);
        }
        return true;
    }});

    t.push_back({"game", "임의 FEN 시작 PGN 과 무르기/다시", [](std::string& msg) {
        game::Game g;
        DOLUS_CHECK(g.start("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1"));
        DOLUS_CHECK(g.play(game::parse_move(g.pos(), "Kd7")));
        DOLUS_CHECK(g.play(game::parse_move(g.pos(), "e4")));
        const std::string pgn = g.pgn();
        DOLUS_CHECK_MSG(pgn.find("[FEN \"4k3/8/8/8/8/8/4P3/4K3 b - - 0 1\"]") != std::string::npos, pgn);
        DOLUS_CHECK_MSG(pgn.find("1... Kd7 2. e4 *") != std::string::npos, pgn);
        const std::string fen = g.pos().fen();
        DOLUS_CHECK(g.undo(5) == 2 && g.pos().fen() == g.start_fen());
        DOLUS_CHECK(g.redo(5) == 2 && g.pos().fen() == fen);
        DOLUS_CHECK(g.key_history().size() == 3);
        return true;
    }});

    // ================================================================ eval (HCE)
    t.push_back({"eval", "HCE 색 대칭: 차례 기준 hce(p) == hce(flip(p))", [](std::string& msg) {
        eval::PawnCache pc;
        for (const std::string& f : sample_fens()) {
            StateInfo sa, sb;
            Position a, b;
            DOLUS_CHECK_MSG(a.set(f, sa) && b.set(Position::flip_fen(f), sb), f);
            const Value va = eval::evaluate_hce(a, pc), vb = eval::evaluate_hce(b, pc);
            DOLUS_CHECK_MSG(va == vb, f + " : " + std::to_string(va) + " vs " + std::to_string(vb));
        }
        return true;
    }});

    t.push_back({"eval", "HCE 교환 성향: 색 대칭, 앞선 쪽은 기물이 줄수록 가점, 스위치 끄면 0", [](std::string& msg) {
        eval::PawnCache pc;
        const eval::HceWeights& w = eval::g_hceWeights;
        for (const std::string& f : sample_fens()) {
            StateInfo sa, sb;
            Position a, b;
            DOLUS_CHECK_MSG(a.set(f, sa) && b.set(Position::flip_fen(f), sb), f);
            const Value va = eval::evaluate_hce(a, pc, nullptr, w, true), vb = eval::evaluate_hce(b, pc, nullptr, w, true);
            DOLUS_CHECK_MSG(va == vb, f + " : " + std::to_string(va) + " vs " + std::to_string(vb));
        }
        // 백이 룩 하나 앞섬: 퀸이 남아 있을 때보다 퀸을 교환한 뒤의 가점이 크고, 색을 바꾸면 부호만 바뀐다
        auto term = [&](const char* fen) {
            StateInfo si;
            Position pos;
            pos.set(fen, si);
            eval::HceBreakdown bd;
            eval::evaluate_hce(pos, pc, &bd, w, true);
            return bd.exchange;
        };
        const Value withQ = term("3qk3/8/8/8/8/8/8/R2QK3 w - - 0 1");
        const Value noQ = term("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
        const Value blackUp = term("r3k3/8/8/8/8/8/8/4K3 w - - 0 1");
        DOLUS_CHECK_MSG(withQ > 0 && noQ > withQ && blackUp == -noQ,
                        std::to_string(withQ) + " " + std::to_string(noQ) + " " + std::to_string(blackUp));
        DOLUS_CHECK(noQ == Value(480 * 22 * w.exchangePct / 2400));  // D × (24 − phase)/24 × pct%
        StateInfo si;
        Position pos;
        pos.set("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", si);
        eval::HceBreakdown bd;
        DOLUS_CHECK(eval::evaluate_hce(pos, pc, &bd, w, true) - eval::evaluate_hce(pos, pc, nullptr, w, false) == noQ);
        eval::evaluate_hce(pos, pc, &bd, w, false);
        DOLUS_CHECK(bd.exchange == 0);
        return true;
    }});

    t.push_back({"eval", "HCE 분해 합 ≈ 총점, 폰 캐시 일관성", [](std::string& msg) {
        eval::PawnCache cached, tiny(1);
        for (const std::string& f : sample_fens()) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(f, si));
            eval::HceBreakdown bd;
            const Value vs = eval::evaluate_hce(pos, cached, &bd);
            const Value v = search::white_view(vs, pos.side_to_move());
            int sum = bd.exchange;  // 교환 성향 항 (기본 켬)
            for (int c = 0; c < eval::CAT_NB; ++c) {
                sum += bd.total[c];
                DOLUS_CHECK_MSG(std::abs(bd.total[c] - (bd.white[c] - bd.black[c])) <= 2, f);  // 배수·테이퍼 반올림
            }
            DOLUS_CHECK_MSG(std::abs(sum - v) <= eval::CAT_NB, f + " sum " + std::to_string(sum) + " v " + std::to_string(v));
            DOLUS_CHECK(bd.sum == v);
            DOLUS_CHECK_MSG(eval::evaluate_hce(pos, cached) == vs, f);  // 캐시 적중
            DOLUS_CHECK_MSG(eval::evaluate_hce(pos, tiny) == vs, f);    // 캐시 충돌
        }
        return true;
    }});

    t.push_back({"eval", "HCE 상식 검사", [](std::string& msg) {
        eval::PawnCache pc;
        auto ev = [&](const std::string& f) {
            StateInfo si;
            Position pos;
            pos.set(f, si);
            return eval::evaluate_hce(pos, pc);
        };
        const Value start = ev(StartFEN);
        DOLUS_CHECK_MSG(std::abs(start) <= 30, std::to_string(start));
        DOLUS_CHECK(ev("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") > 600);  // 흑 퀸 없음
        DOLUS_CHECK(ev("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1") < -150); // 백 나이트 없음
        DOLUS_CHECK(ev("4k3/8/8/8/8/8/PPPP4/4K3 w - - 0 1") > 200);
        DOLUS_CHECK(ev("4k3/P7/8/8/8/8/8/4K3 w - - 0 1") > ev("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"));  // 진행 통과폰
        return true;
    }});

    t.push_back({"eval", "NNUE 모드: 망 없으면 준비 안 됨, HCE/평가 차례 부호", [](std::string& msg) {
        NetGuard guard(nullptr, "");
        eval::EvalContext ctx;
        std::string why;
        ctx.mode = eval::EvalMode::NNUE;
        DOLUS_CHECK(!eval::eval_ready(ctx, &why) && !why.empty());
        ctx.mode = eval::EvalMode::HCE;
        DOLUS_CHECK(eval::eval_ready(ctx));
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", si));
        DOLUS_CHECK(eval::evaluate(pos, ctx) < 0);  // 흑 차례, 흑 퀸 없음 → 차례 기준 음수
        return true;
    }});


    // ================================================================ nnue
    t.push_back({"nnue", "파일 유틸: CRC-32, LE 입출력, 원자적 저장", [](std::string& msg) {
        const char* s9 = "123456789";
        DOLUS_CHECK(util::crc32(s9, 9) == 0xCBF43926u);
        util::BinWriter w;
        w.u8(0xAB);
        w.u16(0x1234);
        w.u32(0xDEADBEEF);
        w.u64(0x0123456789ABCDEFULL);
        w.i16(-2);
        w.i32(-123456);
        w.f32(1.5f);
        DOLUS_CHECK(w.data()[1] == 0x34 && w.data()[2] == 0x12);  // 리틀엔디언
        util::BinReader r(w.data());
        DOLUS_CHECK(r.u8() == 0xAB && r.u16() == 0x1234 && r.u32() == 0xDEADBEEF && r.u64() == 0x0123456789ABCDEFULL);
        DOLUS_CHECK(r.i16() == -2 && r.i32() == -123456 && r.f32() == 1.5f);
        DOLUS_CHECK(r.ok() && r.remaining() == 0);
        r.u8();
        DOLUS_CHECK(!r.ok());  // 범위 초과
        const std::string path = "runs/.unit_atomic.bin";
        DOLUS_CHECK(util::atomic_save(path, {1, 2, 3}));
        DOLUS_CHECK(util::atomic_save(path, {4, 5}));
        std::vector<uint8_t> cur, prev;
        DOLUS_CHECK(util::read_file(path, cur) && util::read_file(path + ".prev", prev));
        DOLUS_CHECK(cur == std::vector<uint8_t>({4, 5}) && prev == std::vector<uint8_t>({1, 2, 3}));
        DOLUS_CHECK(util::file_size(path) == 2);
        std::remove(path.c_str());
        std::remove((path + ".prev").c_str());
        return true;
    }});

    t.push_back({"nnue", "특징 인덱스: 관점 반전·캐슬링·앙파상", [](std::string& msg) {
        using namespace eval;
        for (int pc : {W_PAWN, W_KNIGHT, W_KING, B_PAWN, B_QUEEN, B_KING})
            for (int sq = 0; sq < 64; ++sq) {
                const Piece p = Piece(pc), q = make_piece(~color_of(p), type_of(p));
                DOLUS_CHECK(psq_index(BLACK, p, Square(sq)) == psq_index(WHITE, q, Square(sq ^ 56)));
                DOLUS_CHECK(psq_index(WHITE, p, Square(sq)) >= 0 && psq_index(WHITE, p, Square(sq)) < PSQ_FEATURES);
            }
        // 우리 기물은 0~383, 상대 기물은 384~767
        DOLUS_CHECK(psq_index(WHITE, W_KING, SQ_E1) < 384 && psq_index(BLACK, B_KING, SQ_E8) < 384);
        DOLUS_CHECK(psq_index(BLACK, B_KING, SQ_E8) == psq_index(WHITE, W_KING, SQ_E1));
        DOLUS_CHECK(castling_bits(WHITE, WHITE_OO | BLACK_OOO) == (1 | 8));
        DOLUS_CHECK(castling_bits(BLACK, WHITE_OO | BLACK_OOO) == (2 | 4));
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set(StartFEN, si));
        int idx[MAX_ACTIVE];
        DOLUS_CHECK(active_features(pos, WHITE, idx) == 36);  // 기물 32 + 캐슬링 4
        DOLUS_CHECK(pos.set("8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1", si));
        const int n = active_features(pos, BLACK, idx);
        DOLUS_CHECK(n == 5 && idx[n - 1] == ep_index(BLACK, 3));
        return true;
    }});

    t.push_back({"nnue", "증분(지연) 갱신 == 전체 재계산 (무작위 대국·null move)", [](std::string& msg) {
        using namespace eval;
        const auto net = test_network();
        util::Rng rng(424242);
        auto acc = std::make_unique<AccumulatorStack>();
        auto ref = std::make_unique<Accumulator>();
        int checked = 0;
        for (const std::string& fen : base_fens()) {
            for (int game = 0; game < 4; ++game) {
                std::vector<StateInfo> st(MAX_PLY + 2);
                Position pos;
                DOLUS_CHECK(pos.set(fen, st[0]));
                acc->reset(*net, pos, nullptr);
                std::vector<Move> line;
                for (int ply = 1; ply <= 80; ++ply) {
                    const MoveList<LEGAL> ml(pos);
                    // 가끔 한 수 무르기 (스택 pop 경로)
                    if (!line.empty() && rng.uniform(6) == 0) {
                        const Move u = line.back();
                        line.pop_back();
                        if (u == MOVE_NULL) pos.undo_null_move();
                        else pos.undo_move(u);
                        acc->pop();
                        --ply;
                        continue;
                    }
                    if (ml.size() == 0) break;
                    if (!pos.checkers() && rng.uniform(10) == 0) {
                        pos.do_null_move(st[line.size() + 1]);
                        line.push_back(MOVE_NULL);
                    } else {
                        const Move m = ml.begin()[rng.uniform(ml.size())].move;
                        pos.do_move(m, st[line.size() + 1]);
                        line.push_back(m);
                    }
                    acc->push(pos);
                    if (line.size() >= size_t(MAX_PLY)) break;
                    if (rng.uniform(3) != 0) continue;  // 평가하지 않는 노드 (지연 갱신 경로 확인)
                    const Accumulator& a = acc->top(*net, pos);
                    refresh(*net, pos, WHITE, *ref);
                    refresh(*net, pos, BLACK, *ref);
                    for (Color c : {WHITE, BLACK})
                        DOLUS_CHECK_MSG(std::equal(a.v[c], a.v[c] + HIDDEN, ref->v[c]), pos.fen());
                    DOLUS_CHECK(evaluate(*net, pos, *acc) == evaluate_full(*net, pos));
                    ++checked;
                }
            }
        }
        DOLUS_CHECK(checked > 300 && acc->updates() > 0);
        return true;
    }});

    t.push_back({"nnue", "루트 캐시: 비트보드 차이 반영 == 전체 재계산", [](std::string& msg) {
        using namespace eval;
        const auto net = test_network();
        RootCache cache;
        auto out = std::make_unique<Accumulator>();
        auto ref = std::make_unique<Accumulator>();
        const auto& fens = sample_fens();
        for (size_t i = 0; i < fens.size(); i += 7) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(fens[i], si));
            cache.build(*net, pos, *out);
            refresh(*net, pos, WHITE, *ref);
            refresh(*net, pos, BLACK, *ref);
            for (Color c : {WHITE, BLACK}) DOLUS_CHECK_MSG(std::equal(out->v[c], out->v[c] + HIDDEN, ref->v[c]), fens[i]);
        }
        DOLUS_CHECK(cache.hits() > 0);  // 같은 대국의 연속 포지션은 증분으로 만들어진다
        return true;
    }});

    t.push_back({"nnue", "색 반전 대칭: 반전 포지션의 차례 기준 평가가 같다", [](std::string& msg) {
        using namespace eval;
        const auto net = test_network();
        const auto& fens = sample_fens();
        for (size_t i = 0; i < fens.size(); i += 5) {
            StateInfo a, b;
            Position p, q;
            DOLUS_CHECK(p.set(fens[i], a));
            DOLUS_CHECK(q.set(Position::flip_fen(fens[i]), b));
            DOLUS_CHECK_MSG(evaluate_full(*net, p) == evaluate_full(*net, q), fens[i]);
        }
        return true;
    }});

    t.push_back({"nnue", "양자화 정수 경로 ≈ 부동소수 기준 (±2cp), int32/int64 경로 일치", [](std::string& msg) {
        using namespace eval;
        const auto net = test_network();
        auto wide = std::make_unique<Network>(*net);
        wide->dotFits32 = false;  // int64 경로 강제
        DOLUS_CHECK(net->dotFits32);
        const auto& fens = sample_fens();
        int nonzero = 0;
        for (size_t i = 0; i < fens.size(); i += 3) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(fens[i], si));
            const Value v = evaluate_full(*net, pos);
            const double f = float_reference_cp(*net, pos);
            DOLUS_CHECK_MSG(std::abs(v - f) <= 2.0, fens[i] + " int " + std::to_string(v) + " float " + std::to_string(f));
            DOLUS_CHECK(v == evaluate_full(*wide, pos));
            nonzero += v != 0;
        }
        DOLUS_CHECK(nonzero > 10);
        return true;
    }});

    t.push_back({"nnue", "파일 저장/불러오기 왕복, 손상·구조 불일치 거부", [](std::string& msg) {
        using namespace eval;
        const auto net = test_network(99);
        const std::string path = "runs/.unit_test.nnue";
        DOLUS_CHECK(save_network(*net, path));
        DOLUS_CHECK(util::file_size(path) == int64_t(NNUE_FILE_SIZE));
        std::string err;
        auto back = load_network(path, &err);
        DOLUS_CHECK_MSG(back != nullptr, err);
        DOLUS_CHECK(serialize(*back) == serialize(*net));
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set(base_fens()[1], si));
        DOLUS_CHECK(evaluate_full(*back, pos) == evaluate_full(*net, pos));
        auto bytes = serialize(*net);
        auto tmp = std::make_unique<Network>();
        {   // 가중치 1바이트 손상 → 체크섬
            auto b = bytes;
            b[1000] ^= 0x10;
            DOLUS_CHECK(!deserialize(b, *tmp, &err) && err.find("체크섬") != std::string::npos);
        }
        {   // magic
            auto b = bytes;
            b[0] = 'X';
            DOLUS_CHECK(!deserialize(b, *tmp, &err));
        }
        {   // 은닉 크기 다름 (헤더만 고치고 체크섬은 다시 맞춤)
            auto b = bytes;
            b[16] ^= 1;
            const uint32_t c = util::crc32(b.data(), b.size() - 4);
            for (int k = 0; k < 4; ++k) b[b.size() - 4 + k] = uint8_t(c >> (8 * k));
            DOLUS_CHECK(!deserialize(b, *tmp, &err) && err.find("구조") != std::string::npos);
        }
        {   // 잘린 파일
            auto b = bytes;
            b.resize(b.size() - 10);
            DOLUS_CHECK(!deserialize(b, *tmp, &err));
        }
        DOLUS_CHECK(load_network("runs/.no_such.nnue", &err) == nullptr);
        std::remove(path.c_str());
        return true;
    }});

    t.push_back({"nnue", "탐색 연동: NNUE·hybrid 모드 탐색, 망 교체 시 TT 초기화, 2쓰레드", [](std::string& msg) {
        NetGuard guard(test_network());
        search::Engine e;
        search::EngineOptions o = e.options();
        o.eval_mode = eval::EvalMode::NNUE;
        o.threads = 1;
        o.hash_mb = 8;
        e.set_options(o);
        std::string why;
        DOLUS_CHECK_MSG(e.ready(&why), why);
        search::SearchLimits lim;
        lim.depth = 7;
        auto r = e.go(base_fens()[1], {}, lim);
        DOLUS_CHECK_MSG(r.ok && r.best != MOVE_NONE, r.error);
        // 같은 탐색을 다시 하면 결과가 같다 (결정성; TT 는 이번엔 유지되므로 노드 수는 다를 수 있다)
        e.clear_hash();
        auto r2 = e.go(base_fens()[1], {}, lim);
        DOLUS_CHECK(r2.best == r.best && r2.stats.nodes == r.stats.nodes);
        // 망 교체 → 다음 go 에서 TT 비움 (hashfull 0 에서 다시 시작)
        DOLUS_CHECK(e.hashfull() >= 0);
        eval::set_network(test_network(5), "<test5>");
        auto r3 = e.go(base_fens()[1], {}, lim);
        DOLUS_CHECK(r3.ok);
        eval::set_network(test_network(), "<test>");
        e.clear_hash();
        auto r4 = e.go(base_fens()[1], {}, lim);
        DOLUS_CHECK(r4.best == r.best && r4.stats.nodes == r.stats.nodes);  // 원래 망으로 돌아오면 같은 탐색
        // hybrid
        o.eval_mode = eval::EvalMode::HYBRID;
        e.set_options(o);
        auto r5 = e.go(StartFEN, {}, lim);
        DOLUS_CHECK(r5.ok && r5.best != MOVE_NONE);
        // 2 쓰레드 (각 쓰레드의 accumulator 스택이 독립)
        o.eval_mode = eval::EvalMode::NNUE;
        o.threads = 2;
        e.set_options(o);
        lim.depth = 8;
        auto r6 = e.go(base_fens()[5], {}, lim);
        DOLUS_CHECK(r6.ok && r6.best != MOVE_NONE);
        return true;
    }});

    // ================================================================ search
    auto run_search = [](const std::string& fen, search::SearchLimits lim) {
        search::Engine e;
        search::EngineOptions o = e.options();
        o.eval_mode = eval::EvalMode::HCE;
        o.hash_mb = 4;
        e.set_options(o);
        return e.go(fen, {}, lim);
    };

    t.push_back({"search", "메이트 탐지 (1수·2수, 색 반전 포함)", [run_search](std::string& msg) {
        struct Case { const char* fen; const char* best; Value score; };
        const Case cases[] = {
            {"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8", mate_in(1)},
            {"3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "d8d1", mate_in(1)},
            {"k7/8/2K5/8/8/8/8/7R w - - 0 1", nullptr, mate_in(3)},
            {"7r/8/8/8/8/2k5/8/K7 b - - 0 1", nullptr, mate_in(3)},
        };
        for (const Case& c : cases) {
            search::SearchLimits lim;
            lim.depth = 6;
            const search::SearchResult r = run_search(c.fen, lim);
            DOLUS_CHECK_MSG(r.ok, r.error);
            DOLUS_CHECK_MSG(r.score_stm == c.score, std::string(c.fen) + " score " + std::to_string(r.score_stm));
            if (c.best) DOLUS_CHECK_MSG(game::to_uci(r.best) == c.best, std::string(c.fen) + " " + game::to_uci(r.best));
            const bool whiteToMove = std::string(c.fen).find(" w ") != std::string::npos;
            DOLUS_CHECK(r.stm == (whiteToMove ? WHITE : BLACK));
        }
        return true;
    }});

    t.push_back({"search", "기법 스위치 프리셋: 기본(v4) iir·see 켬, v3 = iir·see 이전, v1·v2 Phase 2 끔, 이름 스위치", [](std::string& msg) {
        const search::SearchFeatures d, v3 = search::SearchFeatures::v3(), v2 = search::SearchFeatures::v2(),
                                     v1 = search::SearchFeatures::v1();
        DOLUS_CHECK(d.rfp && d.iir && d.lmp && d.futility && d.see_prune);
        DOLUS_CHECK(v3.rfp && !v3.iir && v3.lmp && v3.futility && !v3.see_prune);
        for (const auto& f : {v2, v1}) DOLUS_CHECK(!f.rfp && !f.iir && !f.lmp && !f.futility && !f.see_prune);
        DOLUS_CHECK(v2.null_move && v2.lmr && !v1.null_move && !v1.lmr);
        search::SearchFeatures f = v3;
        DOLUS_CHECK(f.set_phase2("iir", true) && f.set_phase2("see", true) && f.iir && f.see_prune);
        DOLUS_CHECK(!f.set_phase2("trap", true) && !f.set_phase2("xyz", true));
        DOLUS_CHECK(f.set_phase2("asp", false) && f.set_phase2("nmp", false) && f.set_phase2("lmr", false) && f.set_phase2("history", false)
                    && f.set_phase2("checkext", false) && !f.aspiration && !f.null_move && !f.lmr && !f.history && !f.check_ext);
        return true;
    }});

    t.push_back({"search", "제한 준수 (깊이·노드) + 합법 최선수", [run_search](std::string& msg) {
        for (const std::string& f : base_fens()) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(f, si));
            if (!has_legal_move(pos)) continue;
            search::SearchLimits d;
            d.depth = 3;
            search::SearchResult r = run_search(f, d);
            DOLUS_CHECK_MSG(r.ok && r.last.depth == 3, f + " depth " + std::to_string(r.last.depth));
            DOLUS_CHECK_MSG(MoveList<LEGAL>(pos).contains(r.best), f);
            search::SearchLimits n;
            n.nodes = 5000;
            r = run_search(f, n);
            DOLUS_CHECK_MSG(r.ok && r.stats.nodes <= 5000, f + " nodes " + std::to_string(r.stats.nodes));
            DOLUS_CHECK_MSG(MoveList<LEGAL>(pos).contains(r.best), f);
        }
        return true;
    }});

    t.push_back({"search", "둘 수 없는 루트·NNUE 미준비 거부·수순 재생", [](std::string& msg) {
        search::Engine e;
        search::EngineOptions o = e.options();
        o.hash_mb = 4;
        e.set_options(o);
        search::SearchLimits lim;
        lim.depth = 2;
        search::SearchResult r = e.go(StartFEN, {}, lim);
        DOLUS_CHECK(!r.ok && !r.error.empty());  // 기본 NNUE, 망 없음
        o.eval_mode = eval::EvalMode::HCE;
        e.set_options(o);
        r = e.go("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", {}, lim);  // 스테일메이트
        DOLUS_CHECK(r.best == MOVE_NONE);
        r = e.go("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", {}, lim);   // 메이트당함
        DOLUS_CHECK(r.best == MOVE_NONE && r.score_stm == -VALUE_MATE);
        // 수순 재생: 바보 메이트 직전에서 Qh4# 찾기
        StateInfo s0, s1, s2;
        Position p;
        p.set(StartFEN, s0);
        std::vector<Move> mv;
        for (const char* s : {"f3", "e5", "g4"}) {
            const Move m = game::parse_move(p, s);
            mv.push_back(m);
            static std::deque<StateInfo> keep;
            keep.emplace_back();
            p.do_move(m, keep.back());
        }
        r = e.go(StartFEN, mv, lim);
        DOLUS_CHECK_MSG(game::to_uci(r.best) == "d8h4" && r.score_stm == mate_in(1), game::to_uci(r.best));
        return true;
    }});

    t.push_back({"search", "무한 분석도 메이트 증명 시 중단", [run_search](std::string& msg) {
        search::SearchLimits lim;
        lim.infinite = true;
        const search::SearchResult r = run_search("k7/8/2K5/8/8/8/8/7R w - - 0 1", lim);
        DOLUS_CHECK(r.ok && r.score_stm == mate_in(3));
        DOLUS_CHECK_MSG(r.last.depth <= 4, "depth " + std::to_string(r.last.depth));
        return true;
    }});

    t.push_back({"search", "MovePicker: 합법수를 정확히 한 번씩 (TT·킬러·카운터 임의 지정)", [](std::string& msg) {
        util::Rng rng(7);
        search::HistoryTables hist;
        hist.clear();
        for (const std::string& f : sample_fens()) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(f, si));
            MoveList<LEGAL> legal(pos);
            std::vector<Move> all(legal.begin() == legal.end() ? 0 : legal.size());
            for (size_t i = 0; i < legal.size(); ++i) all[i] = legal.begin()[i].move;
            auto pick = [&]() -> Move {  // 합법수, 다른 포지션의 수, 쓰레기 값 섞기
                const uint64_t k = rng.uniform(4);
                if (k == 0 && !all.empty()) return all[rng.uniform(all.size())];
                if (k == 1) return Move(rng.uniform(65536));
                return MOVE_NONE;
            };
            for (int trial = 0; trial < 3; ++trial) {
                for (int h = 0; h < 50; ++h)
                    hist.butterfly.update(pos.side_to_move(), Move(rng.uniform(4096)), int(rng.uniform(3000)) - 1500);
                for (int mode = 0; mode < 2; ++mode) {  // 히스토리 사용/미사용
                    search::MovePicker mp(pos, pick(), mode ? &hist : nullptr, pick(), pick(), pick());
                    std::set<Move> seen;
                    for (Move m; (m = mp.next_move()) != MOVE_NONE;) {
                        DOLUS_CHECK_MSG(pos.is_pseudo_legal(m), f + " " + move_to_uci(m));
                        DOLUS_CHECK_MSG(seen.insert(m).second, f + " 중복 " + move_to_uci(m));
                    }
                    std::set<Move> legalSet;
                    for (Move m : seen)
                        if (pos.is_legal(m)) legalSet.insert(m);
                    if (legalSet != std::set<Move>(all.begin(), all.end())) {
                        std::string d;
                        for (Move m : all) if (!legalSet.count(m)) d += " 누락 " + move_to_uci(m);
                        for (Move m : legalSet) if (std::find(all.begin(), all.end(), m) == all.end()) d += " 추가 " + move_to_uci(m);
                        msg = f + d;
                        return false;
                    }
                }
                // QS: 체크 중이면 회피 전부, 아니면 CAPTURES 와 같은 집합
                search::MovePicker qp(pos, pick(), &hist);
                std::set<Move> qs;
                for (Move m; (m = qp.next_move()) != MOVE_NONE;) DOLUS_CHECK_MSG(qs.insert(m).second, f);
                std::set<Move> expect;
                if (pos.checkers()) {
                    for (const ExtMove& em : MoveList<EVASIONS>(pos)) expect.insert(em.move);
                } else {
                    for (const ExtMove& em : MoveList<CAPTURES>(pos)) expect.insert(em.move);
                }
                DOLUS_CHECK_MSG(qs == expect, f);
            }
        }
        return true;
    }});

    t.push_back({"search", "히스토리 gravity 범위, SPRT 판정 방향", [](std::string& msg) {
        int16_t e = 0;
        for (int i = 0; i < 1000; ++i) search::history_update(e, 1600);
        DOLUS_CHECK(e > 0 && e <= search::HISTORY_MAX);
        for (int i = 0; i < 1000; ++i) search::history_update(e, -1600);
        DOLUS_CHECK(e < 0 && e >= -search::HISTORY_MAX);
        game::SprtState st;
        st.w = 300; st.d = 100; st.l = 100;
        DOLUS_CHECK(st.decide() == 1 && st.elo() > 100);
        st.w = 100; st.d = 100; st.l = 300;
        DOLUS_CHECK(st.decide() == -1 && st.elo() < -100);
        st.w = 3; st.d = 2; st.l = 3;
        DOLUS_CHECK(st.decide() == 0 && std::abs(st.elo()) < 1e-6);
        return true;
    }});

    t.push_back({"search", "v1 스위치(모든 M5 기법 끔)도 메이트·합법수 정상", [](std::string& msg) {
        search::Engine e;
        search::EngineOptions o = e.options();
        o.eval_mode = eval::EvalMode::HCE;
        o.hash_mb = 4;
        o.features = search::SearchFeatures::v1();
        e.set_options(o);
        search::SearchLimits lim;
        lim.depth = 4;
        const search::SearchResult r = e.go("k7/8/2K5/8/8/8/8/7R w - - 0 1", {}, lim);
        DOLUS_CHECK(r.ok && r.score_stm == mate_in(3));
        return true;
    }});

    t.push_back({"search", "벤치 결정성 (같은 입력 → 같은 노드 수)", [](std::string& msg) {
        std::ostringstream o1, o2;
        const std::string path = std::ifstream("data/bench.epd").good() ? "data/bench.epd" : "../data/bench.epd";
        const BenchResult a = run_bench(5, path, o1, false), b = run_bench(5, path, o2, false);
        DOLUS_CHECK_MSG(a.ok && b.ok && a.nodes == b.nodes, o1.str());
        return true;
    }});

    t.push_back({"smp", "Lazy SMP: 합법 최선수·메이트·노드 제한·외부 중단", [](std::string& msg) {
        search::Engine e;
        search::EngineOptions o = e.options();
        o.eval_mode = eval::EvalMode::HCE;
        o.hash_mb = 8;
        o.threads = 3;
        e.set_options(o);
        DOLUS_CHECK(e.threads() == 3);
        for (const std::string& f : base_fens()) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(f, si));
            if (!has_legal_move(pos)) continue;
            search::SearchLimits lim;
            lim.depth = 7;
            const search::SearchResult r = e.go(f, {}, lim);
            DOLUS_CHECK_MSG(r.ok && MoveList<LEGAL>(pos).contains(r.best), f);
            DOLUS_CHECK(r.stats.per_thread_nodes.size() == 3);
            uint64_t sum = 0;
            for (uint64_t n : r.stats.per_thread_nodes) sum += n;
            DOLUS_CHECK(sum == r.stats.nodes);
        }
        search::SearchLimits deep;  // 충분히 긴 탐색에서는 헬퍼도 일한다
        deep.depth = 10;
        search::SearchResult rd = e.go(StartFEN, {}, deep);
        DOLUS_CHECK(rd.stats.per_thread_nodes[1] > 0 && rd.stats.per_thread_nodes[2] > 0);
        search::SearchLimits m;
        m.depth = 8;
        search::SearchResult r = e.go("k7/8/2K5/8/8/8/8/7R w - - 0 1", {}, m);
        // 공유 TT 를 쓰는 Lazy SMP 는 비결정적이라, CPU 가 바쁠 때 고정 깊이에서 조금 긴 메이트(5 ply)를 보고할 수 있다
        DOLUS_CHECK_MSG(r.score_stm >= mate_in(5), std::to_string(r.score_stm));
        r = e.go("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", {}, m);
        DOLUS_CHECK(game::to_uci(r.best) == "d1d8" && r.score_stm == mate_in(1));
        search::SearchLimits n;
        n.nodes = 50000;
        r = e.go(StartFEN, {}, n);
        // 헬퍼는 중단 플래그를 확인하기 전까지 조금 더 탐색한다. CPU 가 바쁘면 그 간격이 길어져 여유를 5% 둔다
        DOLUS_CHECK_MSG(r.stats.nodes <= 52500, "nodes " + std::to_string(r.stats.nodes));
        search::SearchLimits inf;
        inf.infinite = true;
        int polls = 0;
        r = e.go(StartFEN, {}, inf, {}, [&] { return ++polls > 20; });  // 약 2만 노드 뒤 외부 중단
        DOLUS_CHECK(r.ok && r.best != MOVE_NONE);
        return true;
    }});

    t.push_back({"smp", "근사 최선수 랜덤 선택: 끔·후보 범위·ply 상한·메이트 유지", [](std::string& msg) {
        search::Engine e;
        search::EngineOptions o = e.options();
        o.eval_mode = eval::EvalMode::HCE;
        o.hash_mb = 8;
        o.random_seed = 12345;
        e.set_options(o);
        search::SearchLimits lim;
        lim.depth = 5;
        // 끔: 원래 최선수
        search::SearchResult r = e.go(StartFEN, {}, lim);
        DOLUS_CHECK(r.stats.chosen == r.stats.original_best && r.stats.candidates == 1);
        // 켬: 여러 번 두면 최선수가 아닌 수도 나온다. 고른 수의 점수는 최선 − margin 이상
        o.selection.random_margin_cp = 100;
        o.selection.random_max_candidates = 4;
        o.selection.verify_budget_pct = 100;
        e.set_options(o);
        std::set<Move> chosen;
        for (int i = 0; i < 12; ++i) {
            e.clear_hash();
            r = e.go(StartFEN, {}, lim);
            StateInfo si;
            Position pos;
            pos.set(StartFEN, si);
            DOLUS_CHECK(MoveList<LEGAL>(pos).contains(r.best));
            DOLUS_CHECK(r.stats.candidates >= 1 && r.stats.candidates <= 4);
            chosen.insert(r.best);
        }
        DOLUS_CHECK_MSG(chosen.size() >= 2, "고른 수 종류 " + std::to_string(chosen.size()));
        // weighted 모드도 동작
        o.selection.weighted = true;
        e.set_options(o);
        r = e.go(StartFEN, {}, lim);
        DOLUS_CHECK(r.ok && r.best != MOVE_NONE);
        // ply 상한: 시작 포지션 이후 ply 가 상한 이상이면 랜덤 없음
        o.selection.weighted = false;
        o.selection.random_until_ply = 2;
        e.set_options(o);
        StateInfo s0;
        Position p0;
        p0.set(StartFEN, s0);
        std::vector<Move> mv = {game::parse_move(p0, "e4")};
        StateInfo s1;
        p0.do_move(mv[0], s1);
        mv.push_back(game::parse_move(p0, "e5"));
        r = e.go(StartFEN, mv, lim);
        DOLUS_CHECK(r.stats.candidates == 1 && r.stats.chosen == r.stats.original_best);
        // 메이트 수순은 바꾸지 않는다
        o.selection.random_until_ply = 0;
        e.set_options(o);
        lim.depth = 4;
        r = e.go("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", {}, lim);
        DOLUS_CHECK(game::to_uci(r.best) == "d1d8");
        return true;
    }});

    t.push_back({"search", "TT 메이트 점수 왕복", [](std::string& msg) {
        for (int ply = 0; ply < 60; ply += 7)
            for (Value v : {Value(0), Value(123), Value(-456), mate_in(5 + ply), mated_in(8 + ply)}) {
                DOLUS_CHECK(search::value_from_tt(search::value_to_tt(v, ply), ply) == v);
            }
        return true;
    }});



    // ================================================================ Chess960
    t.push_back({"rules", "Chess960: 960개 시작 배치 생성·FEN 왕복·캐슬링 권리", [](std::string& msg) {
        DOLUS_CHECK(game::chess960_fen(518) == StartFEN);
        std::set<std::string> seen;
        for (int n = 0; n < 960; ++n) {
            const std::string fen = game::chess960_fen(n);
            seen.insert(fen.substr(0, 8));
            StateInfo si, si2;
            Position pos, again;
            DOLUS_CHECK_MSG(pos.set(fen, si), fen);
            DOLUS_CHECK(pos.castling_rights() == ANY_CASTLING);
            const bool standardCastle = pos.king_square(WHITE) == SQ_E1 && pos.castling_rook_square(WHITE_OO) == SQ_H1
                                     && pos.castling_rook_square(WHITE_OOO) == SQ_A1;
            DOLUS_CHECK(pos.is_chess960() == !standardCastle);
            const Square k = pos.king_square(WHITE);
            DOLUS_CHECK(file_of(pos.castling_rook_square(WHITE_OOO)) < file_of(k) && file_of(k) < file_of(pos.castling_rook_square(WHITE_OO)));
            DOLUS_CHECK(popcount(pos.pieces(WHITE, BISHOP) & DarkSquares) == 1);
            DOLUS_CHECK(again.set(pos.fen(), si2) && again.fen() == pos.fen() && again.key() == pos.key());
            DOLUS_CHECK(perft(pos, 2) == 400 || n != 518);
        }
        DOLUS_CHECK(seen.size() == 960);
        return true;
    }});

    t.push_back({"rules", "Chess960: 안쪽 룩(Shredder)·킹 제자리 캐슬·룩이 비켜 열리는 체크·색 반전", [](std::string& msg) {
        auto legal_castles = [](const Position& pos) {
            std::vector<Move> v;
            for (const ExtMove& em : MoveList<LEGAL>(pos))
                if (is_castle(em.move)) v.push_back(em.move);
            return v;
        };
        {   // 안쪽 룩(e1)에 대한 킹사이드 권리: FEN 은 파일 문자 E 로 나온다
            StateInfo si, s2;
            Position pos;
            DOLUS_CHECK(pos.set("3k4/8/8/8/8/8/8/RK2R2R w E - 0 1", si));
            DOLUS_CHECK(pos.castling_rights() == WHITE_OO && pos.castling_rook_square(WHITE_OO) == SQ_E1);
            DOLUS_CHECK_MSG(pos.fen() == "3k4/8/8/8/8/8/8/RK2R2R w E - 0 1", pos.fen());
            const auto cs = legal_castles(pos);
            DOLUS_CHECK(cs.size() == 1 && from_sq(cs[0]) == SQ_B1 && to_sq(cs[0]) == SQ_G1);
            const Key k0 = pos.key();
            pos.do_move(cs[0], s2);
            DOLUS_CHECK(pos.piece_on(SQ_G1) == W_KING && pos.piece_on(SQ_F1) == W_ROOK && pos.piece_on(SQ_H1) == W_ROOK);
            DOLUS_CHECK(pos.empty(SQ_B1) && pos.empty(SQ_E1) && pos.castling_rights() == 0 && pos.pos_is_ok());
            pos.undo_move(cs[0]);
            DOLUS_CHECK(pos.key() == k0 && pos.fen() == "3k4/8/8/8/8/8/8/RK2R2R w E - 0 1");
            DOLUS_CHECK(game::to_san(pos, cs[0]) == "O-O" && game::parse_move(pos, "O-O") == cs[0]);
            DOLUS_CHECK(game::parse_move(pos, "b1e1") == cs[0]);  // UCI_Chess960 표기 (킹 → 룩 칸)
        }
        {   // 킹이 이미 g1: 킹은 제자리, 룩 h1 → f1
            StateInfo si, s2;
            Position pos;
            DOLUS_CHECK(pos.set("4k3/8/8/8/8/8/8/6KR w H - 0 1", si));
            const auto cs = legal_castles(pos);
            DOLUS_CHECK(cs.size() == 1 && from_sq(cs[0]) == SQ_G1 && to_sq(cs[0]) == SQ_G1);
            DOLUS_CHECK(pos.is_pseudo_legal(cs[0]) && game::parse_move(pos, "g1h1") == cs[0]);
            pos.do_move(cs[0], s2);
            DOLUS_CHECK(pos.piece_on(SQ_G1) == W_KING && pos.piece_on(SQ_F1) == W_ROOK && pos.empty(SQ_H1) && pos.pos_is_ok());
            pos.undo_move(cs[0]);
            DOLUS_CHECK(pos.piece_on(SQ_H1) == W_ROOK && pos.pos_is_ok());
        }
        {   // 룩 b1 이 비키면 a1 의 흑 룩이 c1 킹을 친다 → 퀸사이드 캐슬 불가
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set("4k3/8/8/8/8/8/8/rRK5 w B - 0 1", si));
            DOLUS_CHECK(pos.castling_rights() == WHITE_OOO && !pos.checkers());
            DOLUS_CHECK(legal_castles(pos).empty());
            // 흑 룩이 없으면 가능 (킹 c1 제자리, 룩 b1 → d1)
            DOLUS_CHECK(pos.set("4k3/8/8/8/8/8/8/1RK5 w B - 0 1", si));
            const auto cs = legal_castles(pos);
            DOLUS_CHECK(cs.size() == 1 && to_sq(cs[0]) == SQ_C1);
            DOLUS_CHECK(pos.gives_check(cs[0]) == false);
        }
        {   // 캐슬로 룩이 체크 (디스커버드 포함)
            StateInfo si, s2;
            Position pos;
            DOLUS_CHECK(pos.set("5k2/8/8/8/8/8/8/1K5R w H - 0 1", si));
            const auto cs = legal_castles(pos);
            DOLUS_CHECK(cs.size() == 1 && pos.gives_check(cs[0]));
            pos.do_move(cs[0], s2);
            DOLUS_CHECK(pos.checkers() == square_bb(SQ_F1));
        }
        // 색 반전: 같은 perft
        for (const char* f : {"3k4/8/8/8/8/8/8/RK2R2R w E - 0 1", "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9"}) {
            StateInfo a, b;
            Position p, q;
            DOLUS_CHECK(p.set(f, a) && q.set(Position::flip_fen(f), b));
            DOLUS_CHECK_MSG(perft(p, 3) == perft(q, 3), Position::flip_fen(f));
        }
        // 학습 시작: start_mix = 1 이면 모두 960 시작 + 8수, 대부분 캐슬링 권리가 남는다
        game::RandomPosConfig cfg;
        cfg.start_mix = 1.0;
        util::Rng rng(8);
        int withCastle = 0;
        for (int i = 0; i < 200; ++i) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(game::random_start_fen(rng, cfg), si));
            withCastle += pos.castling_rights() != 0;
        }
        DOLUS_CHECK(withCastle > 150);
        return true;
    }});

    // ================================================================ train (M8)
    t.push_back({"train", "무작위 포지션: 프로필별 규칙 검사, 시드 재현", [](std::string& msg) {
        for (auto prof : {game::MaterialProfile::UNIFORM, game::MaterialProfile::GAME_LIKE, game::MaterialProfile::BALANCED}) {
            game::RandomPosConfig cfg;
            cfg.profile = prof;
            util::Rng rng(1234);
            int castles = 0, checks = 0;
            for (int i = 0; i < 1500; ++i) {
                StateInfo si;
                Position pos;
                DOLUS_CHECK(game::generate_random_position(rng, cfg, pos, si));
                std::string why;
                DOLUS_CHECK_MSG(game::validate_position(pos, cfg, &why), why);
                if (prof == game::MaterialProfile::BALANCED) {
                    int v[2] = {0, 0};
                    for (Color c : {WHITE, BLACK})
                        for (int pt = PAWN; pt <= QUEEN; ++pt) v[c] += pos.count(c, PieceType(pt)) * PieceValue[pt];
                    DOLUS_CHECK(std::abs(v[0] - v[1]) <= cfg.max_material_diff);
                }
                castles += pos.castling_rights() != 0;
                checks += pos.checkers() != 0;
            }
            DOLUS_CHECK(checks > 0);
            (void)castles;  // 킹·룩이 제자리일 확률이 낮아 캐슬링 권리는 드물다 (start_mix 로 보완)
        }
        game::RandomPosConfig cfg;
        util::Rng a(99), b(99);
        for (int i = 0; i < 20; ++i) DOLUS_CHECK(game::random_start_fen(a, cfg) == game::random_start_fen(b, cfg));
        cfg.start_mix = 1.0;
        DOLUS_CHECK(game::random_start_fen(a, cfg) != StartFEN);
        return true;
    }});

    t.push_back({"train", "PackedSample: 40바이트 왕복, 포지션 복원, 특징 == 엔진 특징", [](std::string& msg) {
        const auto& fens = sample_fens();
        for (size_t i = 0; i < fens.size(); i += 3) {
            StateInfo si, si2;
            Position pos, back;
            DOLUS_CHECK(pos.set(fens[i], si));
            train::PackedSample s = train::pack(pos);
            s.result = -1;
            s.plies_to_end = 77;
            s.search_score = -1234;
            s.hce = 321;
            s.hce_prev_own = -5;
            s.ply = 40;
            uint8_t buf[train::PackedSample::BYTES];
            s.write(buf);
            train::PackedSample r;
            r.read(buf);
            DOLUS_CHECK(r == s && r.result == -1 && r.search_score == -1234 && r.hce_prev_own == -5 && r.plies_to_end == 77);
            DOLUS_CHECK(train::unpack(r, back, si2));
            auto head = [](const std::string& f) {  // 보드·차례·캐슬링·앙파상·50수
                std::istringstream ss(f);
                std::string a, b, c, d, e;
                ss >> a >> b >> c >> d >> e;
                return a + b + c + d + e;
            };
            DOLUS_CHECK_MSG(head(back.fen()) == head(pos.fen()), pos.fen() + " / " + back.fen());
            int us[eval::MAX_ACTIVE], th[eval::MAX_ACTIVE], eu[eval::MAX_ACTIVE], et[eval::MAX_ACTIVE];
            int nu, nt;
            train::sample_features(r, false, us, nu, th, nt);
            const int n1 = eval::active_features(pos, pos.side_to_move(), eu);
            const int n2 = eval::active_features(pos, ~pos.side_to_move(), et);
            std::sort(us, us + nu), std::sort(eu, eu + n1), std::sort(th, th + nt), std::sort(et, et + n2);
            DOLUS_CHECK(nu == n1 && nt == n2 && std::equal(us, us + nu, eu) && std::equal(th, th + nt, et));
        }
        return true;
    }});

    t.push_back({"train", "데이터 파일: 게임 단위 덧붙이기, 꼬리 잘림 복구", [](std::string& msg) {
        const std::string path = "runs/.unit_data.bin";
        std::remove(path.c_str());
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set(base_fens()[1], si));
        std::vector<train::PackedSample> game(5, train::pack(pos));
        for (int i = 0; i < 5; ++i) { game[i].ply = uint16_t(i); game[i].plies_to_end = uint16_t(5 - i); }
        {
            train::DataWriter w;
            DOLUS_CHECK(w.open_append(path) && w.append_game(game) && w.append_game(game) && w.sync());
            DOLUS_CHECK(w.committed_count() == 10);
        }
        {   // 덜 쓴 레코드(17바이트) 흉내
            FILE* f = std::fopen(path.c_str(), "ab");
            const char junk[17] = {};
            std::fwrite(junk, 1, 17, f);
            std::fclose(f);
        }
        std::vector<train::PackedSample> v;
        DOLUS_CHECK(train::read_samples(path, v) && v.size() == 10 && v[7].ply == 2);
        {   // 게임 경계: 남은 수가 줄지 않으면 새 게임 (검증 세트를 게임 단위로 나눌 때 사용)
            const auto gi = train::game_index(v);
            DOLUS_CHECK(gi[0] == 0 && gi[4] == 0 && gi[5] == 1 && gi[9] == 1);
        }
        DOLUS_CHECK(train::truncate_to(path, 5) && train::sample_count(path) == 5);
        DOLUS_CHECK(util::file_size(path) == 5 * 40);
        std::remove(path.c_str());
        return true;
    }});

    t.push_back({"train", "조용한 샘플 판정(재료 QS), 코사인 학습률, 설정 키 해시", [](std::string& msg) {
        struct Q { const char* fen; int gain; bool noisy; };
        const Q qs[] = {
            {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, false},
            {"4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 950, true},           // 지키지 않은 퀸
            {"4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1", 0, false},          // 폰이 지키는 폰: SEE < 0 이라 안 잡는다
            {"4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", 100, true},           // 폰 교환 이득 100 > 60
            {"4k3/8/8/8/1b6/8/8/4K3 w - - 0 1", 0, true},               // 체크 중
            {"4k3/8/2p5/3n4/4P3/8/8/4K3 w - - 0 1", 0, false},          // N 잡으면 폰이 되잡음: 310 − 100 = 210
        };
        for (const Q& q : qs) {
            StateInfo si;
            Position pos;
            DOLUS_CHECK(pos.set(q.fen, si));
            const Key k = pos.key();
            const int g = train::material_qs_gain(pos);
            if (std::string(q.fen).find("3n4") != std::string::npos) {
                DOLUS_CHECK_MSG(g == 210, std::to_string(g));
                DOLUS_CHECK(train::is_noisy(pos, 60) && !train::is_noisy(pos, 300));
                continue;
            }
            DOLUS_CHECK_MSG(g == q.gain, std::string(q.fen) + ": " + std::to_string(g));
            DOLUS_CHECK(train::is_noisy(pos, 60) == q.noisy && pos.key() == k);
        }
        train::TrainConfig c;
        c.lr = 1e-3;
        c.lr_min = 5e-5;
        c.lr_cosine_gens = 100;
        c.lr_schedule = train::LrSchedule::COSINE;
        DOLUS_CHECK(std::abs(c.lr_at_gen(0) - 1e-3) < 1e-12 && std::abs(c.lr_at_gen(100) - 5e-5) < 1e-12);
        DOLUS_CHECK(std::abs(c.lr_at_gen(50) - (5e-5 + 0.5 * 9.5e-4)) < 1e-12 && c.lr_at_gen(400) == c.lr_at_gen(100));
        DOLUS_CHECK(c.lr_at_gen(30) > c.lr_at_gen(31));
        // warmcos: warmup 5 (1e-3 의 1/5 … 5/5), 이후 cosine, 200 세대마다 반복. 전환 세대(stage_start)부터 센다
        c.lr_schedule = train::LrSchedule::WARM_COSINE;
        c.lr_warmup_gens = 5;
        c.lr_cycle_gens = 200;
        c.lr_cycle_decay = 0.5;
        DOLUS_CHECK(std::abs(c.lr_at_gen(4) - 1e-3) < 1e-12 && c.lr_at_gen(0) < c.lr_at_gen(1) && c.lr_at_gen(0) > 5e-5);
        DOLUS_CHECK(c.lr_at_gen(5) == c.lr_at_gen(4) && c.lr_at_gen(100) < 6e-4 && c.lr_at_gen(199) < 6e-5 && c.lr_at_gen(199) >= 5e-5);
        // 주기마다 최고값 × lr_cycle_decay(0.5), 하한 lr_min
        DOLUS_CHECK(std::abs(c.lr_at_gen(204) - 5e-4) < 1e-12 && std::abs(c.lr_at_gen(404) - 2.5e-4) < 1e-12);
        DOLUS_CHECK(c.lr_at_gen(200) < c.lr_at_gen(0) && c.lr_at_gen(4000) == 5e-5 && c.lr_at_gen(4100) == 5e-5);
        c.lr_cycle_decay = 1.0;
        DOLUS_CHECK(c.lr_at_gen(200) == c.lr_at_gen(0) && c.lr_at_gen(437) == c.lr_at_gen(37));
        c.lr_cycle_decay = 0.5;
        c.stage_start = 30;
        DOLUS_CHECK(c.lr_at_gen(30) == c.lr_at_gen(0) && c.lr_at_gen(10) == c.lr_at_gen(0));
        c.stage_start = 0;
        DOLUS_CHECK(train::TrainConfig().lr_schedule == train::LrSchedule::WARM_COSINE && train::TrainConfig().gate_every == 10);
        {   // 기본값(주기 600, warmup 120, 감소 0.7): 반코사인 warmup 은 천천히 출발해 120세대째 최고값, 단조 증가
            const train::TrainConfig d;
            DOLUS_CHECK(d.lr_cycle_gens == 600 && d.lr_warmup_gens == 120 && d.lr_cycle_decay == 0.7);
            DOLUS_CHECK(d.lr == 4e-4 && d.lr_at_gen(0) < 5.1e-5 && std::abs(d.lr_at_gen(119) - 4e-4) < 1e-12 && d.lr_at_gen(60) > 2.2e-4 && d.lr_at_gen(60) < 2.4e-4);
            bool up = true;
            for (int g = 1; g < 120; ++g) up = up && d.lr_at_gen(g) > d.lr_at_gen(g - 1);
            DOLUS_CHECK(up && d.lr_at_gen(1) - d.lr_at_gen(0) < d.lr_at_gen(60) - d.lr_at_gen(59));
            DOLUS_CHECK(d.lr_at_gen(599) < 5.1e-5 && d.lr_at_gen(600) < 5.1e-5 && std::abs(d.lr_at_gen(719) - 2.8e-4) < 1e-12);
        }
        // 망 타입은 128 | 256 만, 바꾸면 해시가 바뀐다
        train::TrainConfig d0, d1;
        DOLUS_CHECK(d0.hidden == 256 && d1.set("hidden", "256") && d0.hash() == d1.hash() && d0.fast_quiet_only && d0.fast_min_gens == 600);
        DOLUS_CHECK(d1.set("hidden", "128") && d0.hash() != d1.hash());
        // 버전: 문자열이 세 숫자와 같다 (버전은 util/version.h 한 곳에서만 정한다)
        DOLUS_CHECK(std::string(util::VERSION) == std::to_string(util::VERSION_MAJOR) + "." + std::to_string(util::VERSION_FEATURE) + "."
                                                       + std::to_string(util::VERSION_MINOR)
                    && std::string(util::ENGINE_NAME) == std::string("Dolus ") + util::VERSION);
        DOLUS_CHECK(!d1.set("hidden", "192") && !d1.set("hidden", "64") && !d1.set("lr_schedule", "linear"));
        return true;
    }});

    t.push_back({"train", "float 망 H128·H256: 역전파 == 수치 미분, 양자화 ≈ float (SCALE 100), 파일 왕복, 되돌리기", [](std::string& msg) {
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set(base_fens()[1], si));
        const train::PackedSample s = train::pack(pos);
        int us[eval::MAX_ACTIVE], th[eval::MAX_ACTIVE], nu, nt;
        train::sample_features(s, false, us, nu, th, nt);
        for (const int H : {eval::HIDDEN_SMALL, eval::HIDDEN}) {
            const std::string tag = "H" + std::to_string(H) + ": ";
            auto net = std::make_unique<train::FloatNet>();
            net->resize(H);
            util::Rng rng(5);
            net->init(rng);
            DOLUS_CHECK(net->ftW.size() == size_t(eval::INPUTS) * H && net->param_count() == size_t(eval::INPUTS + 3) * H + 1);
            auto g = std::make_unique<train::Grad>();
            g->resize(H);
            train::Fwd f;
            const float y0 = net->forward(us, nu, th, nt, f);
            train::backward(*net, us, nu, th, nt, f, 1.0f, *g);  // dy = 1 → dθ = ∂y/∂θ
            auto numeric = [&](float& w) {
                const float keep = w, h = 1e-3f;
                train::Fwd ff;
                w = keep + h;
                const double yp = net->forward(us, nu, th, nt, ff);
                w = keep - h;
                const double ym = net->forward(us, nu, th, nt, ff);
                w = keep;
                return (yp - ym) / (2 * h);
            };
            int checked = 0;
            for (int i = 0; i < H; i += 17) {
                DOLUS_CHECK_MSG(std::abs(numeric(net->outW[i]) - g->outW[i]) < 1e-3, tag);
                DOLUS_CHECK_MSG(std::abs(numeric(net->outW[H + i]) - g->outW[H + i]) < 1e-3, tag);
                DOLUS_CHECK_MSG(std::abs(numeric(net->ftB[i]) - g->ftB[i]) < 2e-3, tag);
                const size_t k = size_t(us[0]) * H + i;
                DOLUS_CHECK_MSG(std::abs(numeric(net->ftW[k]) - g->ftW[k]) < 2e-3, tag);
                ++checked;
            }
            DOLUS_CHECK(std::abs(numeric(net->outB) - g->outB) < 1e-3 && checked > 6);
            auto q = net->quantize();
            DOLUS_CHECK(q->scale == 100 && q->dotFits32 && q->hidden == H);
            const Value cp = eval::evaluate_full(*q, pos);
            DOLUS_CHECK_MSG(std::abs(cp - 100.0 * y0) < 3.0, tag + std::to_string(cp) + " vs " + std::to_string(100.0 * y0));
            // 파일 왕복 (크기는 타입별), float 로 되돌리기
            const std::vector<uint8_t> bytes = eval::serialize(*q);
            DOLUS_CHECK(bytes.size() == eval::nnue_file_size(H));
            auto q2 = std::make_unique<eval::Network>();
            DOLUS_CHECK(eval::deserialize(bytes, *q2) && q2->hidden == H && eval::evaluate_full(*q2, pos) == cp);
            auto back = std::make_unique<train::FloatNet>();
            back->from_network(*q2);
            train::Fwd fb;
            DOLUS_CHECK(back->hidden == H && std::abs(back->forward(us, nu, th, nt, fb) - y0) < 0.03);
        }
        DOLUS_CHECK(eval::nnue_file_size(eval::HIDDEN) == eval::NNUE_FILE_SIZE && eval::nnue_file_size(128) < eval::NNUE_FILE_SIZE);
        return true;
    }});

    t.push_back({"train", "타깃 FAST 식, 학습 결과가 쓰레드 수와 무관(비트 일치)", [](std::string& msg) {
        train::TrainConfig cfg;
        train::PackedSample s;
        s.result = 1;
        s.plies_to_end = 10;
        s.hce = 250;
        s.hce_prev_own = 50;
        const double expect = 1.0 * std::pow(0.99, 10) * 10 + 1.0 * 2.5 + 0.5 * 2.0;
        DOLUS_CHECK(std::abs(train::target_fast(s, cfg) - expect) < 1e-4);
        // 함정 수 추세: 내려갔다 오르면 +, 올랐다 내려가면 −, 한 방향이면 0, 상한
        DOLUS_CHECK(train::trap_trend(0, -80, 50) == 80 && train::trap_trend(0, -80, -20) == 60);
        DOLUS_CHECK(train::trap_trend(0, 90, 10) == -80 && train::trap_trend(0, 50, 100) == 0);
        DOLUS_CHECK(train::trap_trend(0, -900, 900) == train::TrapTrendCap);
        s.trap = 120;
        DOLUS_CHECK(std::abs(train::target_fast(s, cfg) - expect) < 1e-4);  // w_trap 기본 0
        cfg.w_trap = 0.5;
        DOLUS_CHECK(std::abs(train::target_fast(s, cfg) - (expect + 0.5 * 1.2)) < 1e-4);
        cfg.w_trap = 0.0;
        s.trap = 0;
        s.hce = 5000;
        DOLUS_CHECK(train::target_fast(s, cfg) == train::TARGET_CLIP);
        // 같은 데이터·시드 → 쓰레드 1 / 5 의 결과 가중치가 같다
        std::vector<train::PackedSample> data;
        for (const auto& f : sample_fens()) {
            StateInfo si;
            Position pos;
            if (!pos.set(f, si)) continue;
            train::PackedSample p = train::pack(pos);
            p.hce = clamp_i16_test(int(pos.key() % 600) - 300);
            data.push_back(p);
        }
        auto a = std::make_unique<train::Trainer>(), b = std::make_unique<train::Trainer>();
        a->init(3);
        b->init(3);
        const auto perm = train::Trainer::permutation(data.size(), 3, 0, 0);
        for (size_t i = 0; i + 64 <= data.size() && i < 64 * 6; i += 64) {
            a->train_batch(cfg, data, perm, i, i + 64, 0, 0, 1e-3, 1);
            b->train_batch(cfg, data, perm, i, i + 64, 0, 0, 1e-3, 5);
        }
        util::BinWriter wa, wb;
        a->net.write(wa);
        a->opt.write(wa);
        b->net.write(wb);
        b->opt.write(wb);
        DOLUS_CHECK(wa.data() == wb.data());
        return true;
    }});

    t.push_back({"train", "체크포인트: 저장→불러오기 비트 일치, 손상 시 .prev 사용", [](std::string& msg) {
        const std::string dir = "runs/.unit_ckpt";
        util::make_dirs(dir);
        auto tr = std::make_unique<train::Trainer>();
        tr->init(11);
        train::TrainState st;
        st.gen = 3;
        st.phase = train::Phase::TRAIN;
        st.games_done = 42;
        st.loss_sum = 1.25;
        st.best_net = "runs/x/nets/best.nnue";
        DOLUS_CHECK(train::save_checkpoint(dir, st, *tr));
        st.gen = 4;
        DOLUS_CHECK(train::save_checkpoint(dir, st, *tr));
        auto tr2 = std::make_unique<train::Trainer>();
        train::TrainState st2;
        bool prev = true;
        DOLUS_CHECK(train::load_checkpoint(dir, st2, *tr2, nullptr, &prev) && !prev);
        DOLUS_CHECK(st2.gen == 4 && st2.games_done == 42 && st2.loss_sum == 1.25 && st2.best_net == st.best_net);
        DOLUS_CHECK(train::serialize_checkpoint(st2, *tr2) == train::serialize_checkpoint(st, *tr));
        std::vector<uint8_t> b;
        DOLUS_CHECK(util::read_file(train::checkpoint_path(dir), b));
        b[b.size() / 2] ^= 0x40;  // 본 파일 손상
        DOLUS_CHECK(util::atomic_save(train::checkpoint_path(dir), b, false));
        DOLUS_CHECK(train::load_checkpoint(dir, st2, *tr2, nullptr, &prev) && prev && st2.gen == 3);
        std::remove(train::checkpoint_path(dir).c_str());
        std::remove(train::checkpoint_prev_path(dir).c_str());
        ::rmdir(dir.c_str());
        return true;
    }});

    t.push_back({"train", "자기대국(FAST): 같은 시드 → 같은 기록, 결과·남은 수·직전 HCE 정합", [](std::string& msg) {
        train::TrainConfig cfg;
        std::shared_ptr<const eval::Network> net(eval::make_random_network(3));
        auto e1 = train::make_selfplay_engine(cfg, net), e2 = train::make_selfplay_engine(cfg, net);
        for (int gi = 0; gi < 6; ++gi) {
            const uint64_t seed = train::game_seed(cfg, 0, gi);
            const auto g1 = train::play_fast_game(*e1, cfg, seed);
            train::play_fast_game(*e2, cfg, seed + 1);  // e2 의 상태를 어지럽힌 뒤
            const auto g2 = train::play_fast_game(*e2, cfg, seed);
            DOLUS_CHECK(g1.samples.size() == g2.samples.size() && !g1.samples.empty());
            for (size_t i = 0; i < g1.samples.size(); ++i) DOLUS_CHECK(g1.samples[i] == g2.samples[i]);
            const size_t T = g1.samples.size();
            DOLUS_CHECK(g1.samples.back().plies_to_end == 0 && g1.samples[0].plies_to_end == T - 1);
            for (size_t i = 0; i < T; ++i) {
                const auto& s = g1.samples[i];
                DOLUS_CHECK(s.has_hce());
                DOLUS_CHECK(s.hce_prev_own == (i >= 2 ? g1.samples[i - 2].hce : s.hce));
                DOLUS_CHECK(s.trap == (i + 4 < g1.samples.size()
                                           ? train::trap_trend(s.hce, g1.samples[i + 2].hce, g1.samples[i + 4].hce) : 0));
                if (g1.result == game::GameResult::DRAW) DOLUS_CHECK(s.result == 0);
                else DOLUS_CHECK(s.result == ((g1.result == game::GameResult::WHITE_WIN) == (s.stm() == WHITE) ? 1 : -1));
                if (i) DOLUS_CHECK(s.stm() != g1.samples[i - 1].stm());
            }
        }
        return true;
    }});

    t.push_back({"train", "조기 판정: 양쪽 5수 |score|>1500 승패, ply 80 이후 양쪽 10수 |score|<10 무승부", [](std::string& msg) {
        game::Adjudication a;
        a.enabled = true;
        {
            game::Adjudicator j(a);
            for (int i = 0; i < 9; ++i) DOLUS_CHECK(j.push(1600 + i, i) == game::GameResult::ONGOING);
            DOLUS_CHECK(j.push(2000, 9) == game::GameResult::WHITE_WIN);  // 10 ply = 양쪽 5수
        }
        {
            game::Adjudicator j(a);
            for (int i = 0; i < 9; ++i) DOLUS_CHECK(j.push(-1600, i) == game::GameResult::ONGOING);
            DOLUS_CHECK(j.push(1600, 9) == game::GameResult::ONGOING);  // 부호가 바뀌면 다시 센다
            for (int i = 10; i < 18; ++i) DOLUS_CHECK(j.push(1600, i) == game::GameResult::ONGOING);
            DOLUS_CHECK(j.push(1600, 18) == game::GameResult::WHITE_WIN);
        }
        {
            game::Adjudicator j(a);
            for (int i = 0; i < 99; ++i) DOLUS_CHECK(j.push(i % 2 ? 5 : -5, i) == game::GameResult::ONGOING);  // ply 80~98 = 19개
            DOLUS_CHECK(j.push(0, 99) == game::GameResult::DRAW);
        }
        {
            game::Adjudicator off(game::Adjudication{});
            for (int i = 0; i < 50; ++i) DOLUS_CHECK(off.push(5000, i) == game::GameResult::ONGOING);
        }
        return true;
    }});

    t.push_back({"train", "자기대국(DEEP): 같은 시드 → 같은 기록, 필터(체크 중 없음), 결과·남은 수 정합", [](std::string& msg) {
        train::TrainConfig cfg;
        cfg.mode = train::TrainMode::DEEP;
        cfg.deep_depth = 3;
        cfg.deep_nodes = 1500;
        cfg.record_hce = true;
        std::shared_ptr<const eval::Network> net(eval::make_random_network(5));
        auto e1 = train::make_selfplay_engine(cfg, net), e2 = train::make_selfplay_engine(cfg, net);
        int adjudicated = 0;
        for (int gi = 0; gi < 6; ++gi) {
            const uint64_t seed = train::game_seed(cfg, 0, gi);
            const auto g1 = train::play_deep_game(*e1, cfg, seed);
            train::play_deep_game(*e2, cfg, seed + 1);
            const auto g2 = train::play_deep_game(*e2, cfg, seed);
            DOLUS_CHECK(g1.samples.size() == g2.samples.size() && g1.plies == g2.plies);
            for (size_t i = 0; i < g1.samples.size(); ++i) DOLUS_CHECK(g1.samples[i] == g2.samples[i]);
            adjudicated += g1.term == game::Termination::ADJUDICATION;
            int prevEnd = 1 << 30;
            for (const auto& s : g1.samples) {
                StateInfo si;
                Position pos;
                DOLUS_CHECK(train::unpack(s, pos, si));
                DOLUS_CHECK(!pos.checkers());
                DOLUS_CHECK(s.has_hce() && s.plies_to_end >= 1 && s.plies_to_end <= g1.plies && int(s.plies_to_end) < prevEnd);
                prevEnd = s.plies_to_end;
                if (g1.result == game::GameResult::DRAW) DOLUS_CHECK(s.result == 0);
                else DOLUS_CHECK(s.result == ((g1.result == game::GameResult::WHITE_WIN) == (s.stm() == WHITE) ? 1 : -1));
            }
        }
        // HCE 기록 끔(기본): 플래그 없음
        cfg.record_hce = false;
        const auto g3 = train::play_deep_game(*e1, cfg, train::game_seed(cfg, 0, 0));
        for (const auto& s : g3.samples) DOLUS_CHECK(!s.has_hce() && s.hce == 0);
        msg = "조기 판정 " + std::to_string(adjudicated) + "/6";
        return true;
    }});

    t.push_back({"train", "모드 B 2세대 + 게이트: 중단→재개(게이트 중 포함) == 중단 없는 실행, 합격·불합격 처리", [](std::string& msg) {
        const char* files[] = {"/config.cfg", "/checkpoint.bin", "/checkpoint.prev.bin", "/log.csv", "/data/gen_00000.bin",
                               "/data/gen_00001.bin", "/nets/gen_00000.nnue", "/nets/gen_00001.nnue", "/nets/best.nnue"};
        auto cleanup = [&](const std::string& d) {
            for (const char* f : files) std::remove((d + f).c_str());
            ::rmdir((d + "/data").c_str());
            ::rmdir((d + "/nets").c_str());
            ::rmdir(d.c_str());
        };
        auto setup = [&](const std::string& name, double elo0, double elo1, double lr) {
            cleanup(train::run_dir(name));
            std::string err;
            if (!train::TrainRun::create(name, train::TrainMode::DEEP, "", &err)) return false;
            const std::string dir = train::run_dir(name);
            train::TrainConfig cfg;
            cfg.load(dir + "/config.cfg");
            cfg.games_per_gen = 8;
            cfg.deep_depth = 3;
            cfg.deep_nodes = 1200;
            cfg.batch = 64;
            cfg.max_gens = 2;
            cfg.ckpt_every_games = 2;
            cfg.ckpt_every_batches = 2;
            cfg.gate_every = 1;
            cfg.gate_max_games = 12;
            cfg.gate_elo0 = elo0;
            cfg.gate_elo1 = elo1;
            cfg.lr = lr;
            cfg.seed = 91;
            return cfg.save(dir + "/config.cfg");
        };
        auto run = [](const std::string& name, int threads, const std::function<bool(const train::RunProgress&)>& stopIf) {
            train::TrainRun r;
            std::string err;
            if (!r.open(name, &err)) return -1;
            r.config().workers = threads;
            r.config().train_threads = threads;
            std::ostringstream sink;
            train::RunControl ctl;
            ctl.out = &sink;
            ctl.verbose = false;
            ctl.on_poll = [&](const train::RunProgress& p) {
                if (stopIf && stopIf(p)) ctl.stop = true;
            };
            return r.run(ctl);
        };
        // A·B: 기본 SPRT(0, 10). 판정 결과와 무관하게 중단·재개 결과가 같아야 한다
        DOLUS_CHECK(setup(".unit_deepA", 0, 10, 1e-3) && setup(".unit_deepB", 0, 10, 1e-3));
        DOLUS_CHECK(run(".unit_deepA", 1, nullptr) == 0);
        DOLUS_CHECK(run(".unit_deepB", 3, [](const train::RunProgress& p) { return p.gen == 0 && p.phase == train::Phase::SELFPLAY && p.games >= 3; }) == 0);
        DOLUS_CHECK(run(".unit_deepB", 2, [](const train::RunProgress& p) { return p.gen == 0 && p.phase == train::Phase::GATE && p.gate_pairs >= 1; }) == 0);
        DOLUS_CHECK(run(".unit_deepB", 4, [](const train::RunProgress& p) { return p.gen == 1 && p.phase == train::Phase::TRAIN && p.batch >= 1; }) == 0);
        DOLUS_CHECK(run(".unit_deepB", 1, [](const train::RunProgress& p) { return p.gen == 1 && p.phase == train::Phase::GATE && p.gate_pairs >= 1; }) == 0);
        DOLUS_CHECK(run(".unit_deepB", 3, nullptr) == 0);
        const std::string A = train::run_dir(".unit_deepA"), B = train::run_dir(".unit_deepB");
        for (const char* f : {"/data/gen_00000.bin", "/data/gen_00001.bin", "/nets/gen_00000.nnue", "/nets/gen_00001.nnue", "/nets/best.nnue", "/log.csv"}) {
            std::vector<uint8_t> x, y;
            DOLUS_CHECK_MSG(util::read_file(A + f, x) && util::read_file(B + f, y), f);
            if (std::string(f) == "/log.csv") {  // 소요 시간 열은 다르므로 게이트 열까지만 비교
                auto cut = [](const std::vector<uint8_t>& v) {
                    std::string out, line;
                    for (char c : std::string(v.begin(), v.end())) {
                        if (c != '\n') { line += c; continue; }
                        int commas = 0;
                        size_t i = 0;
                        for (; i < line.size() && commas < 13; ++i) commas += line[i] == ',';
                        out += line.substr(0, i) + "\n";
                        line.clear();
                    }
                    return out;
                };
                DOLUS_CHECK_MSG(cut(x) == cut(y), "log.csv 다름");
                continue;
            }
            DOLUS_CHECK_MSG(!x.empty() && x == y, std::string("다름: ") + f);
        }
        auto ta = std::make_unique<train::Trainer>(), tb = std::make_unique<train::Trainer>();
        train::TrainState sa, sb;
        DOLUS_CHECK(train::load_checkpoint(A, sa, *ta) && train::load_checkpoint(B, sb, *tb));
        DOLUS_CHECK(sa.gen == 2 && sb.gen == 2 && sa.gates_total == 2 && sb.gates_total == 2 && sa.gates_passed == sb.gates_passed);
        util::BinWriter wa, wb;
        ta->net.write(wa);
        ta->opt.write(wa);
        tb->net.write(wb);
        tb->opt.write(wb);
        DOLUS_CHECK(wa.data() == wb.data());
        // 합격 경로: lr = 0 이면 새 망 == best → 쌍마다 정확히 1:1 또는 ½:½ (점수율 0.5) → SPRT(−400, −200) 는 H1
        DOLUS_CHECK(setup(".unit_deepC", -400, -200, 0.0));
        {   // 점수율 0.5 에서 LLR 이 경계(2.94)를 넘으려면 결정 게임이 13판 정도 필요하다
            train::TrainConfig c;
            c.load(train::run_dir(".unit_deepC") + "/config.cfg");
            c.gate_max_games = 40;
            c.save(train::run_dir(".unit_deepC") + "/config.cfg");
        }
        DOLUS_CHECK(run(".unit_deepC", 2, [](const train::RunProgress& p) { return p.gen >= 1; }) == 0);
        const std::string C = train::run_dir(".unit_deepC");
        train::TrainState sc;
        auto tc = std::make_unique<train::Trainer>();
        DOLUS_CHECK(train::load_checkpoint(C, sc, *tc) && sc.gen == 1 && sc.gates_total == 1);
        DOLUS_CHECK_MSG(sc.gates_passed == 1, "합격 경로: " + std::to_string(sc.gate_w));
        // 불합격 경로: SPRT(200, 400) → 불합격, best 는 처음 망 그대로 (학습 가중치는 계속 바뀐다)
        DOLUS_CHECK(setup(".unit_deepD", 200, 400, 1e-3));
        const std::string D = train::run_dir(".unit_deepD");
        std::vector<uint8_t> best0, best1, gen0;
        DOLUS_CHECK(run(".unit_deepD", 2, [](const train::RunProgress& p) { return p.phase == train::Phase::TRAIN; }) == 0);
        DOLUS_CHECK(util::read_file(D + "/nets/best.nnue", best0));
        DOLUS_CHECK(run(".unit_deepD", 2, [](const train::RunProgress& p) { return p.gen >= 1; }) == 0);
        train::TrainState sd;
        auto td = std::make_unique<train::Trainer>();
        DOLUS_CHECK(train::load_checkpoint(D, sd, *td) && sd.gen == 1 && sd.gates_total == 1 && sd.gates_passed == 0);
        DOLUS_CHECK(util::read_file(D + "/nets/best.nnue", best1) && util::read_file(D + "/nets/gen_00000.nnue", gen0));
        DOLUS_CHECK(best1 == best0 && best1 != gen0);
        msg = "A 게이트 합격 " + std::to_string(sa.gates_passed) + "/2";
        for (const std::string& d : {A, B, C, D}) cleanup(d);
        return true;
    }});

    t.push_back({"train", "모드 A 2세대 + 게이트: 중단→재개(쓰레드 수 변경, 게이트 중 포함) == 중단 없는 실행 (비트 일치)", [](std::string& msg) {
        auto setup = [](const std::string& name) {
            const std::string dir = train::run_dir(name);
            for (const char* f : {"/config.cfg", "/checkpoint.bin", "/checkpoint.prev.bin", "/log.csv", "/data/gen_00000.bin",
                                  "/data/gen_00001.bin", "/nets/gen_00000.nnue", "/nets/gen_00001.nnue", "/nets/best.nnue"})
                std::remove((dir + f).c_str());
            std::string err;
            if (!train::TrainRun::create(name, train::TrainMode::FAST, "", &err)) return false;
            train::TrainConfig cfg;
            cfg.load(dir + "/config.cfg");
            cfg.games_per_gen = 14;
            cfg.batch = 64;
            cfg.epochs = 2;
            cfg.max_gens = 2;
            cfg.ckpt_every_games = 3;
            cfg.ckpt_every_batches = 2;
            cfg.seed = 77;
            cfg.gate_every = 1;
            cfg.gate_max_games = 10;
            return cfg.save(dir + "/config.cfg");
        };
        auto run = [](const std::string& name, int threads, const std::function<bool(const train::RunProgress&)>& stopIf) {
            train::TrainRun r;
            std::string err;
            if (!r.open(name, &err)) return -1;
            r.config().workers = threads;
            r.config().train_threads = threads;
            std::ostringstream sink;
            train::RunControl ctl;
            ctl.out = &sink;
            ctl.verbose = false;
            ctl.on_poll = [&](const train::RunProgress& p) {
                if (stopIf && stopIf(p)) ctl.stop = true;
            };
            return r.run(ctl);
        };
        DOLUS_CHECK(setup(".unit_runA") && setup(".unit_runB"));
        DOLUS_CHECK(run(".unit_runA", 1, nullptr) == 0);
        // B: 중단 지점 4곳 (자기대국 중, 학습 중, 다음 세대 자기대국 중, 다음 세대 학습 중), 쓰레드 수를 바꿔 가며 재개
        DOLUS_CHECK(run(".unit_runB", 3, [](const train::RunProgress& p) { return p.gen == 0 && p.phase == train::Phase::SELFPLAY && p.games >= 5; }) == 0);
        DOLUS_CHECK(run(".unit_runB", 2, [](const train::RunProgress& p) { return p.phase == train::Phase::TRAIN && p.batch >= 3; }) == 0);
        DOLUS_CHECK(run(".unit_runB", 3, [](const train::RunProgress& p) { return p.gen == 0 && p.phase == train::Phase::GATE && p.gate_pairs >= 1; }) == 0);
        DOLUS_CHECK(run(".unit_runB", 4, [](const train::RunProgress& p) { return p.gen == 1 && p.games >= 4; }) == 0);
        DOLUS_CHECK(run(".unit_runB", 1, [](const train::RunProgress& p) { return p.gen == 1 && p.phase == train::Phase::TRAIN && p.epoch == 1 && p.batch >= 1; }) == 0);
        DOLUS_CHECK(run(".unit_runB", 3, nullptr) == 0);
        const std::string A = train::run_dir(".unit_runA"), B = train::run_dir(".unit_runB");
        for (const char* f : {"/data/gen_00000.bin", "/data/gen_00001.bin", "/nets/gen_00000.nnue", "/nets/gen_00001.nnue", "/nets/best.nnue"}) {
            std::vector<uint8_t> x, y;
            DOLUS_CHECK_MSG(util::read_file(A + f, x) && util::read_file(B + f, y), f);
            DOLUS_CHECK_MSG(!x.empty() && x == y, std::string("다름: ") + f);
        }
        {   // 게이트 열(log.csv 13번째)이 두 실행에서 같고, 세대마다 게이트가 있었다
            std::ifstream la(A + "/log.csv"), lb(B + "/log.csv");
            std::string x, y;
            int rows = 0;
            while (std::getline(la, x) && std::getline(lb, y)) {
                if (rows++ == 0) continue;
                auto col = [](const std::string& l, int k) { std::stringstream ss(l); std::string c; for (int i = 0; i <= k; ++i) std::getline(ss, c, ','); return c; };
                DOLUS_CHECK_MSG(col(x, 12) == col(y, 12) && (col(x, 12).rfind("pass", 0) == 0 || col(x, 12).rfind("fail", 0) == 0), x);
            }
            DOLUS_CHECK(rows == 3);
        }
        auto ta = std::make_unique<train::Trainer>(), tb = std::make_unique<train::Trainer>();
        train::TrainState sa, sb;
        DOLUS_CHECK(train::load_checkpoint(A, sa, *ta) && train::load_checkpoint(B, sb, *tb));
        DOLUS_CHECK(sa.gen == 2 && sb.gen == 2);
        util::BinWriter wa, wb;
        ta->net.write(wa);
        ta->opt.write(wa);
        tb->net.write(wb);
        tb->opt.write(wb);
        DOLUS_CHECK(wa.data() == wb.data());
        for (const std::string& d : {A, B}) {
            for (const char* f : {"/config.cfg", "/checkpoint.bin", "/checkpoint.prev.bin", "/log.csv", "/data/gen_00000.bin",
                                  "/data/gen_00001.bin", "/nets/gen_00000.nnue", "/nets/gen_00001.nnue", "/nets/best.nnue"})
                std::remove((d + f).c_str());
            ::rmdir((d + "/data").c_str());
            ::rmdir((d + "/nets").c_str());
            ::rmdir(d.c_str());
        }
        return true;
    }});

    t.push_back({"train", "FAST→DEEP 자동 전환: 게이트 연속 불합격 → 같은 실행에서 DEEP (중단·재개 비트 일치)", [](std::string& msg) {
        auto files = [](const std::string& d) {
            std::vector<std::string> v = {d + "/config.cfg", d + "/checkpoint.bin", d + "/checkpoint.prev.bin", d + "/log.csv",
                                          d + "/nets/best.nnue"};
            for (int g = 0; g < 4; ++g) {
                v.push_back(d + "/data/" + train::gen_name("gen_", g, ".bin"));
                v.push_back(d + "/nets/" + train::gen_name("gen_", g, ".nnue"));
            }
            return v;
        };
        auto cleanup = [&](const std::string& d) {
            for (const std::string& f : files(d)) std::remove(f.c_str());
            ::rmdir((d + "/data").c_str());
            ::rmdir((d + "/nets").c_str());
            ::rmdir(d.c_str());
        };
        auto setup = [&](const std::string& name) {
            cleanup(train::run_dir(name));
            std::string err;
            if (!train::TrainRun::create(name, train::TrainMode::FAST, "", &err)) return false;
            train::TrainConfig cfg;
            cfg.load(train::run_dir(name) + "/config.cfg");
            cfg.games_per_gen = 10;
            cfg.batch = 64;
            cfg.max_gens = 3;
            cfg.ckpt_every_games = 3;
            cfg.ckpt_every_batches = 2;
            cfg.seed = 55;
            cfg.gate_every = 1;
            cfg.gate_max_games = 40;
            cfg.gate_elo0 = 200;  // 비슷한 망끼리는 H0 → 항상 불합격
            cfg.gate_elo1 = 400;
            cfg.fast_patience = 2;
            cfg.fast_min_gens = 1;  // 기본 200 이면 이 짧은 시험에서 전환하지 않는다
            cfg.deep_depth = 2;
            cfg.deep_nodes = 600;
            return cfg.save(train::run_dir(name) + "/config.cfg");
        };
        auto run = [](const std::string& name, int threads, const std::function<bool(const train::RunProgress&)>& stopIf) {
            train::TrainRun r;
            std::string err;
            if (!r.open(name, &err)) return -1;
            r.config().workers = threads;
            r.config().train_threads = threads;
            std::ostringstream sink;
            train::RunControl ctl;
            ctl.out = &sink;
            ctl.verbose = false;
            ctl.on_poll = [&](const train::RunProgress& p) {
                if (stopIf && stopIf(p)) ctl.stop = true;
            };
            return r.run(ctl);
        };
        DOLUS_CHECK(setup(".unit_swA") && setup(".unit_swB"));
        DOLUS_CHECK(run(".unit_swA", 2, nullptr) == 0);
        // B: 전환 직전(세대 1 게이트 중)과 전환 직후(세대 2 자기대국 중)에 멈췄다가 재개
        DOLUS_CHECK(run(".unit_swB", 3, [](const train::RunProgress& p) { return p.gen == 1 && p.phase == train::Phase::GATE && p.gate_pairs >= 1; }) == 0);
        DOLUS_CHECK(run(".unit_swB", 1, [](const train::RunProgress& p) { return p.gen == 2 && p.games >= 3; }) == 0);
        DOLUS_CHECK(run(".unit_swB", 4, nullptr) == 0);
        const std::string A = train::run_dir(".unit_swA"), B = train::run_dir(".unit_swB");
        train::TrainConfig ca;
        DOLUS_CHECK(ca.load(A + "/config.cfg"));
        // FAST 기본 epochs 1 → DEEP 기본 2. 사용자가 정한 gate_max_games(40)는 그대로
        DOLUS_CHECK_MSG(ca.mode == train::TrainMode::DEEP && ca.epochs == train::TrainConfig().epochs && ca.gate_max_games == 40,
                        "config.cfg 가 DEEP 으로 바뀌어야 함");
        auto ta = std::make_unique<train::Trainer>(), tb = std::make_unique<train::Trainer>();
        train::TrainState sa, sb;
        DOLUS_CHECK(train::load_checkpoint(A, sa, *ta) && train::load_checkpoint(B, sb, *tb));
        DOLUS_CHECK_MSG(sa.gen == 3 && sa.stage_gen == 2 && sa.mode == uint32_t(train::TrainMode::DEEP) && sa.gates_passed == 0,
                        "gen " + std::to_string(sa.gen) + " stage " + std::to_string(sa.stage_gen));
        DOLUS_CHECK(sb.gen == 3 && sb.stage_gen == 2 && sa.fail_streak == sb.fail_streak);
        for (const char* f : {"/data/gen_00002.bin", "/nets/gen_00002.nnue", "/nets/best.nnue"}) {
            std::vector<uint8_t> x, y;
            DOLUS_CHECK_MSG(util::read_file(A + f, x) && util::read_file(B + f, y) && !x.empty() && x == y, std::string("다름: ") + f);
        }
        {   // log.csv: 마지막 열이 모드 (세대 0·1 fast, 세대 2 deep). DEEP 세대의 학습 샘플은 그 세대 데이터만
            std::ifstream la(A + "/log.csv");
            std::string x;
            std::vector<std::string> modes;
            std::getline(la, x);
            while (std::getline(la, x)) modes.push_back(x.substr(x.rfind(',') + 1));
            DOLUS_CHECK_MSG(modes == std::vector<std::string>({"fast", "fast", "deep"}), x);
        }
        msg = "세대 2부터 DEEP";
        cleanup(A);
        cleanup(B);
        return true;
    }});

    // ================================================================ perft (짧은 깊이)
    t.push_back({"perft", "스위트 깊이 3까지", [](std::string& msg) {
        std::ostringstream out;
        const bool ok = run_perft_suite("data/perft_suite.epd", 3, out);
        if (!ok) {
            // 실행 위치가 src/ 등일 수 있음
            std::ostringstream out2;
            if (run_perft_suite("../data/perft_suite.epd", 3, out2))
                return true;
            msg = out.str();
            return false;
        }
        return true;
    }});

    // ------------------------------------------------------------ Dolus 4 예비 (zero)
    t.push_back({"zero", "이동·잡는·체크·메이트 칸 = 합법수 생성기", [](std::string& msg) {
        util::Rng rng(404);
        int mates = 0, eps = 0;
        // us 쪽 정보가 "us 차례인 포지션 p"의 합법수와 같은가
        auto same = [&](const zero::SidePlanes& sp, Position& p) {
            zero::SidePlanes ref;
            for (const ExtMove& e : MoveList<LEGAL>(p)) {
                if (is_castle(e.move)) continue;
                const PieceType pt = type_of(p.piece_on(from_sq(e.move)));
                const Bitboard to = square_bb(to_sq(e.move));
                ref.p[is_capture(e.move) ? zero::I_CAPTURE : zero::I_MOVE][pt] |= to;
                eps += is_ep(e.move);
                if (!p.gives_check(e.move)) continue;
                ref.p[zero::I_CHECK][pt] |= to;
                StateInfo si;
                p.do_move(e.move, si);
                if (!has_legal_move(p)) { ref.p[zero::I_MATE][pt] |= to; ++mates; }
                p.undo_move(e.move);
            }
            for (int i : {zero::I_MOVE, zero::I_CAPTURE, zero::I_CHECK, zero::I_MATE})
                for (int pt = PAWN; pt <= KING; ++pt)
                    if (ref.p[i][pt] != sp.p[i][pt]) {
                        msg = p.fen() + " : " + zero::INFO_NAME[i] + " 기물 " + std::to_string(pt);
                        return false;
                    }
            return true;
        };
        for (int g = 0; g < 400; ++g) {
            std::deque<StateInfo> st(1);
            Position pos;
            if (g % 2) pos.set(StartFEN, st[0]);
            else if (!game::generate_random_position(rng, game::RandomPosConfig(), pos, st[0])) continue;
            for (int ply = 0; ply < 80; ++ply) {
                zero::SidePlanes us, them;
                const zero::Board b = zero::board_of(pos);
                const Color c = pos.side_to_move();
                zero::compute_side(b, c, us);
                zero::compute_side(b, ~c, them);
                if (!same(us, pos)) return false;
                if (!pos.checkers()) {  // 상대 정보 = 차례를 넘겼을 때의 합법수
                    StateInfo si;
                    pos.do_null_move(si);
                    const bool ok = same(them, pos);
                    pos.undo_null_move();
                    if (!ok) return false;
                }
                MoveList<LEGAL> l(pos);
                if (!l.size()) break;
                st.emplace_back();
                pos.do_move(l.begin()[rng.uniform(l.size())].move, st.back());
            }
        }
        DOLUS_CHECK_MSG(mates > 20 && eps > 20, std::to_string(mates) + " " + std::to_string(eps));
        return true;
    }});

    t.push_back({"zero", "잠재적 칸: 가로막힘·아군·핀·체크·메이트", [](std::string& msg) {
        auto planes = [](const char* fen, Color c) {
            StateInfo si;
            Position p;
            p.set(fen, si);
            zero::SidePlanes s;
            zero::compute_side(zero::board_of(p), c, s);
            return s;
        };
        auto bb = [](std::initializer_list<Square> l) {
            Bitboard b = 0;
            for (Square s : l) b |= square_bb(s);
            return b;
        };
        // 룩 a1: a3 아군 폰 너머 a4~a6 빈 칸, a7 상대 폰. a8 은 장애물 둘이라 제외
        zero::SidePlanes s = planes("4k3/p7/8/8/8/P7/8/R3K3 w - - 0 1", WHITE);
        DOLUS_CHECK(s.p[zero::I_POT_MOVE][ROOK] == bb({SQ_A3, SQ_A4, SQ_A5, SQ_A6, SQ_E1, SQ_F1, SQ_G1, SQ_H1}));
        DOLUS_CHECK(s.p[zero::I_POT_ATTACK][ROOK] == bb({SQ_A7}));
        // 핀 걸린 나이트 e2: 모든 이동이 잠재적
        s = planes("4k3/4r3/8/8/8/3p4/4N3/4K3 w - - 0 1", WHITE);
        DOLUS_CHECK(!s.p[zero::I_MOVE][KNIGHT] && !s.p[zero::I_CAPTURE][KNIGHT]);
        DOLUS_CHECK(s.p[zero::I_POT_MOVE][KNIGHT] == bb({SQ_C1, SQ_G1, SQ_C3, SQ_G3, SQ_D4, SQ_F4}));
        // 룩 d1 앞의 아군 비숍 d4 가 비키면 d8 에서 메이트 (g8 킹, f7·g7·h7 폰)
        s = planes("6k1/5ppp/8/8/3B4/8/8/3R2K1 w - - 0 1", WHITE);
        DOLUS_CHECK(s.p[zero::I_POT_CHECK][ROOK] == bb({SQ_D8}) && s.p[zero::I_POT_MATE][ROOK] == bb({SQ_D8}));
        DOLUS_CHECK(!s.any(zero::I_CHECK) || !(s.p[zero::I_CHECK][ROOK]));
        // 막힌 폰
        s = planes("4k3/8/8/8/4p3/4P3/8/4K3 w - - 0 1", WHITE);
        DOLUS_CHECK(s.p[zero::I_POT_MOVE][PAWN] == bb({SQ_E4}) && !s.p[zero::I_MOVE][PAWN]);
        return true;
    }});

    t.push_back({"zero", "색 반전·샘플 압축·좌우 반전에서 특징 일치", [](std::string& msg) {
        for (const std::string& fen : sample_fens()) {
            StateInfo a, b;
            Position p, q;
            DOLUS_CHECK(p.set(fen, a) && q.set(Position::flip_fen(fen), b));
            for (int kind = 0; kind < zero::TOKEN_KIND_NB; ++kind) {
                // 슬롯을 (편향, 특징 집합)의 모음으로 비교한다: 기물별은 순서가 달라도 같은 입력
                auto bag = [&](const zero::Board& bd, bool mirror) {
                    zero::Features f;
                    zero::extract(bd, f, kind, (1u << zero::TOKEN_NB) - 1, mirror);
                    std::multiset<std::pair<int, std::set<std::pair<int, int>>>> r;
                    for (int s = 0; s < f.slots; ++s) {
                        std::set<std::pair<int, int>> e;
                        for (int k = f.start[s]; k < f.start[s + 1]; ++k)
                            if (f.info[k] != zero::TOK_STATE || f.idx[k] > zero::SF_BLACK_TURN) e.insert({f.info[k], f.idx[k]});
                        r.insert({f.bias[s], e});
                    }
                    return r;
                };
                const auto x = bag(zero::board_of(p), false);
                DOLUS_CHECK_MSG(x == bag(zero::board_of(q), false) && x == bag(zero::board_of(train::pack(p)), false), fen);
                if (p.castling_rights()) continue;
                // 좌우 반전 = 실제로 파일을 뒤집은 보드
                zero::Board m = zero::board_of(p), o = m;
                auto flip = [](Bitboard b2) {
                    Bitboard r2 = 0;
                    while (b2) r2 |= square_bb(Square(pop_lsb(b2) ^ 7));
                    return r2;
                };
                for (Bitboard& t2 : m.type) t2 = flip(t2);
                for (Bitboard& t2 : m.color) t2 = flip(t2);
                if (m.ep != SQ_NONE) m.ep = Square(m.ep ^ 7);
                DOLUS_CHECK_MSG(bag(o, true) == bag(m, false), fen + " mirror");
            }
        }
        return true;
    }});

    t.push_back({"zero", "ViT 역전파 = 수치 미분, 배치 = 하나씩", [](std::string& msg) {
        for (int kind = 0; kind < zero::TOKEN_KIND_NB; ++kind) {
        zero::NetConfig c;
        c.kind = kind;
        c.d = 24;
        c.layers = 2;
        c.heads = 3;
        c.mlp = 40;
        c.tokens &= ~(1u << 5);  // 토큰 하나를 끈 상태도 함께 확인
        zero::Net net(c);
        net.init(3);
        std::vector<zero::Features> f;
        for (const std::string& fen : sample_fens()) {
            if (f.size() == 5) break;
            StateInfo si;
            Position p;
            p.set(fen, si);
            f.emplace_back();
            zero::extract(zero::board_of(p), f.back(), c.kind, c.tokens);
        }
        std::vector<const zero::Features*> ptr;
        for (const auto& x : f) ptr.push_back(&x);
        const int B = int(ptr.size());
        const float co[5] = {1.0f, -0.7f, 0.4f, 1.3f, -1.1f};
        zero::Pass ps;
        std::vector<float> o(ptr.size()), grad(net.w.size(), 0.0f), prob(ptr.size() * zero::WDL_NB);
        auto loss = [&]() {
            ps.forward(net, ptr.data(), B, o.data(), nullptr, nullptr, prob.data());
            double s = 0;
            for (int i = 0; i < B; ++i)
                s += double(co[i]) * o[size_t(i)] + 0.4 * ps.wdl_nll(i, i % zero::WDL_NB);
            return s;
        };
        loss();
        const std::vector<float> all = o, allProb = prob;
        for (int i = 0; i < B; ++i) {
            float sum = 0;
            for (int k = 0; k < zero::WDL_NB; ++k) {
                float& p = prob[size_t(i) * zero::WDL_NB + k];
                DOLUS_CHECK(p >= 0 && p <= 1);
                sum += p;
                p = 0.4f * (p - (k == i % zero::WDL_NB ? 1.0f : 0.0f));
            }
            DOLUS_CHECK(std::abs(sum - 1) < 1e-6);
            const auto att = ps.cls_attention(net, i);
            DOLUS_CHECK(att.size() == size_t(f[size_t(i)].slots + c.registers));
            double attSum = 0;
            for (double a : att) attSum += a;
            DOLUS_CHECK(std::abs(attSum - 1) < 1e-6);
        }
        ps.backward(net, ptr.data(), co, grad.data(), prob.data());
        for (int i = 0; i < B; ++i) {
            float v, p[zero::WDL_NB];
            ps.forward(net, &ptr[size_t(i)], 1, &v, nullptr, nullptr, p);
            DOLUS_CHECK(std::abs(v - all[size_t(i)]) < 1e-5);
            for (int k = 0; k < zero::WDL_NB; ++k)
                DOLUS_CHECK(std::abs(p[k] - allProb[size_t(i) * zero::WDL_NB + k]) < 1e-5);
        }
        // 매개변수 묶음마다 무작위 방향의 방향 미분을 비교
        util::Rng rng(9);
        std::vector<std::pair<size_t, size_t>> group = {{net.emb[0], net.emb[3]}, {net.emb[zero::TOK_CASTLE], net.tokBias}, {net.tokBias, net.layer[0].ln1}};
        for (const zero::Net::Layer& l : net.layer)
            for (auto r : {std::pair<size_t, size_t>{l.ln1, l.qkv}, {l.qkv, l.qkvB}, {l.qkvB, l.out}, {l.out, l.outB}, {l.outB, l.ln2}, {l.ln2, l.w1},
                           {l.w1, l.b1}, {l.b1, l.w2}, {l.w2, l.b2}, {l.b2, l.b2 + 24}})
                group.push_back(r);
        group.push_back({net.finLN, net.headW});
        group.push_back({net.headW, net.registerW});
        group.push_back({net.registerW, net.wdlW});
        group.push_back({net.wdlW, net.wdlB});
        group.push_back({net.wdlB, net.w.size()});
        for (const auto& [lo, hi] : group) {
            double nrm = 0, want = 0;  // 기울기 방향으로 움직인다: 방향 미분 = |g|
            for (size_t i = lo; i < hi; ++i) nrm += double(grad[i]) * grad[i];
            nrm = std::sqrt(nrm);
            DOLUS_CHECK_MSG(nrm > 1e-7, std::to_string(lo));
            const std::vector<float> keep = net.w;
            const double eps = 3e-4;  // 더 크면 ReLU 꺾임·곡률 오차가 보인다
            for (size_t i = lo; i < hi; ++i) net.w[i] = float(keep[i] + eps * grad[i] / nrm);
            want = loss();
            for (size_t i = lo; i < hi; ++i) net.w[i] = float(keep[i] - eps * grad[i] / nrm);
            want = (want - loss()) / (2 * eps);
            net.w = keep;
            DOLUS_CHECK_MSG(std::abs(want - nrm) < 0.01 * nrm + 1e-3, std::to_string(lo) + " 수치 " + std::to_string(want) + " 역전파 " + std::to_string(nrm));
        }
        }
        return true;
    }});

    t.push_back({"zero", "ViT v1·v2 호환, v3 WDL·레지스터 저장, 관점 전환", [](std::string& msg) {
        zero::NetConfig c;
        c.d = c.mlp = 16;
        c.layers = 1;
        c.heads = 2;
        StateInfo si;
        Position pos;
        DOLUS_CHECK(pos.set("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1", si));
        zero::Features f;
        const zero::Features* ptr = &f;
        zero::Pass ps;
        for (int ver : {1, 2, 3}) {
            c.kind = ver == 1 ? zero::TK_INFO : zero::TK_SQUARE;
            c.registers = ver == 3 ? 4 : 0;
            c.wdl = ver == 3;
            zero::Net net(c);
            net.init(55);
            util::BinWriter b;
            if (ver == 3) net.write(b);
            else {  // 실제 예전 구조 그대로 생성
                b.bytes("D4ZN", 4);
                b.u32(ver);
                b.u32(c.d); b.u32(c.layers); b.u32(c.heads); b.u32(c.mlp); b.u32(c.tokens);
                if (ver == 2) b.u32(c.kind);
                b.u64(net.w.size());
                b.f32_array(net.w.data(), net.w.size());
            }
            util::BinReader r(b.data());
            auto restored = zero::Net::read(r, &msg);
            DOLUS_CHECK(restored && restored->cfg == c && restored->w == net.w);
            zero::extract(zero::board_of(pos), f, c.kind, c.tokens);
            float a, v;
            ps.forward(net, &ptr, 1, &a);
            ps.forward(*restored, &ptr, 1, &v);
            DOLUS_CHECK(a == v && (ps.wdl_prob(0) != nullptr) == c.wdl);
            zero::Agent agent(restored);
            for (const zero::MoveScore& m : agent.evaluate(pos)) {
                DOLUS_CHECK(m.hasWDL == (m.exact || c.wdl));
                if (m.exact) {
                    DOLUS_CHECK(m.wdl[zero::WDL_WIN] == 1 && m.wdl[zero::WDL_DRAW] == 0 && m.wdl[zero::WDL_LOSS] == 0);
                } else if (c.wdl) {
                    StateInfo child;
                    pos.do_move(m.move, child);
                    zero::extract(zero::board_of(pos), f, c.kind, c.tokens);
                    pos.undo_move(m.move);
                    ps.forward(*restored, &ptr, 1, &v);
                    const float* w = ps.wdl_prob(0);
                    DOLUS_CHECK(std::abs(m.score + v) < 1e-5);
                    DOLUS_CHECK(std::abs(m.wdl[zero::WDL_WIN] - w[zero::WDL_LOSS]) < 1e-6);
                    DOLUS_CHECK(std::abs(m.wdl[zero::WDL_DRAW] - w[zero::WDL_DRAW]) < 1e-6);
                    DOLUS_CHECK(std::abs(m.wdl[zero::WDL_LOSS] - w[zero::WDL_WIN]) < 1e-6);
                }
            }
            if (c.wdl) {
                // 극단적 로짓에서 확률이 0 에 가깝더라도 CE 가 유한하다.
                std::fill_n(net.w.begin() + long(net.wdlW), zero::WDL_NB * c.d, 0.0f);
                net.w[net.wdlB + zero::WDL_WIN] = -1000;
                net.w[net.wdlB + zero::WDL_LOSS] = 1000;
                ps.forward(net, &ptr, 1, &v);
                DOLUS_CHECK(ps.wdl_prob(0)[zero::WDL_LOSS] == 1.0f);
                DOLUS_CHECK(std::abs(ps.wdl_nll(0, zero::WDL_WIN) - 2000) < 1e-3);
            }
        }
        return true;
    }});

    t.push_back({"zero", "규칙 기반 지도학습 데이터의 정확한 증명", [](std::string& msg) {
        std::ostringstream out;
        const bool ok = zero::proof_tests(out);
        if (!ok) msg = out.str();
        return ok;
    }});

    t.push_back({"zero", "optimizer step 순환 학습률, WDL 미확정 마스킹", [](std::string& msg) {
        zero::ZeroConfig c;
        c.lr_cycle_steps = 10;
        c.warmup_steps = 2;
        c.lr_cycle_decay = 0.5;
        DOLUS_CHECK(c.valid(&msg));
        DOLUS_CHECK(zero::zero_lr(c, 0, 0) == c.lr_min);
        DOLUS_CHECK(std::abs(zero::zero_lr(c, 2, 0) - c.lr) < 1e-12);
        DOLUS_CHECK(std::abs(zero::zero_lr(c, 9, 1) - c.lr_min) < 1e-12);
        DOLUS_CHECK(zero::zero_lr(c, 10, 1) == c.lr_min);
        DOLUS_CHECK(zero::zero_lr(c, 12, 0) < c.lr && zero::zero_lr(c, 12, 0) > c.lr_min);
        const double lr = zero::zero_lr(c, 23, 12);
        c.max_gens *= 10;
        DOLUS_CHECK(zero::zero_lr(c, 23, 555) == lr);
        DOLUS_CHECK(zero::zero_lr(c, 1000002, 0) > c.lr_min);
        c.d_model = c.mlp = 16; c.layers = 1; c.heads = 2;
        zero::NetConfig nc;
        DOLUS_CHECK(c.net_config(nc));
        zero::Net net(nc);
        net.init(1);
        Position pos;
        StateInfo si;
        DOLUS_CHECK(pos.set(StartFEN, si));
        auto x = train::pack(pos);
        x.result = 2;
        zero::GradWorker gw;
        std::vector<float> grad;
        std::vector<const train::PackedSample*> b = {&x};
        gw.run(net, b, {0}, 1, grad);
        DOLUS_CHECK(gw.known == 0 && gw.wdl_loss == 0 && gw.correct == 0);
        for (size_t i = net.wdlW; i < net.w.size(); ++i) DOLUS_CHECK(grad[i] == 0);
        x.result = 1;
        gw.run(net, b, {0}, 1, grad);
        DOLUS_CHECK(gw.known == 1 && gw.wdl_loss > 0 && grad[net.wdlB] < 0);
        return true;
    }});

    t.push_back({"zero", "규칙 증명 사전학습과 자기대국 전환·재개", [](std::string& msg) {
        // run 이름은 테스트 전용. phase 완료 행에서 stop 을 걸어 재개 후 건너뛰는지 확인한다.
        struct StopAfterProof : std::stringbuf {
            std::atomic<bool>& stop;
            explicit StopAfterProof(std::atomic<bool>& s) : stop(s) {}
            int sync() override {
                if (str().find("사전학습 완료") != std::string::npos) stop = true;
                return 0;
            }
        };
        const int rc = std::system("rm -rf runs/.zeroprooftest runs/.zeroprooffull");
        (void)rc;
        zero::ZeroConfig c;
        c.d_model = c.mlp = 16; c.layers = 1; c.heads = 2;
        c.token_kind = "piece";
        c.pretrain_steps = 3; c.pretrain_samples = 24; c.pretrain_mate = 1;
        c.games_per_gen = 2; c.max_plies = 10; c.batch = 8; c.max_gens = 1;
        c.eval_every = 0;
        std::atomic<bool> stop{false};
        StopAfterProof sb(stop);
        std::ostream sink(&sb);
        zero::ZeroRun r(".zeroprooftest");
        DOLUS_CHECK_MSG(r.create(c, &msg) && r.train(1, 0, sink, &stop, &msg), msg);
        DOLUS_CHECK(r.gen == 0 && !r.pretraining_pending() && stop);
        zero::ZeroRun q(".zeroprooftest");
        std::ostringstream out;
        DOLUS_CHECK_MSG(q.open(&msg) && !q.pretraining_pending() && q.train(1, 0, out, nullptr, &msg), msg);
        DOLUS_CHECK(q.gen == 1 && out.str().find("사전학습 완료") == std::string::npos);
        DOLUS_CHECK(util::file_exists(q.dir() + "/pretrain.csv") && util::file_exists(q.dir() + "/wdl.csv"));
        zero::ZeroRun full(".zeroprooffull");
        DOLUS_CHECK_MSG(full.create(c, &msg) && full.train(1, 0, out, nullptr, &msg), msg);
        DOLUS_CHECK(full.gen == 1 && q.net->w == full.net->w);
        const int rc2 = std::system("rm -rf runs/.zeroprooftest runs/.zeroprooffull");
        (void)rc2;
        return true;
    }});

    t.push_back({"zero", "한 수 메이트 선택, 할인 목표값, 저장·재개", [](std::string& msg) {
        zero::ZeroConfig c;
        for (const char* kind : zero::TOKEN_KIND_KEY) {
        c.token_kind = kind;
        c.d_model = 16;
        c.layers = 1;
        c.heads = 2;
        c.mlp = 16;
        c.games_per_gen = 4;
        c.batch = 16;
        c.max_gens = 2;
        c.eval_every = 0;
        c.pretrain_steps = 0;
        c.lambda = 1;
        zero::NetConfig nc;
        DOLUS_CHECK(c.net_config(nc));
        auto net = std::make_shared<zero::Net>(nc);
        net->init(1);
        zero::Agent a(net);
        StateInfo si;
        Position p;
        p.set("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1", si);
        DOLUS_CHECK(game::to_uci(a.evaluate(p)[size_t(a.pick())].move) == "d1d8");
        // λ = 1: 목표값 = ±γ^(남은 수), 결과 부호와 일치
        int decisive = 0;
        for (uint64_t s = 0; s < 40; ++s) {
            std::vector<train::PackedSample> g;
            const zero::GameStats gs = zero::play_selfplay_game(a, c, s, g);
            decisive += gs.mate;
            for (const train::PackedSample& x : g) {
                const double want = gs.result ? x.result * std::pow(c.gamma, double(x.plies_to_end)) : 0.0;
                DOLUS_CHECK_MSG(std::abs(x.search_score / 32000.0 - want) < 1e-3, std::to_string(x.search_score) + " " + std::to_string(want * 32000));
            }
        }
        DOLUS_CHECK(decisive > 0);
        const int rc = std::system("rm -rf runs/.zerotest");
        (void)rc;
        std::string err;
        std::ostringstream sink;
        zero::ZeroRun r(".zerotest");
        DOLUS_CHECK_MSG(r.create(c, &err) && r.train(2, 0, sink, nullptr, &err), err);
        zero::ZeroRun q(".zerotest");
        DOLUS_CHECK_MSG(q.open(&err), err);
        DOLUS_CHECK(q.gen == 2 && q.net->w == r.net->w && zero::Net::load(q.net_path())->w == r.net->w);
        const int rc2 = std::system("rm -rf runs/.zerotest");
        (void)rc2;
        }
        return true;
    }});

    return t;
}

// group == "" 이면 전체. 반환값: 실패 수
inline int run_unit_tests(const std::string& group, std::ostream& out) {
    int pass = 0, fail = 0;
    for (const TestCase& tc : all_tests()) {
        if (!group.empty() && tc.group != group)
            continue;
        std::string msg;
        util::Stopwatch sw;
        const bool ok = tc.fn(msg);
        out << (ok ? "[PASS] " : "[FAIL] ") << tc.group << " / " << tc.name << " (" << sw.elapsed_ms() << " ms)";
        if (!ok) out << "\n       " << msg;
        out << "\n";
        (ok ? pass : fail)++;
    }
    out << "단위 테스트: " << pass << " 통과, " << fail << " 실패\n";
    return fail;
}

}  // namespace dolus::test
