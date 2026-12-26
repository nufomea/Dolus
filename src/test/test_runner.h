// ======================================================================
// Dolus 3 — src/test/test_runner.h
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

#include <atomic>
#include <cctype>
#include <chrono>
#include <thread>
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
           "test perft-suite [최대깊이] [파일]  data/perft_suite.epd (또는 data/<파일>) 검증. 예: perft-suite 5 perft960.epd\n"
           "test unit [그룹]             단위 테스트 (core, movegen, rules, notation, game, review, eval, nnue, search, smp, train, perft)\n"
           "test random-pos <N> [프로필] [seed]  무작위 학습 시작 포지션 N개 검증\n"
           "test bench [깊이]            고정 포지션 벤치, HCE (노드 서명, NPS)\n"
           "test bench-nnue [깊이] [128|256]  같은 벤치를 NNUE 경로로 (망 타입별 무작위 시험 망, 서명·NPS)\n"
           "test nnue-gen <file> [seed] [128|256]  무작위 시험 망 파일 생성 (파이프라인 시험용, 기력 없음)\n"
           "test match <A> <B> [games N] [time ms] [nodes N] [conc N] [sprt elo0 elo1] [960 on] [adj on] [seed N] [stop_after 초]\n"
           "                             엔진 대국 (프리셋: v1 = M3 탐색, v2 = M5~M9 탐색, v3 = v2+rfp·lmp·futility, v4 = 현재(v3+iir·see), hce_m4 = 현재 탐색 + M4 HCE 가중치,\n"
           "                             nnue:<file> = 현재 탐색 + 그 망). 프리셋(망 파일) 뒤 +기법/-기법: asp, nmp, lmr, history, checkext, rfp, iir, lmp, futility, see, exch\n"
           "                             (예: v4-see, v4-exch). 960 on: Chess960 배치 오프닝, adj on: 조기 판정,\n"
           "                             stop_after: 그 시간이 지나면 진행 중인 쌍만 마치고 멈춤 (여러 러너로 나눠 두고 합칠 때)\n"
           "test sprt-calc <W> <D> <L> <elo0> <elo1>  승·무·패 합계로 Elo ± 95% 구간과 SPRT 판정 (나눠 둔 결과 합치기)\n"
           "test uci                     UCI 자기 시험 (명령 시나리오 → 기대 출력)\n"
           "test all                     perft-suite(+960 깊이 4) + random-pos 2000 + unit + bench·bench-nnue 서명 + UCI\n";
}

// 대국 결과 한 줄 (test match, test sprt-calc 공통)
inline std::string format_sprt_line(const game::SprtState& st) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "+%d =%d -%d  (%d판)  Elo %+.1f  LLR %.2f [%.2f, %.2f]", st.w, st.d, st.l, st.games(), st.elo(),
                  st.llr(), st.lower(), st.upper());
    return buf;
}
inline std::string format_elo_ci(const game::SprtState& st) {
    char ci[160];
    std::snprintf(ci, sizeof(ci), "Elo (A − B): %+.1f ± %.1f (95%% 신뢰 구간 %+.1f \xE2\x80\xA6 %+.1f)", st.elo(), st.elo_error95(),
                  st.elo() - st.elo_error95(), st.elo() + st.elo_error95());
    return ci;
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
        // 인자 순서 무관: 숫자는 최대 깊이, 그 밖은 파일 이름
        int maxDepth = 0;
        std::string file = "perft_suite.epd";
        for (size_t i = 2; i < args.size(); ++i) {
            if (!args[i].empty() && std::isdigit(static_cast<unsigned char>(args[i][0]))) maxDepth = std::stoi(args[i]);
            else file = args[i];
        }
        return run_perft_suite(data_path(file), maxDepth, out) ? 0 : 1;
    }
    if (cmd == "uci") return 0;  // UCI 자기 시험은 cli 계층(cli.h)이 실행한다
    if (cmd == "unit")
        return run_unit_tests(args.size() > 2 ? args[2] : "", out) == 0 ? 0 : 1;
    if (cmd == "bench") {
        const int depth = args.size() > 2 ? std::stoi(args[2]) : BenchDepth;
        const BenchResult br = run_bench(depth, data_path("bench.epd"), out);
        if (!br.ok) return 1;
        if (depth == BenchDepth && BenchSignature != 0 && br.nodes != BenchSignature) {
            out << "서명 불일치: 기준 " << BenchSignature << " (탐색·평가가 바뀌었으면 BenchSignature 갱신)\n";
            return 1;
        }
        return 0;
    }
    if (cmd == "random-pos") {  // test random-pos <N> [uniform|game_like|balanced] [seed]
        const int n = args.size() > 2 ? std::max(1, std::stoi(args[2])) : 1000;
        game::RandomPosConfig cfg;
        if (args.size() > 3 && !game::parse_material_profile(args[3], cfg.profile)) {
            out << "프로필: uniform | game_like | balanced\n";
            return 1;
        }
        util::Rng rng(args.size() > 4 ? std::stoull(args[4]) : 1);
        int fail = 0, checks = 0, castles = 0;
        int64_t pieces = 0;
        util::Stopwatch sw;
        for (int i = 0; i < n; ++i) {
            StateInfo si;
            Position pos;
            std::string why;
            if (!game::generate_random_position(rng, cfg, pos, si) || !game::validate_position(pos, cfg, &why)) {
                if (++fail <= 5) out << "  실패: " << why << "\n";
                continue;
            }
            checks += pos.checkers() != 0;
            castles += pos.castling_rights() != 0;
            pieces += popcount(pos.pieces());
        }
        out << "무작위 포지션 " << n << "개 (" << game::material_profile_name(cfg.profile) << "): 실패 " << fail << ", 체크 중 "
            << checks << ", 캐슬링 권리 " << castles << ", 평균 기물 " << (n ? double(pieces) / n : 0.0) << ", " << sw.elapsed_ms()
            << " ms\n";
        return fail == 0 ? 0 : 1;
    }
    if (cmd == "bench-nnue") {
        const int depth = args.size() > 2 ? std::stoi(args[2]) : BenchDepth;
        const int hidden = args.size() > 3 ? std::stoi(args[3]) : eval::HIDDEN;
        if (!eval::valid_hidden(hidden)) {
            out << "사용법: test bench-nnue [깊이] [128|256]\n";
            return 1;
        }
        const BenchResult br = run_bench(depth, data_path("bench.epd"), out, true, true, hidden);
        if (!br.ok) return 1;
        const uint64_t sig = hidden == eval::HIDDEN ? NnueBenchSignature : NnueBenchSignature128;
        if (depth == BenchDepth && sig != 0 && br.nodes != sig) {
            out << "서명 불일치: 기준 " << sig << " (탐색·NNUE 가 바뀌었으면 NnueBenchSignature(128) 갱신)\n";
            return 1;
        }
        return 0;
    }
    if (cmd == "nnue-gen") {
        if (args.size() < 3) {
            out << "사용법: test nnue-gen <file> [seed] [128|256]\n";
            return 1;
        }
        const uint64_t seed = args.size() > 3 ? std::stoull(args[3]) : NnueBenchSeed;
        const int hidden = args.size() > 4 ? std::stoi(args[4]) : eval::HIDDEN;
        if (!eval::valid_hidden(hidden)) {
            out << "은닉 크기는 128 또는 256\n";
            return 1;
        }
        auto net = eval::make_random_network(seed, hidden);
        if (!eval::save_network(*net, args[2])) {
            out << "저장 실패: " << args[2] << "\n";
            return 1;
        }
        out << "무작위 시험 망 저장: " << args[2] << " (seed " << seed << ", H" << hidden << ", " << eval::nnue_file_size(hidden)
            << " 바이트). 학습되지 않은 망이라 기력은 의미가 없습니다.\n";
        return 0;
    }
    if (cmd == "match") {
        // 엔진: 프리셋(v1, v2, hce_m4) 또는 nnue:<망 파일> (현재 탐색 + 그 망 고정)
        auto preset = [&out](const std::string& name, search::EngineOptions& o, std::shared_ptr<const eval::Network>& net) {
            o.eval_mode = eval::EvalMode::HCE;
            o.hash_mb = 16;
            // 프리셋 뒤에 +기법 / -기법 으로 스위치 (예: v2+rfp+iir, v2-lmp, v4-see, v4-exch, nnue:a.nnue-iir)
            //   기본 기법: asp, nmp, lmr, history, checkext / Phase 2: rfp, iir, lmp, futility, see / HCE 교환 성향: exch
            auto parse_mods = [](const std::string& s, size_t from, std::vector<std::pair<std::string, bool>>& mods) {
                size_t i = s.find_first_of("+-", from);
                const size_t cut = i;
                while (i != std::string::npos && i < s.size()) {
                    const bool on = s[i] == '+';
                    const size_t j = s.find_first_of("+-", i + 1);
                    mods.push_back({s.substr(i + 1, j == std::string::npos ? std::string::npos : j - i - 1), on});
                    i = j;
                }
                return cut;
            };
            std::vector<std::pair<std::string, bool>> mods;
            std::string base = name;
            if (name.rfind("nnue:", 0) == 0) {
                // 망 경로에 + - 가 있을 수 있어 ".nnue" 뒤만 기법으로 본다
                const size_t ext = name.rfind(".nnue");
                const size_t endPath = ext == std::string::npos ? name.size() : ext + 5;
                parse_mods(name, endPath, mods);
                const std::string path = name.substr(5, endPath - 5);
                std::string err;
                auto n = eval::load_network(path, &err);
                if (!n) {
                    out << "망 불러오기 실패: " << path << " (" << err << ")\n";
                    return false;
                }
                net = std::shared_ptr<const eval::Network>(std::move(n));
                o.eval_mode = eval::EvalMode::NNUE;
            } else {
                const size_t cut = parse_mods(name, 0, mods);
                if (cut != std::string::npos) base = name.substr(0, cut);
                if (base == "v1") o.features = search::SearchFeatures::v1();
                else if (base == "v2") o.features = search::SearchFeatures::v2();
                else if (base == "v3") o.features = search::SearchFeatures::v3();  // iir·see 이전 기본 (v2 + rfp·lmp·futility)
                else if (base == "v4") o.features = search::SearchFeatures();      // 현재 기본 (v3 + iir·see)
                else if (base == "hce_m4") o.hce_weights = std::make_shared<eval::HceWeights>(eval::HceWeights::m4());
                else return false;
            }
            for (const auto& [f, on] : mods) {
                if (f == "exch") o.hce_exchange = on;
                else if (!o.features.set_phase2(f, on)) {
                    out << "알 수 없는 기법: " << f << " (asp, nmp, lmr, history, checkext, rfp, iir, lmp, futility, see, exch)\n";
                    return false;
                }
            }
            return true;
        };
        game::MatchConfig cfg;
        if (args.size() < 4 || !preset(args[2], cfg.a, cfg.net_a) || !preset(args[3], cfg.b, cfg.net_b)) {
            out << "사용법: test match <A> <B> [games N] [time ms] [nodes N] [conc N] [sprt elo0 elo1] [960 on] [adj on] [seed N] [stop_after 초]\n"
                   "  A, B = v1 | v2 | v3 | v4 | hce_m4 | nnue:<망 파일> (뒤에 +기법/-기법)\n";
            return 1;
        }
        cfg.nameA = args[2];
        cfg.nameB = args[3];
        cfg.limits.time_ms = 100;
        int stopAfter = 0;
        for (size_t i = 4; i + 1 < args.size(); i += 2) {
            const std::string& k = args[i];
            if (k == "games") cfg.games = std::stoi(args[i + 1]);
            else if (k == "time") cfg.limits.time_ms = std::stoll(args[i + 1]);
            else if (k == "nodes") { cfg.limits.nodes = std::stoull(args[i + 1]); cfg.limits.time_ms = 0; }
            else if (k == "conc") cfg.concurrency = std::stoi(args[i + 1]);
            else if (k == "seed") cfg.seed = std::stoull(args[i + 1]);
            else if (k == "stop_after") stopAfter = std::max(0, std::stoi(args[i + 1]));
            else if (k == "960") cfg.chess960 = args[i + 1] == "on" || args[i + 1] == "1";
            else if (k == "adj") cfg.adj.enabled = args[i + 1] == "on" || args[i + 1] == "1";
            else if (k == "sprt" && i + 2 < args.size()) {
                cfg.sprt = true;
                cfg.sprt_params.elo0 = std::stod(args[i + 1]);
                cfg.sprt_params.elo1 = std::stod(args[i + 2]);
                ++i;
            }
        }
        out << cfg.nameA << " 대 " << cfg.nameB << ": 최대 " << cfg.games << "판, 수당 "
            << (cfg.limits.nodes ? std::to_string(cfg.limits.nodes) + " 노드" : std::to_string(cfg.limits.time_ms) + " ms")
            << ", 동시 " << cfg.concurrency << (cfg.chess960 ? ", Chess960 오프닝" : "") << (cfg.adj.enabled ? ", 조기 판정" : "")
            << "\n";
        // stop_after: 시간이 되면 stop → 진행 중인 쌍(두 판)은 마저 두고 멈춘다
        std::atomic<bool> stop{false}, finished{false};
        std::thread timer;
        if (stopAfter > 0)
            timer = std::thread([&]() {
                const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(stopAfter);
                while (!finished.load() && std::chrono::steady_clock::now() < end)
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                stop = true;
            });
        const game::SprtState st = game::run_match(cfg, [&](const game::MatchProgress& p) {
            out << "  " << format_sprt_line(p.state) << "  " << p.last_game << "\n" << std::flush;
        }, &stop);
        finished = true;
        if (timer.joinable()) timer.join();
        out << "결과: " << format_sprt_line(st);
        if (cfg.sprt) out << "  → " << (st.decide() > 0 ? "H1 채택 (A가 더 강함)" : st.decide() < 0 ? "H0 채택" : "판정 없음");
        out << "\n" << format_elo_ci(st);
        if (!cfg.sprt)  // 고정 판수: 참고로 SPRT(0, 10) 판정도 (A 가 10 Elo 이상 강한가 / 0 이하인가)
            out << "\nSPRT(" << st.elo0 << ", " << st.elo1 << ") 참고 판정: "
                << (st.decide() > 0 ? "H1 (A가 더 강함)" : st.decide() < 0 ? "H0 (A가 강하다고 볼 수 없음)" : "판정 없음");
        out << "\n";
        return 0;
    }
    if (cmd == "sprt-calc") {
        if (args.size() < 7) {
            out << "사용법: test sprt-calc <W> <D> <L> <elo0> <elo1>\n";
            return 1;
        }
        game::SprtState st;
        try {
            st.w = std::stoi(args[2]);
            st.d = std::stoi(args[3]);
            st.l = std::stoi(args[4]);
            st.elo0 = std::stod(args[5]);
            st.elo1 = std::stod(args[6]);
        } catch (...) {
            out << "숫자가 아닙니다\n";
            return 1;
        }
        if (st.w < 0 || st.d < 0 || st.l < 0 || !(st.elo0 < st.elo1)) {
            out << "W·D·L 은 0 이상, elo0 < elo1 이어야 합니다\n";
            return 1;
        }
        out << "결과: " << format_sprt_line(st) << "  → "
            << (st.decide() > 0 ? "H1 채택 (A가 더 강함)" : st.decide() < 0 ? "H0 채택" : "판정 없음") << "\n"
            << format_elo_ci(st) << "\n"
            << "decision=" << st.decide() << "\n";
        return 0;
    }
    if (cmd == "all") {
        bool a = run_perft_suite(data_path("perft_suite.epd"), 0, out);
        a = run_perft_suite(data_path("perft960.epd"), 4, out) && a;  // Chess960 96개, 깊이 4
        a = run_test_command({"test", "random-pos", "2000"}, out) == 0 && a;
        const bool b = run_unit_tests("", out) == 0;
        const BenchResult br = run_bench(BenchDepth, data_path("bench.epd"), out, false);
        bool c = br.ok && (BenchSignature == 0 || br.nodes == BenchSignature);
        if (br.ok && !c) out << "벤치 서명 불일치: 기준 " << BenchSignature << "\n";
        const BenchResult bn = run_bench(BenchDepth, data_path("bench.epd"), out, false, true);
        const BenchResult bs = run_bench(BenchDepth, data_path("bench.epd"), out, false, true, eval::HIDDEN_SMALL);
        const bool d = bn.ok && (NnueBenchSignature == 0 || bn.nodes == NnueBenchSignature) && bs.ok
                    && (NnueBenchSignature128 == 0 || bs.nodes == NnueBenchSignature128);
        if (bn.ok && !d) out << "NNUE 벤치 서명 불일치: 기준 H256 " << NnueBenchSignature << ", H128 " << NnueBenchSignature128 << "\n";
        c = c && d;
        out << "test all: " << (a && b && c ? "전부 통과" : "실패 있음") << "\n";
        return a && b && c ? 0 : 1;
    }
    out << "알 수 없는 테스트 명령: " << cmd << "\n";
    print_test_help(out);
    return 1;
}

}  // namespace dolus::test
