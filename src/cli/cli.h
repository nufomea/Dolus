// ======================================================================
// Dolus 3 — src/cli/cli.h
// ======================================================================
// 책임: 메인 메뉴 REPL.
//
// 포함할 내용:
//   - int run_cli(int argc, char** argv) : 'uci' 입력(또는 ./dolus3 uci)이면 UCI 모드, 터미널이 아니면 배너·프롬프트 생략, 메뉴: play, analyze, review, train, test, bench, uci, set/show/save, help, quit
//
// 사용처: main.cpp
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "settings.h"
#include "../util/version.h"
#include "play_session.h"
#include "review_cli.h"
#include "train_cli.h"
#include "uci.h"
#include "../test/test_runner.h"

namespace dolus::cli {

inline void print_help() {
    std::cout << util::ENGINE_NAME << " (탐색·HCE·NNUE·학습 모드 A/B·UCI)\n"
                 "  play                 대국 세션 (기본: 엔진이 흑)\n"
                 "  analyze              분석 전용 세션\n"
                 "  play|analyze fen <FEN>  지정 국면에서 시작\n"
                 "  review <기보.pgn> [depth N] ...  기보 평가 (review 만 입력하면 도움말)\n"
                 "  set <키> <값>        설정 변경 (show 로 키 목록)\n"
                 "  show                 현재 설정\n"
                 "  save                 설정을 dolus.cfg 에 저장\n"
                 "  test ...             테스트 (test 만 입력하면 도움말)\n"
                 "  bench [깊이]         벤치마크 (노드 서명, NPS)\n"
                 "  net [file]           NNUE 망 불러오기 / 현재 망 보기\n"
                 "  help, quit\n"
                 "  train ...            NNUE 학습 (train 만 입력하면 도움말)\n"
                 "  uci                  UCI 모드 (GUI 연결; ./dolus3 uci 로도 시작)\n";
}

struct CliState {
    Settings settings;
    search::Engine engine;
};

inline void apply_engine_settings(CliState& st) { st.engine.set_options(st.settings.engine); }

// 반환값: 계속 실행이면 true
inline bool execute(CliState& st, const std::vector<std::string>& w, int& status) {
    if (w.empty()) return true;
    const std::string& c = w[0];
    if (c == "quit" || c == "exit") return false;
    if (c == "help") print_help();
    else if (c == "test") {
        status = test::run_test_command(w);
        // UCI 는 cli 계층이라 test 계층에서 부를 수 없다: test all / test uci 는 여기서 덧붙인다
        if (w.size() > 1 && (w[1] == "all" || w[1] == "uci")) {
            const bool u = uci_self_test(std::cout);
            if (!u) {
                status = 1;
                if (w[1] == "all") std::cout << "test all: 실패 (UCI)\n";
            }
        }
    }
    else if (c == "play" || c == "analyze") {
        apply_engine_settings(st);
        std::string why;
        if (!st.engine.ready(&why)) std::cout << "참고: " << why << "\n";
        PlaySession session(st.engine, st.settings, c == "analyze");
        if (w.size() >= 3 && w[1] == "fen") {  // play|analyze fen <FEN>
            std::string fen;
            for (size_t i = 2; i < w.size(); ++i) fen += (i > 2 ? " " : "") + w[i];
            session.run(fen);
        } else session.run();
    } else if (c == "set") {
        std::string err;
        if (w.size() < 3) std::cout << "set <키> <값>\n";
        else if (st.settings.apply_set(w[1], w[2], &err)) {
            apply_engine_settings(st);
            std::cout << w[1] << " = " << w[2] << "\n";
            if (w[1] == "net_path") sync_net_with_settings(st.settings, std::cout, false);
        } else std::cout << "설정 실패 (" << w[1] << "): " << err << "\n";
    } else if (c == "net") {  // net [file]
        if (w.size() > 1) {
            if (load_net_file(w[1], std::cout)) st.settings.engine.net_path = w[1];
        } else {
            const std::string p = eval::current_network_path();
            std::cout << "NNUE 망: " << (p.empty() ? "없음" : p) << " (설정 net_path: " << st.settings.engine.net_path << ")\n";
        }
    } else if (c == "show") st.settings.print(std::cout);
    else if (c == "save") std::cout << (st.settings.save() ? "저장: " : "저장 실패: ") << st.settings.path << "\n";
    else if (c == "bench") {  // bench [깊이] == test bench [깊이]
        std::vector<std::string> a = {"test", "bench"};
        if (w.size() > 1) a.push_back(w[1]);
        test::run_test_command(a);
    } else if (c == "train") status = run_train_command(w);
    else if (c == "review") status = run_review_command(w, st.settings);
    else if (c == "uci") {
        util::AsyncInput::instance().start();
        status = uci_loop(st.settings, st.engine);
        return false;  // UCI 의 quit = 프로그램 종료
    }
    else std::cout << "알 수 없는 명령: " << c << " (help 참고)\n";
    return true;
}

// 입력 쓰레드가 아직 표준 입력을 읽고 있으면(GUI·파이프가 열린 채 quit) 일반 종료는 stdio 정리에서
// stdin 잠금을 기다리며 멈춘다. 출력을 비운 뒤 바로 종료한다 (파일은 모두 이미 닫힘·동기화됨).
inline int exit_status(int status) {
    if (util::AsyncInput::instance().threaded() && !util::AsyncInput::instance().eof()) {
        std::cout << std::flush;
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(status);
    }
    return status;
}

// 인자가 있으면 그 명령 하나만 실행하고 종료: ./dolus3 test all
inline int run_cli(int argc, char** argv) {
    auto st = std::make_unique<CliState>();
    st->settings.load();
    apply_engine_settings(*st);
    sync_net_with_settings(st->settings, std::cout, true);  // net_path 가 있으면 시작 시 불러온다
    int status = 0;
    if (argc > 1) {
        std::vector<std::string> w(argv + 1, argv + argc);
        execute(*st, w, status);
        return exit_status(status);
    }
    util::AsyncInput::instance().start();
    // GUI 가 실행하면 표준 입력이 터미널이 아니다: 배너·프롬프트를 내보내지 않아 첫 'uci' 응답이 깨끗하게 나간다
    const bool interactive = util::stdin_is_terminal();
    if (interactive) {
        std::cout << util::ENGINE_NAME << " — help 로 명령 목록 보기\n";
        if (!eval::current_network_path().empty()) std::cout << "NNUE 망: " << eval::current_network_path() << "\n";
        std::string why;
        if (!st->engine.ready(&why)) std::cout << "참고: " << why << "\n";
    }
    std::string line;
    while (true) {
        if (interactive) std::cout << "dolus> " << std::flush;
        if (!util::AsyncInput::instance().wait_line(line)) break;
        if (!execute(*st, split_words(line), status)) break;
    }
    return exit_status(status);
}

}  // namespace dolus::cli
