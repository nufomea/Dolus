// ======================================================================
// Dolus 3 — src/cli/review_cli.h
// ======================================================================
// 책임: review 명령 (기보 평가). PGN 파일을 읽어 판마다 평가하고 JSON·PGN 파일을 쓴다.
//
// 포함할 내용:
//   - int run_review_command(const std::vector<std::string>& w, const Settings&)
//     review <기보.pgn> [depth N] [shallow N] [threads N] [hash MB] [net 파일] [out 이름]
//     결과: <이름>.review.json (웹 화면용), <이름>.review.pgn (기호·평가치 주석)
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/REVIEW.md
// ======================================================================
#pragma once

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../game/review.h"
#include "settings.h"

namespace dolus::cli {

inline void print_review_help() {
    std::cout << "review <기보.pgn> [depth N] [shallow N] [threads N] [hash MB] [net 파일] [out 이름]\n"
                 "  기보의 모든 포지션을 깊이 N(기본 20)으로 평가하고 수마다 기호를 붙인다 (시간 제한 없음).\n"
                 "  평가치는 NNUE. 낮은 탐색 깊이 기본 6. 결과: <이름>.review.json, <이름>.review.pgn\n"
                 "  기호: > 강제수, ?? 블런더, !! 탁월수, ! 유일수, !? 애매한 수, ?! 놓친 수, ? 실수 (docs/REVIEW.md)\n";
}

inline int run_review_command(const std::vector<std::string>& w, const Settings& settings) {
    if (w.size() < 2 || w[1] == "help") {
        print_review_help();
        return w.size() < 2 ? 1 : 0;
    }
    const std::string path = w[1];
    game::ReviewConfig cfg;
    search::EngineOptions opt = settings.engine;
    std::string out = path, net;
    if (out.size() > 4 && out.substr(out.size() - 4) == ".pgn") out.resize(out.size() - 4);
    for (size_t i = 2; i + 1 < w.size(); i += 2) {
        const std::string& k = w[i];
        const std::string& v = w[i + 1];
        try {
            if (k == "depth") cfg.depth = std::max(2, std::stoi(v));
            else if (k == "shallow") cfg.shallow = std::max(2, std::stoi(v));
            else if (k == "threads") opt.threads = std::max(1, std::stoi(v));
            else if (k == "hash") opt.hash_mb = size_t(std::max(1, std::stoi(v)));
            else if (k == "net") net = v;
            else if (k == "out") out = v;
            else {
                std::cout << "알 수 없는 인자: " << k << "\n";
                print_review_help();
                return 1;
            }
        } catch (...) {
            std::cout << "숫자가 아님: " << k << " " << v << "\n";
            return 1;
        }
    }
    if (!net.empty() && !load_net_file(net, std::cout)) return 1;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cout << "파일을 열 수 없음: " << path << "\n";
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::vector<game::PgnGame> games = game::parse_pgn(ss.str());
    if (games.empty()) {
        std::cout << "기보가 없음: " << path << "\n";
        return 1;
    }

    // 평가는 NNUE 로만, 근사 최선수 랜덤 선택은 끈다
    opt.eval_mode = eval::EvalMode::NNUE;
    opt.selection = search::SelectionPolicy{};
    opt.keep_tt = true;
    search::Engine deep;
    deep.set_options(opt);
    std::string why;
    if (!deep.ready(&why)) {
        std::cout << "NNUE 망이 필요합니다: " << why << " (review ... net <파일> 또는 set net_path)\n";
        return 1;
    }
    search::EngineOptions so = opt;  // 낮은 탐색: 1 쓰레드 (같은 입력이면 같은 결과)
    so.threads = 1;
    so.hash_mb = 16;
    search::Engine shallow;
    shallow.set_options(so);

    std::cout << "기보 " << games.size() << "판, 깊이 " << cfg.depth << " (낮은 탐색 " << cfg.shallow << "), 쓰레드 "
              << opt.threads << ", 망 " << eval::current_network_path() << "\n";
    std::vector<game::GameReview> res;
    for (size_t i = 0; i < games.size(); ++i) {
        const game::PgnGame& g = games[i];
        std::cout << "== " << (i + 1) << "판: " << game::pgn_tag(g, "White") << " - " << game::pgn_tag(g, "Black") << " ("
                  << g.moves.size() << "수 반)\n";
        if (!g.error.empty()) std::cout << "경고: " << g.error << (g.moves.empty() ? " (건너뜀)" : " (그 앞까지만 평가)") << "\n";
        res.push_back(game::review_game(g, deep, shallow, cfg, [](const std::string& s) { std::cout << s << "\n" << std::flush; }));
        std::cout << "끝: " << int(res.back().seconds) << "초\n";
    }
    const std::string jp = out + ".review.json", pp = out + ".review.pgn";
    std::ofstream(jp, std::ios::binary) << game::review_json(res);
    std::ofstream(pp, std::ios::binary) << game::review_pgn(res);
    std::cout << "저장: " << jp << ", " << pp << "\n";
    return 0;
}

}  // namespace dolus::cli
