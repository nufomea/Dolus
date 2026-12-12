// ======================================================================
// Dolus 3.0 — src/cli/train_cli.h
// ======================================================================
// 책임: `train ...` 명령.
//
// 포함할 내용:
//   - int run_train_command(const std::vector<std::string>& args) : new, config, start, resume, status, export, list
//   - 실행 중 stop/status 입력 처리
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "../train/train_loop.h"
#include "../util/input.h"

namespace dolus::cli {


inline void print_train_help(std::ostream& out) {
    out << "train new <name> fast|deep [from <net>]   실행 폴더(runs/<name>)와 기본 설정 생성\n"
           "train config <name> [키 값]               설정 보기 / 수정 (config.cfg)\n"
           "train start <name> [threads n] [workers n] [gens n]  시작 (체크포인트가 있으면 이어서)\n"
           "train resume <name> [threads n] [workers n] [gens n] 재개 (start 와 같음)\n"
           "  (실행 중) stop: 진행 중인 게임/배치를 마치고 저장 후 종료,  status: 진행 상황\n"
           "train status <name>                        세대, 게임 수, 샘플 수, 최근 loss\n"
           "train export <name> <file>                 현재 가중치를 .nnue 로 내보내기\n"
           "train list                                 실행 목록\n"
           "  threads n = 자기대국 동시 게임 수와 학습 쓰레드 수 (결과에는 영향 없음), gens n = 이번에 끝낼 총 세대 수(max_gens)\n";
}

// 학습 실행 (start/resume). 실행 중 입력: stop, status
inline int run_training(const std::string& name, const std::vector<std::string>& opts, std::ostream& out) {
    train::TrainRun run;
    std::string err;
    if (!run.open(name, &err)) {
        out << err << "\n";
        return 1;
    }
    auto& cfg = run.config();
    bool changed = false;
    for (size_t i = 0; i + 1 < opts.size(); i += 2) {
        const int v = std::max(0, std::atoi(opts[i + 1].c_str()));
        if (opts[i] == "threads" && v > 0) cfg.workers = cfg.train_threads = v, changed = true;
        else if (opts[i] == "workers" && v > 0) cfg.workers = v, changed = true;
        else if (opts[i] == "gens") cfg.max_gens = v, changed = true;
        else {
            out << "알 수 없는 옵션: " << opts[i] << "\n";
            return 1;
        }
    }
    if (changed) cfg.save(run.dir() + "/config.cfg");
    util::AsyncInput::instance().start();
    train::RunControl ctl;
    ctl.out = &out;
    ctl.on_poll = [&](const train::RunProgress& p) {
        std::string line;
        while (util::AsyncInput::instance().try_pop(line)) {
            const size_t b = line.find_first_not_of(" \t\r"), e = line.find_last_not_of(" \t\r");
            const std::string c = b == std::string::npos ? "" : line.substr(b, e - b + 1);
            if (c == "stop") {
                ctl.stop = true;
                out << "중단 요청: 진행 중인 작업을 마치고 저장합니다...\n" << std::flush;
            } else if (c == "status") out << "  " << train::format_progress(p) << "\n" << std::flush;
            else if (!c.empty()) out << "  (학습 중: stop 또는 status 만 받습니다)\n" << std::flush;
        }
    };
    out << "학습 " << name << ": 동시 게임 " << cfg.workers << ", 학습 쓰레드 " << cfg.train_threads
        << ", 목표 세대 " << (cfg.max_gens ? std::to_string(cfg.max_gens) : std::string("무한 (stop 까지)")) << "\n";
    return run.run(ctl);
}

inline int run_train_command(const std::vector<std::string>& w, std::ostream& out = std::cout) {
    if (w.size() < 2) {
        print_train_help(out);
        return 0;
    }
    const std::string& c = w[1];
    std::string err;
    if (c == "list") {
        const auto runs = train::list_runs();
        if (runs.empty()) out << "실행이 없습니다 (train new <name> fast)\n";
        for (const auto& n : runs) out << "  " << n << "\n";
        return 0;
    }
    if (w.size() < 3) {
        print_train_help(out);
        return 1;
    }
    const std::string& name = w[2];
    if (c == "new") {
        if (w.size() < 4 || (w[3] != "fast" && w[3] != "deep")) {
            out << "사용법: train new <name> fast|deep [from <net>]\n";
            return 1;
        }
        std::string from;
        if (w.size() >= 6 && w[4] == "from") from = w[5];
        if (!train::TrainRun::create(name, w[3] == "fast" ? train::TrainMode::FAST : train::TrainMode::DEEP, from, &err)) {
            out << "생성 실패: " << err << "\n";
            return 1;
        }
        out << "생성: " << train::run_dir(name) << "/config.cfg (train config " << name << " 로 확인, train start " << name
            << " 로 시작)\n";
        if (w[3] == "deep" && from.empty())
            out << "참고: 시작 망 없이 무작위 초기화로 시작합니다. 보통은 'train new " << name
                << " deep from runs/<모드A 실행>/nets/best.nnue' 처럼 모드 A 망에서 시작합니다.\n";
        return 0;
    }
    if (c == "config") {
        train::TrainConfig cfg;
        const std::string path = train::run_dir(name) + "/config.cfg";
        if (!cfg.load(path, &err)) {
            out << err << "\n";
            return 1;
        }
        if (w.size() >= 5) {
            if (!cfg.set(w[3], w[4], &err)) {
                out << "설정 실패 (" << w[3] << "): " << err << "\n";
                return 1;
            }
            cfg.save(path);
            out << w[3] << " = " << w[4] << "\n";
            return 0;
        }
        util::KvConfig kv;
        cfg.to_kv(kv);
        for (const auto& [k, v] : kv.items()) out << "  " << k << " = " << v << "\n";
        return 0;
    }
    if (c == "start" || c == "resume") return run_training(name, std::vector<std::string>(w.begin() + 3, w.end()), out);
    if (c == "status") return train::print_status(name, out) ? 0 : 1;
    if (c == "export") {
        if (w.size() < 4) {
            out << "사용법: train export <name> <file>\n";
            return 1;
        }
        return train::export_net(name, w[3], out) ? 0 : 1;
    }
    print_train_help(out);
    return 1;
}

}  // namespace dolus::cli
