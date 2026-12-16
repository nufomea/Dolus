// ======================================================================
// Dolus 3 — src/cli/play_session.h
// ======================================================================
// 책임: 대국/분석 세션 (DESIGN §7.2).
//
// 포함할 내용:
//   - class PlaySession { run(); 명령: new, 수 입력(UCI/SAN), go(대신 두기), hint, swap, undo/redo, flip, resign, analysis on/off, analyze/stop, limit, threads, hash, evalmode, net, random, stats, history, eval, board, moves, fen, pgn, clearhash, quit }
//   - 엔진 차례면 자동 탐색, 종료 사유 출력, GameStats 기록
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <chrono>
#include <string>
#include <vector>

#include "settings.h"
#include "../util/version.h"
#include "board_view.h"
#include "../game/game.h"
#include "../game/random_pos.h"
#include "../search/engine.h"
#include "../eval/evaluate.h"
#include "../util/input.h"

namespace dolus::cli {

using namespace core;

inline std::vector<std::string> split_words(const std::string& line) {
    std::istringstream ss(line);
    std::vector<std::string> w;
    std::string s;
    while (ss >> s) w.push_back(s);
    return w;
}

// HCE 카테고리 분해 표 + 현재 모드 평가
inline void print_eval(std::ostream& out, Position& pos, search::Engine& engine) {
    eval::PawnCache pc(256);
    eval::HceBreakdown bd;
    const Color stm = pos.side_to_move();
    const Value hceStm = eval::evaluate_hce(pos, pc, &bd, eval::g_hceWeights, engine.options().hce_exchange);  // 차례 기준 (bd.sum 은 백 기준)
    char buf[160];
    out << "HCE 카테고리 (배수·tapered 적용, 폰 단위; 표는 백·흑 각각과 백-흑)\n";
    std::snprintf(buf, sizeof(buf), "  %-14s %8s %8s %9s\n", "카테고리", "백", "흑", "백-흑");
    out << buf;
    for (int c = 0; c < eval::CAT_NB; ++c) {
        std::snprintf(buf, sizeof(buf), "  %d. %-11s %+8.2f %+8.2f %+9.2f\n", c + 1, eval::category_name(c),
                      bd.white[c] / 100.0, bd.black[c] / 100.0, bd.total[c] / 100.0);
        out << buf;
    }
    if (engine.options().hce_exchange) {
        std::snprintf(buf, sizeof(buf), "  교환 성향 (백 기준): %+.2f\n", bd.exchange / 100.0);
        out << buf;
    }
    std::snprintf(buf, sizeof(buf), "  HCE 합계: %s (%s, 백 기준 %s)  (phase %d/24)\n", search::format_score(hceStm).c_str(),
                  search::side_label(stm), search::format_score(bd.sum).c_str(), bd.phase);
    out << buf;
    const auto mode = engine.options().eval_mode;
    out << "  엔진 평가 모드: " << eval::eval_mode_name(mode);
    std::string why;
    if (!engine.ready(&why)) out << " — " << why << "\n";
    else out << " → " << search::format_score(eval::evaluate(pos, engine.eval_context())) << " (" << search::side_label(stm) << ")\n";
    if (const auto net = eval::current_network()) {
        const Value nn = eval::evaluate_full(*net, pos);
        out << "  NNUE 단독: " << search::format_score(nn) << " (" << search::side_label(stm) << ")  ("
            << eval::current_network_path() << ")\n";
    }
}

class PlaySession {
public:
    PlaySession(search::Engine& engine, Settings& settings, bool analysisOnly)
        : engine_(engine), settings_(settings), analysisMode_(analysisOnly) {
        engineSide_[WHITE] = false;
        engineSide_[BLACK] = !analysisOnly;
    }

    void run(const std::string& startFen = StartFEN) {
        std::cout << (analysisMode_ ? "분석 세션" : "대국 세션") << " — help 로 명령 보기, quit 로 메뉴 복귀\n";
        if (!new_game(startFen)) new_game(StartFEN);
        std::string line;
        while (true) {
            maybe_engine_moves();
            std::cout << (analysisMode_ ? "analyze> " : "play> ") << std::flush;
            if (!util::AsyncInput::instance().wait_line(line)) break;
            if (!handle(split_words(line))) break;
        }
    }

    // 테스트·스크립트용: 한 줄 실행 (false = 세션 종료)
    bool execute(const std::string& line) {
        const bool r = handle(split_words(line));
        maybe_engine_moves();
        return r;
    }
    const game::Game& game() const { return game_; }

private:
    // ------------------------------------------------------------ 진행
    bool new_game(const std::string& fen) {
        std::string err;
        if (!game_.start(fen, &err)) {
            std::cout << "FEN 오류: " << err << "\n";
            return false;
        }
        engine_.new_game();
        gstats_.clear();
        clockOn_ = settings_.clock_min > 0;
        clock_[WHITE] = clock_[BLACK] = int64_t(settings_.clock_min) * 60000;
        turnTimer_.start();
        show_board();
        report_end();
        return true;
    }

    void show_board() { print_board(std::cout, game_.pos(), flipped_, game_.last_move()); }

    // 종료 사유 출력. 이번 대국의 종료를 처음 알릴 때는 지금까지의 수순(번호 붙은 SAN)도 함께 출력한다
    void report_end() {
        if (!game_.over()) {
            endShown_ = false;
            return;
        }
        std::cout << "대국 종료: " << game::termination_name(game_.termination()) << " (" << game_.result_string() << ")\n";
        if (endShown_) return;
        endShown_ = true;
        print_move_list();
    }

    void print_move_list() {
        if (game_.start_fen() != normalized_start_fen()) std::cout << "시작 FEN: " << game_.start_fen() << "\n";
        std::cout << "수순 (" << game_.ply_count() << " ply):\n" << game_.movetext(78);
    }

    static const std::string& normalized_start_fen() {
        static const std::string f = [] {
            Position p;
            StateInfo s;
            p.set(StartFEN, s);
            return p.fen();
        }();
        return f;
    }

    // 수 하나를 둔 뒤 공통 처리 (시계, 출력, 분석 모드)
    void after_move(Color mover) {
        if (clockOn_) {
            clock_[mover] -= turnTimer_.elapsed_ms();
            if (clock_[mover] <= 0) game_.timeout(mover);
            else clock_[mover] += int64_t(settings_.clock_inc_sec) * 1000;
        }
        turnTimer_.start();
        show_board();
        if (clockOn_) print_clock();
        report_end();
        if (analysisMode_ && !game_.over()) {
            const auto r = think(settings_.limits, false);
            if (r.ok && r.best) print_result_line("분석", r);
        }
    }

    void print_clock() {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "시계  백 %lld:%02lld  흑 %lld:%02lld\n", (long long)(clock_[WHITE] / 60000),
                      (long long)(clock_[WHITE] / 1000 % 60), (long long)(clock_[BLACK] / 60000), (long long)(clock_[BLACK] / 1000 % 60));
        std::cout << buf;
    }

    bool engine_to_move() const {
        return !analysisMode_ && !game_.over() && engineSide_[game_.pos().side_to_move()];
    }

    void maybe_engine_moves() {
        if (pause_check()) return;
        while (engine_to_move()) {
            if (!engine_play()) break;
        }
    }

    // 엔진이 현재 차례 수를 둔다
    bool engine_play() {
        const Color us = game_.pos().side_to_move();
        search::SearchLimits l = limits_for_move();
        if (l.unlimited() && !l.infinite) {
            std::cout << "제한이 없습니다: stop 을 입력하면 그때까지의 최선수를 둡니다.\n";
            l.infinite = true;
        }
        const auto r = think(l, settings_.live_stats);
        if (!r.ok) {
            std::cout << "엔진이 둘 수 없습니다: " << r.error << "\n";
            engineSide_[WHITE] = engineSide_[BLACK] = false;
            std::cout << "엔진 담당 색을 해제했습니다. (설정 후 `go` 또는 `new` 로 다시 시작)\n";
            return false;
        }
        if (!r.best) return false;
        const std::string san = game::to_san(game_.pos(), r.best);
        game_.play(r.best);
        search::GameStatEntry e;
        e.ply = int(game_.ply_count());
        e.san = san;
        e.mover = r.stm;
        e.score_mover = r.score_stm;
        e.depth = r.last.depth;
        e.nodes = r.stats.nodes;
        e.time_ms = r.stats.time_ms;
        gstats_.push_back(e);
        print_result_line(std::string("엔진 (") + (us == WHITE ? "백" : "흑") + ")", r, san);
        after_move(us);
        return true;
    }

    search::SearchLimits limits_for_move() const {
        search::SearchLimits l = settings_.limits;
        if (clockOn_) {
            l.wtime = std::max<int64_t>(1, clock_[WHITE]);
            l.btime = std::max<int64_t>(1, clock_[BLACK]);
            l.winc = l.binc = int64_t(settings_.clock_inc_sec) * 1000;
        }
        return l;
    }

    search::SearchResult think(const search::SearchLimits& l, bool live) {
        auto onIter = [&](const search::IterationInfo& it) {
            if (live) std::cout << search::format_iteration_cli(it, game::pv_to_san(game_.pos(), it.pv)) << "\n";
        };
        auto poll = [] { return util::AsyncInput::instance().poll_stop(); };
        lastResult_ = engine_.go(game_.start_fen(), game_.moves(), l, onIter, poll);
        haveResult_ = lastResult_.ok;
        return lastResult_;
    }

    void print_result_line(const std::string& who, const search::SearchResult& r, std::string san = "") {
        if (san.empty()) san = game::to_san(game_.pos(), r.best);
        const auto& s = r.stats;
        std::cout << who << ": " << san << "  (" << search::format_score(r.score_stm) << " " << search::side_label(r.stm) << ", d " << r.last.depth
                  << ", " << search::format_count(s.nodes) << " 노드, "
                  << search::format_nps(s.time_ms ? s.nodes * 1000 / uint64_t(s.time_ms) : s.nodes) << " nps, "
                  << s.time_ms / 1000.0 << "s)  " << eval_bar(r.score_stm) << "\n";
        if (s.candidates > 1)
            std::cout << "  랜덤 선택: 후보 " << s.candidates << "개 중 " << (s.chosen == s.original_best ? "최선수 유지" : "다른 수")
                      << " (원래 최선 " << game::to_uci(s.original_best) << ")\n";
    }

    // ------------------------------------------------------------ 명령
    bool handle(const std::vector<std::string>& w) {
        if (w.empty()) return true;
        const std::string& c = w[0];
        auto arg = [&](size_t i, const std::string& def = "") { return i < w.size() ? w[i] : def; };
        auto rest = [&](size_t i) {
            std::string s;
            for (size_t k = i; k < w.size(); ++k) s += (k > i ? " " : "") + w[k];
            return s;
        };

        if (c == "quit" || c == "exit") return false;
        if (c == "help") { print_help(); return true; }

        if (c == "new") {
            size_t i = 1;
            const std::string side = arg(1);
            if (side == "w" || side == "b" || side == "both" || side == "none") {
                engineSide_[WHITE] = side == "w" || side == "both";
                engineSide_[BLACK] = side == "b" || side == "both";
                i = 2;
            }
            if (arg(i) == "random") {  // 학습과 같은 분포 (무작위 포지션 70% + Chess960 배치·8수 30%)
                util::Rng rng(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1);
                new_game(game::random_start_fen(rng, game::RandomPosConfig{}));
                return true;
            }
            new_game(arg(i) == "fen" ? rest(i + 1) : std::string(StartFEN));
            return true;
        }
        if (c == "go") {
            if (game_.over()) { report_end(); return true; }
            engine_play();
            return true;
        }
        if (c == "hint") {
            if (game_.over()) { report_end(); return true; }
            const auto r = think(settings_.limits.unlimited() ? quick_limits() : settings_.limits, settings_.live_stats);
            if (!r.ok) std::cout << r.error << "\n";
            else if (r.best) {
                print_result_line("힌트", r);
                std::cout << "  pv: " << game::pv_to_san(game_.pos(), r.last.pv) << "\n";
            }
            return true;
        }
        if (c == "swap") {
            std::swap(engineSide_[WHITE], engineSide_[BLACK]);
            std::cout << "엔진 담당: " << sides_text() << "\n";
            return true;
        }
        if (c == "undo") {
            int n = arg(1).empty() ? 0 : std::max(1, std::stoi(arg(1)));
            if (n == 0) {  // 기본: 사람 차례까지
                n = 1;
                if (!analysisMode_ && game_.ply_count() >= 2) {
                    const Color afterOne = ~game_.pos().side_to_move();  // 1수 무른 뒤 차례
                    if (engineSide_[afterOne]) n = 2;
                }
            }
            const int done = game_.undo(n);
            endShown_ = false;
            std::cout << done << "수 무름\n";
            show_board();
            // 무른 직후 엔진 차례가 되어도 바로 두지 않도록 일시 정지
            pauseEngineOnce_ = true;
            return true;
        }
        if (c == "redo") {
            const int done = game_.redo(arg(1).empty() ? 1 : std::max(1, std::stoi(arg(1))));
            std::cout << done << "수 다시 둠\n";
            show_board();
            report_end();
            return true;
        }
        if (c == "save") {  // 세션에서 바꾼 제한·엔진 옵션을 dolus.cfg 에 저장
            std::cout << (settings_.save() ? "저장: " : "저장 실패: ") << settings_.path << "\n";
            return true;
        }
        if (c == "movelist" || c == "line") {
            print_move_list();
            return true;
        }
        if (c == "flip") { flipped_ = !flipped_; show_board(); return true; }
        if (c == "resign") {
            if (game_.over()) { report_end(); return true; }
            Color loser = game_.pos().side_to_move();
            if (engineSide_[loser] && !engineSide_[~loser]) loser = ~loser;
            game_.resign(loser);
            report_end();
            return true;
        }
        if (c == "analysis") {
            analysisMode_ = arg(1) != "off";
            std::cout << "분석만 모드: " << (analysisMode_ ? "켬 (엔진은 두지 않고 매 수 평가)" : "끔") << "\n";
            return true;
        }
        if (c == "analyze") {
            search::SearchLimits l;
            if (w.size() >= 3) {
                if (!parse_limit(arg(1), arg(2), l)) return true;
            } else {
                l.infinite = true;
                std::cout << "무한 분석: stop 입력으로 중단\n";
            }
            const auto r = think(l, true);
            if (!r.ok) std::cout << r.error << "\n";
            else if (r.best) print_result_line("분석", r);
            return true;
        }
        if (c == "limit") {
            if (w.size() < 2 || arg(1) == "show") { print_limits(); return true; }
            if (arg(1) == "off") {
                settings_.limits = search::SearchLimits();
                settings_.clock_min = settings_.clock_inc_sec = 0;
                clockOn_ = false;
                print_limits();
                return true;
            }
            if (arg(1) == "clock") {
                settings_.clock_min = std::max(0, std::stoi(arg(2, "0")));
                settings_.clock_inc_sec = std::max(0, std::stoi(arg(3, "0")));
                clockOn_ = settings_.clock_min > 0;
                clock_[WHITE] = clock_[BLACK] = int64_t(settings_.clock_min) * 60000;
                turnTimer_.start();
                print_limits();
                return true;
            }
            search::SearchLimits l = settings_.limits;
            if (parse_limit(arg(1), arg(2), l, true)) settings_.limits = l;
            print_limits();
            return true;
        }
        if (c == "threads" || c == "hash" || c == "evalmode" || c == "net" || c == "random") {
            engine_option(w);
            return true;
        }
        if (c == "stats") {
            if (arg(1) == "live") {
                settings_.live_stats = arg(2) != "off";
                std::cout << "실시간 반복 정보: " << (settings_.live_stats ? "켬" : "끔") << "\n";
            } else if (!haveResult_) std::cout << "아직 탐색 결과가 없습니다.\n";
            else {
                std::cout << search::format_stats_cli(lastResult_.stats);
                const auto& ptn = lastResult_.stats.per_thread_nodes;
                if (ptn.size() > 1) {
                    std::cout << "  쓰레드별 노드 ";
                    for (size_t i = 0; i < ptn.size(); ++i) std::cout << (i ? ", " : "") << "#" << i << " " << search::format_count(ptn[i]);
                    std::cout << "\n";
                }
                if (lastResult_.stats.candidates > 1)
                    std::cout << "  랜덤 선택    후보 " << lastResult_.stats.candidates << ", 고른 수 " << game::to_uci(lastResult_.stats.chosen)
                              << ", 원래 최선 " << game::to_uci(lastResult_.stats.original_best) << "\n";
                for (const auto& it : lastResult_.stats.iterations)
                    std::cout << "  d" << it.depth << "  " << search::format_score(it.score_stm) << " (" << search::side_label(it.stm) << ")  "
                              << search::format_count(it.nodes) << " 노드  " << it.time_ms << "ms\n";
            }
            return true;
        }
        if (c == "history") {
            if (gstats_.empty()) std::cout << "엔진이 둔 수가 없습니다.\n";
            for (const auto& e : gstats_)
                std::cout << "  " << (e.ply + 1) / 2 << (e.ply % 2 ? ". " : "... ") << e.san << "  "
                          << search::format_score(e.score_mover) << " (" << search::side_label(e.mover) << ")  d" << e.depth << "  "
                          << search::format_count(e.nodes) << " 노드  " << e.time_ms << "ms  " << eval_bar(e.score_mover, 10) << "\n";
            return true;
        }
        if (c == "eval") { print_eval(std::cout, game_.pos(), engine_); return true; }
        if (c == "board") { show_board(); return true; }
        if (c == "moves") {
            std::string s;
            for (const ExtMove& em : MoveList<LEGAL>(game_.pos())) s += game::to_san(game_.pos(), em.move) + " ";
            std::cout << "합법수 (" << count_legal(game_.pos()) << "): " << s << "\n";
            return true;
        }
        if (c == "fen") { std::cout << game_.pos().fen() << "\n"; return true; }
        if (c == "pgn") {
            std::map<std::string, std::string> tags;
            tags["White"] = engineSide_[WHITE] ? util::ENGINE_NAME : "사람";
            tags["Black"] = engineSide_[BLACK] ? util::ENGINE_NAME : "사람";
            const std::string pgn = game_.pgn(tags);
            if (w.size() >= 2) {
                std::ofstream f(arg(1));
                f << pgn;
                std::cout << (f ? "저장: " + arg(1) : "저장 실패: " + arg(1)) << "\n";
            } else std::cout << pgn;
            return true;
        }
        if (c == "clearhash") { engine_.clear_hash(); std::cout << "TT 비움\n"; return true; }

        // 그 외: 수 입력
        if (game_.over()) { report_end(); return true; }
        const Move m = game::parse_move(game_.pos(), c);
        if (m == MOVE_NONE) {
            std::cout << "알 수 없는 명령 또는 불법 수: " << c << " (help, moves 참고)\n";
            return true;
        }
        const Color us = game_.pos().side_to_move();
        game_.play(m);
        after_move(us);
        return true;
    }

    // 무른 직후 한 번은 엔진이 자동으로 두지 않는다 (사람이 다시 생각할 수 있게)
    bool pause_check() {
        if (pauseEngineOnce_) {
            pauseEngineOnce_ = false;
            return true;
        }
        return false;
    }

    search::SearchLimits quick_limits() const {
        search::SearchLimits l;
        l.time_ms = 2000;
        return l;
    }

    bool parse_limit(const std::string& key, const std::string& val, search::SearchLimits& l, bool keepOthers = false) {
        try {
            if (!keepOthers) l = search::SearchLimits();
            if (key == "time") l.time_ms = std::stoll(val);
            else if (key == "nodes") l.nodes = std::stoull(val);
            else if (key == "depth") l.depth = std::stoi(val);
            else {
                std::cout << "제한 종류: time <ms> | nodes <n> | depth <d> | clock <분> <증가초> | off\n";
                return false;
            }
        } catch (...) {
            std::cout << "숫자를 입력하세요: " << val << "\n";
            return false;
        }
        return true;
    }

    void print_limits() const {
        const auto& l = settings_.limits;
        std::cout << "제한: 시간 " << (l.time_ms ? std::to_string(l.time_ms) + "ms" : "없음") << ", 노드 "
                  << (l.nodes ? std::to_string(l.nodes) : "없음") << ", 깊이 " << (l.depth ? std::to_string(l.depth) : "없음")
                  << ", 시계 " << (settings_.clock_min ? std::to_string(settings_.clock_min) + "분 +" + std::to_string(settings_.clock_inc_sec) + "초" : "없음")
                  << "\n";
    }

    void engine_option(const std::vector<std::string>& w) {
        auto opt = engine_.options();
        const std::string& c = w[0];
        const std::string v = w.size() > 1 ? w[1] : "";
        if (c == "threads" && !v.empty()) {
            opt.threads = std::max(1, std::stoi(v));
            std::cout << "threads = " << opt.threads << " (Lazy SMP)\n";
        } else if (c == "hash" && !v.empty()) {
            opt.hash_mb = size_t(std::max(1, std::stoi(v)));
            std::cout << "hash = " << opt.hash_mb << "MB (TT 재할당)\n";
        } else if (c == "evalmode" && !v.empty()) {
            eval::EvalMode m;
            if (!eval::parse_eval_mode(v, m)) {
                std::cout << "evalmode nnue|hce|hybrid [w]\n";
                return;
            }
            opt.eval_mode = m;
            if (m == eval::EvalMode::HYBRID && w.size() > 2) opt.hce_weight = std::clamp(std::stod(w[2]), 0.0, 1.0);
            std::cout << "평가 모드 = " << v;
            if (m == eval::EvalMode::HYBRID) std::cout << " (HCE 비중 " << opt.hce_weight << ")";
            std::cout << " — TT 초기화\n";
            std::string why;
            settings_.engine = opt;
            engine_.set_options(opt);
            if (!engine_.ready(&why)) std::cout << "주의: " << why << "\n";
            return;
        } else if (c == "net") {  // net [file]: 공유 망 교체 (다음 탐색에서 TT 를 비운다)
            if (v.empty()) {
                const std::string p = eval::current_network_path();
                std::cout << "NNUE 망: " << (p.empty() ? "없음" : p) << "\n";
            } else if (load_net_file(v, std::cout)) {
                settings_.engine.net_path = v;
                std::string why;
                if (!engine_.ready(&why)) std::cout << "주의: " << why << "\n";
            }
            return;
        } else if (c == "random") {  // random <cp> [until_ply] [후보 K] [uniform|weighted] [temp]
            if (v.empty()) {
                const auto& s = opt.selection;
                std::cout << "random: " << (s.random_margin_cp ? std::to_string(s.random_margin_cp) + "cp" : "끔")
                          << ", ply 상한 " << s.random_until_ply << ", 후보 " << s.random_max_candidates << ", "
                          << (s.weighted ? "weighted (T=" + std::to_string(s.temperature) + ")" : "uniform") << "\n"
                          << "사용법: random <cp> [until_ply] [K] [uniform|weighted] [온도]  (random 0 = 끔)\n";
                return;
            }
            auto& s = opt.selection;
            s.random_margin_cp = std::max(0, std::stoi(v));
            if (w.size() > 2) s.random_until_ply = std::max(0, std::stoi(w[2]));
            if (w.size() > 3) s.random_max_candidates = std::max(2, std::stoi(w[3]));
            if (w.size() > 4) s.weighted = w[4] == "weighted";
            if (w.size() > 5) s.temperature = std::max(0.01, std::stod(w[5]));
            std::cout << "근사 최선수 랜덤 선택: " << (s.random_margin_cp ? std::to_string(s.random_margin_cp) + "cp 이내" : "끔") << "\n";
        } else {
            std::cout << "사용법: threads <n> | hash <MB> | evalmode nnue|hce|hybrid [w] | net <file> | random <cp> [until] [K] [mode] [T]\n";
            return;
        }
        settings_.engine = opt;
        engine_.set_options(opt);
    }

    std::string sides_text() const {
        if (engineSide_[WHITE] && engineSide_[BLACK]) return "양쪽";
        if (engineSide_[WHITE]) return "백";
        if (engineSide_[BLACK]) return "흑";
        return "없음";
    }

    void print_help() const {
        std::cout <<
            "대국/분석 명령\n"
            "  e2e4, e7e8q, Nf3, O-O       수 입력 (UCI 좌표 또는 SAN)\n"
            "  new [w|b|both|none] [fen <FEN> | random]  새 대국 (엔진 담당 색; random = 학습 분포 시작 포지션)\n"
            "  go                          엔진이 대신 두기 (현재 차례)\n"
            "  hint                        최선수 제안 (두지 않음)\n"
            "  swap                        엔진과 사람의 색 교체\n"
            "  undo [n] / redo [n]         수 무르기 / 다시 두기\n"
            "  flip                        보드 돌리기\n"
            "  resign                      기권\n"
            "  analysis on|off             분석만 모드 (엔진은 두지 않고 매 수 평가)\n"
            "  analyze [time|depth|nodes <값>]  분석 (값 없으면 stop 까지 무한)\n"
            "  limit time <ms>|nodes <n>|depth <d>|clock <분> <초>|off|show  엔진 제한\n"
            "  threads <n>, hash <MB>, evalmode nnue|hce|hybrid [w], net <file>,\n"
            "  random <cp> [until_ply] [K] [uniform|weighted] [온도]  근사 최선수 랜덤 선택 (random 0 = 끔)\n"
            "  stats [live on|off]         마지막 탐색 통계 / 실시간 반복 정보\n"
            "  history                     엔진이 둔 수별 평가치 이력 (점수는 둔 쪽 입장)\n"
            "  eval                        HCE 카테고리 분해 + 현재 모드 평가\n"
            "  board, moves, fen, pgn [file], movelist(수순), clearhash, save(설정 저장), quit\n";
    }

    search::Engine& engine_;
    Settings& settings_;
    game::Game game_;
    bool engineSide_[COLOR_NB] = {false, true};
    bool analysisMode_ = false;
    bool flipped_ = false;
    bool pauseEngineOnce_ = false;
    bool endShown_ = false;  // 이번 종료를 이미 알렸는가 (수순은 처음 한 번만 출력)
    bool clockOn_ = false;
    int64_t clock_[COLOR_NB] = {0, 0};
    util::Stopwatch turnTimer_;
    std::vector<search::GameStatEntry> gstats_;
    search::SearchResult lastResult_;
    bool haveResult_ = false;
};

}  // namespace dolus::cli
