// ======================================================================
// Dolus 3 — src/cli/uci.h
// ======================================================================
// 책임: UCI 프로토콜 루프 (DESIGN §7.3).
//
// 포함할 내용:
//   - int uci_loop(Settings&, Engine&) : 'uci' 를 받은 뒤 호출. quit 이나 입력 끝에서 반환
//   - 옵션: Hash, Threads, EvalFile, EvalMode, HceWeight, RandomMargin, RandomPlies, KeepTT, ClearHash, Move Overhead, UCI_Chess960
//   - 탐색은 별도 쓰레드: 탐색 중에도 stop / isready / quit 에 응답
//   - info 점수는 차례 기준 (cp / mate), 경계면 lowerbound / upperbound
//   - nnue 모드인데 망이 없으면 info string 경고 후 HCE 로 탐색 (UCI 에서만, v1.1 확정)
//   - setoption 은 이번 세션에만 적용 (dolus.cfg 에 저장하지 않음)
//   - bool uci_self_test(out) : test all 에서 호출 (명령 시나리오 → 기대 출력)
//
// 사용처: cli/cli.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::cli, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "settings.h"
#include "../util/version.h"
#include "../search/engine.h"
#include "../game/notation.h"
#include "../util/input.h"

namespace dolus::cli {

// 점수 → UCI "score cp x" / "score mate n" (차례 기준)
inline std::string uci_score(Value v) {
    if (std::abs(v) >= MATE_IN_MAX_PLY) {
        const int plies = VALUE_MATE - std::abs(v);
        const int moves = (plies + 1) / 2;
        return "mate " + std::to_string(v > 0 ? moves : -moves);
    }
    return "cp " + std::to_string(v);
}

class UciSession {
public:
    UciSession(const Settings& s, search::Engine& e) : engine_(e) { opt_ = s.engine; }

    int run() {
        send_id();
        auto& in = util::AsyncInput::instance();
        std::string line;
        while (in.wait_line(line)) {
            if (!handle(line)) break;
        }
        finish_search(true);
        return 0;
    }

    // 한 줄 처리 (테스트에서도 쓴다). 반환 false = quit
    bool handle(const std::string& line) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd.empty()) return true;
        if (cmd == "quit") {
            finish_search(true);
            return false;
        }
        if (cmd == "uci") send_id();
        else if (cmd == "isready") send("readyok");
        else if (cmd == "stop") request_stop();
        else if (cmd == "ponderhit") {}  // 폰더 미지원 (옵션을 알리지 않음)
        else if (cmd == "ucinewgame") {
            finish_search(true);
            apply_options();
            engine_.new_game();
        } else if (cmd == "setoption") {
            finish_search(true);
            set_option(line);
        } else if (cmd == "position") {
            finish_search(true);
            set_position(ss);
        } else if (cmd == "go") {
            finish_search(true);
            start_search(ss);
        } else if (cmd == "d") {  // 디버그: 현재 포지션 FEN
            send("info string fen " + current_fen());
        } else send("info string 알 수 없는 명령: " + cmd);
        return true;
    }

    // 진행 중인 탐색을 끝까지 기다린다 (stopNow 면 먼저 중단 요청)
    void finish_search(bool stopNow) {
        if (stopNow) request_stop();
        if (thread_.joinable()) thread_.join();
    }

    void set_output(std::ostream* o) { out_ = o; }

private:
    // ------------------------------------------------------------ 출력
    void send(const std::string& s) {
        std::lock_guard<std::mutex> lk(outMtx_);
        *out_ << s << "\n" << std::flush;
    }

    void send_id() {
        std::ostringstream o;
        o << "id name " << util::ENGINE_NAME << "\n"
          << "id author Dolus team\n"
          << "option name Hash type spin default " << opt_.hash_mb << " min 1 max 4096\n"
          << "option name Threads type spin default " << opt_.threads << " min 1 max 256\n"
          << "option name EvalFile type string default " << (opt_.net_path.empty() ? "<empty>" : opt_.net_path) << "\n"
          << "option name EvalMode type combo default " << eval::eval_mode_name(opt_.eval_mode)
          << " var nnue var hce var hybrid\n"
          << "option name HceWeight type spin default " << int(opt_.hce_weight * 100 + 0.5) << " min 0 max 100\n"
          << "option name RandomMargin type spin default " << opt_.selection.random_margin_cp << " min 0 max 500\n"
          << "option name RandomPlies type spin default " << opt_.selection.random_until_ply << " min 0 max 1000\n"
          << "option name KeepTT type check default " << (opt_.keep_tt ? "true" : "false") << "\n"
          << "option name ClearHash type button\n"
          << "option name Move Overhead type spin default " << overheadMs_ << " min 0 max 5000\n"
          << "option name UCI_Chess960 type check default false\n"
          << "uciok";
        send(o.str());
    }

    // ------------------------------------------------------------ 옵션
    void set_option(const std::string& line) {
        // setoption name <이름(공백 가능)> [value <값(공백 가능)>]
        const size_t n = line.find(" name ");
        if (n == std::string::npos) return;
        const size_t v = line.find(" value ", n + 6);
        std::string name = trim(line.substr(n + 6, v == std::string::npos ? std::string::npos : v - (n + 6)));
        const std::string value = v == std::string::npos ? "" : trim(line.substr(v + 7));
        std::string lname = name;
        for (char& c : lname) c = char(std::tolower(static_cast<unsigned char>(c)));
        auto num = [&](long long lo, long long hi, long long& outv) {
            try {
                outv = std::max(lo, std::min(hi, std::stoll(value)));
                return true;
            } catch (...) {
                send("info string 잘못된 값: " + name + " = " + value);
                return false;
            }
        };
        auto truthy = [&]() { return value == "true" || value == "1" || value == "on"; };
        long long x = 0;
        if (lname == "hash") {
            if (num(1, 4096, x)) opt_.hash_mb = size_t(x);
        } else if (lname == "threads") {
            if (num(1, 256, x)) opt_.threads = int(x);
        } else if (lname == "evalfile") {
            opt_.net_path = value == "<empty>" ? "" : value;
            if (!opt_.net_path.empty()) {
                std::ostringstream sink;
                if (load_net_file(opt_.net_path, sink)) send("info string " + trim(sink.str()));
                else send("info string " + trim(sink.str()));
            }
        } else if (lname == "evalmode") {
            eval::EvalMode m;
            if (eval::parse_eval_mode(value, m)) opt_.eval_mode = m;
            else send("info string EvalMode 는 nnue, hce, hybrid 중 하나");
        } else if (lname == "hceweight") {
            if (num(0, 100, x)) opt_.hce_weight = double(x) / 100.0;
        } else if (lname == "randommargin") {
            if (num(0, 500, x)) opt_.selection.random_margin_cp = int(x);
        } else if (lname == "randomplies") {
            if (num(0, 1000, x)) opt_.selection.random_until_ply = int(x);
        } else if (lname == "keeptt") {
            opt_.keep_tt = truthy();
        } else if (lname == "clearhash") {
            engine_.clear_hash();
            return;
        } else if (lname == "move overhead") {
            if (num(0, 5000, x)) overheadMs_ = x;
            return;
        } else if (lname == "uci_chess960") {
            chess960_ = truthy();
            return;
        } else {
            send("info string 알 수 없는 옵션: " + name);
            return;
        }
        apply_options();
    }

    // 망이 없는 nnue/hybrid 는 HCE 로 대체 (UCI 에서만)
    void apply_options() {
        search::EngineOptions o = opt_;
        fallback_ = false;
        if (o.eval_mode != eval::EvalMode::HCE) {
            engine_.set_options(o);
            std::string why;
            if (!engine_.ready(&why)) {
                o.eval_mode = eval::EvalMode::HCE;
                fallback_ = true;
                fallbackWhy_ = why;
            }
        }
        engine_.set_options(o);
    }

    // ------------------------------------------------------------ 포지션
    void set_position(std::istringstream& ss) {
        std::string tok, fen;
        ss >> tok;
        if (tok == "startpos") {
            fen = StartFEN;
            ss >> tok;  // "moves" 또는 끝
        } else if (tok == "fen") {
            while (ss >> tok && tok != "moves") fen += (fen.empty() ? "" : " ") + tok;
        } else {
            send("info string position startpos|fen ... [moves ...]");
            return;
        }
        Position pos;
        std::deque<StateInfo> st(1);
        std::string err;
        if (!pos.set(fen, st.back(), &err)) {
            send("info string FEN 오류: " + err);
            return;
        }
        std::vector<Move> moves;
        if (tok == "moves") {
            while (ss >> tok) {
                const Move m = game::from_uci(pos, tok);
                if (m == MOVE_NONE) {
                    send("info string 잘못된 수 무시: " + tok + " (이후 수도 무시)");
                    break;
                }
                st.emplace_back();
                pos.do_move(m, st.back());
                moves.push_back(m);
            }
        }
        startFen_ = fen;
        moves_ = std::move(moves);
    }

    std::string current_fen() const {
        Position pos;
        std::deque<StateInfo> st(1);
        pos.set(startFen_, st.back());
        for (Move m : moves_) {
            st.emplace_back();
            pos.do_move(m, st.back());
        }
        return pos.fen();
    }

    // UCI 수 표기: UCI_Chess960 이면 캐슬은 "킹 → 자기 룩 칸"
    std::string move_str(const Position& pos, Move m) const {
        if (chess960_ && is_castle(m)) {
            const int cr = Position::castling_right(pos.side_to_move(), move_flags(m) == FLAG_KING_CASTLE);
            return game::square_name(from_sq(m)) + game::square_name(pos.castling_rook_square(cr));
        }
        return game::to_uci(m);
    }

    std::string pv_str(const std::vector<Move>& pv) const {
        Position pos;
        std::deque<StateInfo> st(1);
        pos.set(startFen_, st.back());
        for (Move m : moves_) {
            st.emplace_back();
            pos.do_move(m, st.back());
        }
        std::string s;
        for (Move m : pv) {
            if (!pos.is_pseudo_legal(m) || !pos.is_legal(m)) break;
            s += (s.empty() ? "" : " ") + move_str(pos, m);
            st.emplace_back();
            pos.do_move(m, st.back());
        }
        return s;
    }

    // ------------------------------------------------------------ 탐색
    void request_stop() {
        {
            std::lock_guard<std::mutex> lk(stopMtx_);
            stopReq_ = true;
        }
        stopCv_.notify_all();
        engine_.stop();
    }

    void start_search(std::istringstream& ss) {
        search::SearchLimits lim;
        lim.overhead_ms = overheadMs_;
        std::string tok;
        bool any = false;
        auto rd = [&](auto& v) {
            ss >> v;
            any = true;
        };
        while (ss >> tok) {
            if (tok == "wtime") rd(lim.wtime);
            else if (tok == "btime") rd(lim.btime);
            else if (tok == "winc") rd(lim.winc);
            else if (tok == "binc") rd(lim.binc);
            else if (tok == "movestogo") rd(lim.movestogo);
            else if (tok == "depth") rd(lim.depth);
            else if (tok == "nodes") rd(lim.nodes);
            else if (tok == "movetime") rd(lim.time_ms);
            else if (tok == "infinite") lim.infinite = true;
            else if (tok == "ponder") {}  // 미지원: 일반 탐색으로
            else if (tok == "searchmoves") {
                std::string skip;
                while (ss >> skip) {}  // 미지원 (무시)
            }
        }
        if (!any) lim.infinite = true;  // 제한 없는 go = 무한
        if (lim.infinite) lim.stop_on_mate = false;
        // wtime/btime 이 0 으로 오는 경우(GUI 첫 수 등)를 시계 없음으로 오해하지 않도록 최소 1ms
        if ((lim.wtime > 0) != (lim.btime > 0)) {
            if (lim.wtime <= 0) lim.wtime = 1;
            if (lim.btime <= 0) lim.btime = 1;
        }
        {
            std::lock_guard<std::mutex> lk(stopMtx_);
            stopReq_ = false;
        }
        if (fallback_) send("info string NNUE 망 없음 (EvalFile: " + (opt_.net_path.empty() ? std::string("<empty>") : opt_.net_path)
                            + ") → HCE 로 탐색합니다. EvalFile 옵션으로 망 파일을 지정하세요");
        const std::string fen = startFen_;
        const std::vector<Move> moves = moves_;
        thread_ = std::thread([this, lim, fen, moves]() {
            auto onIter = [this](const search::IterationInfo& it) {
                std::ostringstream o;
                o << "info depth " << it.depth << " seldepth " << it.seldepth << " score " << uci_score(it.score_stm);
                if (it.bound == BOUND_LOWER) o << " lowerbound";
                else if (it.bound == BOUND_UPPER) o << " upperbound";
                o << " nodes " << it.nodes << " nps " << it.nps << " hashfull " << it.hashfull << " time " << it.time_ms;
                const std::string pv = pv_str(it.pv);
                if (!pv.empty()) o << " pv " << pv;
                send(o.str());
            };
            auto poll = [this]() {
                std::lock_guard<std::mutex> lk(stopMtx_);
                return stopReq_;
            };
            const search::SearchResult r = engine_.go(fen, moves, lim, onIter, poll);
            if (lim.infinite) {  // 규약: infinite 는 stop 을 받을 때까지 bestmove 를 보내지 않는다
                std::unique_lock<std::mutex> lk(stopMtx_);
                stopCv_.wait(lk, [this] { return stopReq_; });
            }
            if (!r.ok) send("info string " + r.error);
            Position pos;
            std::deque<StateInfo> st(1);
            pos.set(fen, st.back());
            for (Move m : moves) {
                st.emplace_back();
                pos.do_move(m, st.back());
            }
            std::string best = r.ok && r.best != MOVE_NONE ? move_str(pos, r.best) : "0000";
            std::string ponder;
            if (r.ok && r.best != MOVE_NONE && r.ponder != MOVE_NONE) {
                st.emplace_back();
                pos.do_move(r.best, st.back());
                if (pos.is_pseudo_legal(r.ponder) && pos.is_legal(r.ponder)) ponder = move_str(pos, r.ponder);
            }
            send("bestmove " + best + (ponder.empty() ? "" : " ponder " + ponder));
        });
    }

    static std::string trim(const std::string& s) {
        const size_t b = s.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) return "";
        const size_t e = s.find_last_not_of(" \t\r\n");
        return s.substr(b, e - b + 1);
    }

    search::Engine& engine_;
    search::EngineOptions opt_;
    std::ostream* out_ = &std::cout;
    std::mutex outMtx_;
    std::mutex stopMtx_;
    std::condition_variable stopCv_;
    bool stopReq_ = false;
    std::thread thread_;
    std::string startFen_ = StartFEN;
    std::vector<Move> moves_;
    bool chess960_ = false;
    bool fallback_ = false;
    std::string fallbackWhy_;
    int64_t overheadMs_ = 20;
};

// UCI 자기 시험 (test all 에서 cli 계층이 호출). 반환 true = 통과
inline bool uci_self_test(std::ostream& report) {
    struct Case {
        std::vector<std::string> cmds;
        std::string expect;  // 출력에 있어야 하는 문자열
    };
    const std::vector<Case> cases = {
        {{"uci"}, "uciok"},
        {{"isready"}, "readyok"},
        {{"setoption name EvalMode value hce", "position startpos moves e2e4 e7e5", "go depth 4"}, "bestmove "},
        {{"setoption name EvalMode value hce", "position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "go depth 3"}, "score mate 1"},
        {{"setoption name EvalMode value hce", "position fen 4rkr1/4p1p1/8/8/8/8/8/6KR w H - 0 1", "go depth 3"}, "bestmove g1g1"},
        {{"setoption name EvalMode value hce", "setoption name UCI_Chess960 value true",
          "position fen 4rkr1/4p1p1/8/8/8/8/8/6KR w H - 0 1", "go depth 3"}, "bestmove g1h1"},
        {{"setoption name UCI_Chess960 value true", "position fen 4rkr1/4p1p1/8/8/8/8/8/6KR w H - 0 1 moves g1h1", "d"},
         "fen 4rkr1/4p1p1/8/8/8/8/8/5RK1 b - - 1 1"},
        {{"setoption name EvalMode value hce", "position startpos", "go wtime 1000 btime 1000"}, "bestmove "},
        {{"setoption name EvalMode value hce", "position fen 7k/8/8/8/8/8/8/K7 w - - 0 1", "go nodes 2000"}, "bestmove a1"},
        {{"setoption name EvalMode value nnue", "setoption name EvalFile value <empty>", "position startpos", "go depth 2"}, "HCE 로 탐색"},
    };
    bool ok = true;
    for (const Case& c : cases) {
        Settings s;
        s.engine.threads = 1;
        s.engine.hash_mb = 4;
        s.engine.net_path = "";
        search::Engine e;
        std::ostringstream out;
        UciSession u(s, e);
        u.set_output(&out);
        u.handle("ucinewgame");
        for (const std::string& cmd : c.cmds) u.handle(cmd);
        u.finish_search(false);
        if (out.str().find(c.expect) == std::string::npos) {
            ok = false;
            report << "UCI 시험 실패: " << c.cmds.back() << " → '" << c.expect << "' 없음\n" << out.str();
        }
    }
    // go infinite: stop 전에는 bestmove 가 나오지 않는다
    {
        Settings s;
        s.engine.threads = 1;
        s.engine.hash_mb = 4;
        search::Engine e;
        std::ostringstream out;
        UciSession u(s, e);
        u.set_output(&out);
        u.handle("setoption name EvalMode value hce");
        u.handle("position fen 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");  // 메이트를 찾아도 멈추지 않아야 함
        u.handle("go infinite");
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        u.handle("isready");
        const bool early = out.str().find("bestmove") != std::string::npos;
        u.handle("stop");
        u.finish_search(false);
        if (early || out.str().find("readyok") == std::string::npos || out.str().find("bestmove a1a8") == std::string::npos) {
            ok = false;
            report << "UCI 시험 실패: go infinite / stop\n" << out.str();
        }
    }
    report << "UCI 자기 시험: " << (ok ? "통과" : "실패") << " (" << cases.size() + 1 << "개)\n";
    return ok;
}

// 'uci' 를 받은 직후 호출
inline int uci_loop(Settings& s, search::Engine& e) {
    UciSession session(s, e);
    session.handle("ucinewgame");
    return session.run();
}

}  // namespace dolus::cli
