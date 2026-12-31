// ======================================================================
// Dolus 4 (예비) — src/cli/zero_cli.h
// ======================================================================
// 책임: `zero ...` 명령 (학습, 대국, 해석). 설명은 docs/DOLUS4.md §6.
// 구현 규칙: 헤더 구현, namespace dolus::cli, 상대 경로 include.
// ======================================================================
#pragma once

#include <ostream>
#include <string>
#include <vector>

#include "board_view.h"
#include "../util/input.h"
#include "../zero/explain.h"

namespace dolus::cli {

inline int zero_usage(std::ostream& out) {
    out << "Dolus TAE: 증분 평가망 + 인공 탐색망 (docs/DOLUS4.md)\n"
           "  zero new <실행> [키=값 ...]            평가망 학습 생성 (탐색 전용은 eval_source=<망.d4> 지정)\n"
           "  zero train <실행> [sec N] [threads N]  시간 기반 학습 시작/이어하기. 실행 중 stop: 안전하게 저장\n"
           "  zero config <실행> [키=값 ...]         설정 보기 / 바꾸기 (망 구조는 바꿀 수 없음)\n"
           "  zero status <실행>\n"
           "  tae eval <망> [@d12@n512@t100] [FEN]                   모든 수의 WDL·조건부 진척도·선택 점수\n"
           "  zero explain <망> [FEN]                토큰별·칸별로 무엇을 보고 판단했는지\n"
           "  zero stats <망> [포지션 수] [csv 파일] 여러 포지션 평균 중요도\n"
           "  zero tweak <망> <토큰> <배율> <새 망>  토큰의 가중치에 배율을 곱한 망 저장 (0 = 그 정보 제거)\n"
           "  zero tokens                            정보 목록과 키\n"
           "  zero match <A> <B> [games N] [conc N] [seed N] [sprt elo0 elo1]\n"
           "       A, B = random | zero:<망.d4>@n32 | hce@d1 | nnue:<망.nnue>@t1500  (@d 깊이, @t 수당 ms, @n 노드, 조합 가능, @p PUCT, @pv 최선수순)\n"
           "  tae play <망> [white|black] [@d12@n512@t100] [FEN]     대국 (why: 방금 둔 수 설명, undo, quit)\n"
           "  zero bench [piece] [threads N]  속도 측정 (무작위 망)\n"
           "  <망> 은 .d4 파일 또는 실행 이름\n";
    return 1;
}

inline std::shared_ptr<zero::Net> load_zero_net(const std::string& s, std::ostream& out) {
    std::string err;
    const std::string p = util::file_exists(s) && util::file_size(s) > 0 && s.find(".d4") != std::string::npos ? s : "runs/" + s + "/net.d4";
    auto n = zero::Net::load(p, &err);
    if (!n) out << "망 불러오기 실패: " << p << " (" << err << ")\n";
    return n;
}

inline std::string join_from(const std::vector<std::string>& w, size_t i) {
    std::string s;
    for (; i < w.size(); ++i) s += (s.empty() ? "" : " ") + w[i];
    return s;
}

inline bool apply_pairs(const std::vector<std::string>& w, size_t i, zero::ZeroConfig& c, bool existing, std::ostream& out) {
    for (; i < w.size(); ++i) {
        const size_t eq = w[i].find('=');
        const std::string k = w[i].substr(0, eq);
        zero::ZeroConfig proposed = c;
        if (eq == std::string::npos || !proposed.set(k, w[i].substr(eq + 1))) { out << "잘못된 설정: " << w[i] << "\n"; return false; }
        if (existing && zero::ZeroConfig::structural(k)) {
            auto get = [&](zero::ZeroConfig& z) {
                std::ostringstream value;
                z.each([&](const char* key, auto& v) { if (k == key) value << std::setprecision(17) << v; });
                return value.str();
            };
            if (get(c) != get(proposed)) { out << k << " 은 새 실행에서만 정할 수 있습니다\n"; return false; }
        }
        c = proposed;
    }
    std::string why;
    if (!c.valid(&why)) { out << "설정 오류: " << why << "\n"; return false; }
    return true;
}

inline void zero_play(std::shared_ptr<zero::Net> net, Color human, const std::string& fen, std::ostream& out, const zero::SearchConfig& search = {}) {
    zero::Explainer ex(net);
    ex.agent().set_search_config(search);
    game::Game g;
    std::string err;
    if (!fen.empty() && !g.start(fen, &err)) { out << "FEN 오류: " << err << "\n"; return; }
    util::AsyncInput::instance().start();
    std::string line;
    util::Rng rng(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    while (true) {
        if (!g.over() && g.pos().side_to_move() != human) {
            const int i = ex.agent().choose(g.pos(), &rng, search.temperature);
            if (i < 0) { out << "합법수 없음\n"; return; }
            const zero::MoveScore m = ex.agent().scores()[size_t(i)];
            const std::string san = game::to_san(g.pos(), m.move);
            g.play(m.move);
            out << "Dolus 4: " << san << "  (선택 점수 " << std::fixed << std::setprecision(3) << m.score;
            if (m.hasWDL) out << ", W/D/L " << std::setprecision(1) << 100 * m.wdl[0] << "/"
                              << 100 * m.wdl[1] << "/" << 100 * m.wdl[2] << "%"
                              << ", Progress " << std::setprecision(3) << (m.wdl[0]*m.progress[0]+m.wdl[1]*m.progress[1]+m.wdl[2]*m.progress[2]);
            out << ")\n";
        }
        print_board(out, g.pos(), human == BLACK, g.last_move());
        if (g.over()) out << g.result_string() << " (" << game::termination_name(g.termination()) << ")\n";
        out << "수 입력 (e4, Nf3, e2e4 / why, undo, quit): " << std::flush;
        while (true) {
            if (!util::AsyncInput::instance().wait_line(line) || line == "quit") return;
            if (line == "why") {
                const size_t n = g.ply_count();
                if (!n || g.pos().side_to_move() != human) out << "아직 엔진이 둔 수가 없습니다\n";
                else {
                    g.undo(1);
                    zero::explain_position(ex, g.pos(), out);
                    g.redo(1);
                }
            } else if (line == "undo") { g.undo(2); break; }
            else if (g.over()) out << "끝난 대국입니다 (undo, quit)\n";
            else {
                const Move m = game::parse_move(g.pos(), line);
                if (m != MOVE_NONE && g.play(m)) break;
                out << "둘 수 없는 수입니다: " << line << "\n";
            }
            out << "> " << std::flush;
        }
    }
}

inline int run_zero_command(const std::vector<std::string>& w, std::ostream& out = std::cout) {
    using namespace zero;
    if (w.size() < 2) return zero_usage(out);
    const std::string& c = w[1];
    auto opt = [&](const std::string& k, long long def) {
        for (size_t i = 2; i + 1 < w.size(); ++i)
            if (w[i] == k) try { return std::stoll(w[i + 1]); } catch (...) {}
        return def;
    };
    const int threads = int(std::max(1LL, opt("threads", std::max(1u, std::thread::hardware_concurrency()))));
    std::string err;
    if (c == "tokens") {
        for (int t = 0; t < TOKEN_NB; ++t) if (FEATURE_MASK >> t & 1) out << "  " << pad(token_key(t), 14) << token_name(t) << "\n";
        return 0;
    }
    if (c == "bench") {
        NetConfig nc;

        auto net = std::make_shared<Net>(nc);
        net->init(1);
        out << "토큰 " << TOKEN_KIND_KEY[nc.kind] << ", 망 d" << nc.d << "→" << nc.mlp << ", 매개변수 " << net->w.size() << "개, " << util::SIMD_NAME << "\n";
        util::Rng rng(5);
        std::vector<train::PackedSample> s;
        Agent a(net);
        ZeroConfig zc;
        util::Stopwatch sw;
        size_t evals = 0, moves = 0;
        std::deque<StateInfo> st(1);
        Position pos;
        while (sw.elapsed_ms() < 2000) {
            game::generate_random_position(rng, game::RandomPosConfig(), pos, st[0]);
            a.evaluate(pos);
            for (const auto& m : a.scores()) evals += m.visits;
            ++moves;
            s.push_back(train::pack(pos));
        }
        const double ms = double(sw.elapsed_ms());
        out << std::fixed << std::setprecision(3) << "TAE (쓰레드 1): 방문당 " << ms / double(evals) << " ms, 한 수 " << ms / double(moves) << " ms\n";
        util::Stopwatch se;
        Features f;
        for (int i = 0; i < 20000; ++i) extract(board_of(s[size_t(i) % s.size()]), f, nc.kind);
        out << "특징 추출: " << double(se.elapsed_us()) / 20000 << " us\n";
        GradWorker gw;
        std::vector<float> grad;
        std::vector<const train::PackedSample*> b;
        for (int i = 0; i < 256; ++i) b.push_back(&s[size_t(i) % s.size()]);
        util::Stopwatch sg;
        for (int i = 0; i < 5; ++i) gw.run(*net, b, std::vector<uint8_t>(256), threads, grad);
        out << "학습 배치 256 (쓰레드 " << threads << "): " << double(sg.elapsed_ms()) / 5 << " ms\n";
        return 0;
    }
    if (w.size() < 3) return zero_usage(out);
    if (c == "new") {
        ZeroRun r(w[2]);
        ZeroConfig zc;
        if (!apply_pairs(w, 3, zc, false, out)) return 1;
        if (!r.create(zc, &err)) { out << "실패: " << err << "\n"; return 1; }
        r.status(out);
        return 0;
    }
    if (c == "train" || c == "status" || c == "config") {
        ZeroRun r(w[2]);
        if (!r.open(&err)) { out << "실패: " << err << "\n"; return 1; }
        if (c == "config") {
            if (w.size() > 3) {
                if (!apply_pairs(w, 3, r.cfg, true, out) || !r.cfg.save(r.dir() + "/config.cfg")) return 1;
            }
            r.cfg.each([&](const char* k, auto& v) { out << "  " << pad(k, 18) << v << "\n"; });
            return 0;
        }
        r.status(out);
        if (c == "status") return 0;
        std::atomic<bool> stop{false}, end{false};
        util::AsyncInput::instance().start();
        std::thread watch([&]() {
            std::string line;
            while (!end) {
                while (util::AsyncInput::instance().try_pop(line))
                    if (line == "stop") { stop = true; out << "진행 중인 작업을 안전하게 마치고 저장합니다\n" << std::flush; }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        });
        const bool ok = r.train(threads, double(opt("sec", 0)), out, &stop, &err);
        end = true;
        watch.join();
        if (!ok) { out << "학습 중단: " << err << "\n"; return 1; }
        r.status(out);
        return 0;
    }
    if (c == "match") {
        if (w.size() < 4) return zero_usage(out);
        ZeroMatchConfig m;
        if (!parse_player(w[2], m.a, &err) || !parse_player(w[3], m.b, &err)) { out << "실패: " << err << "\n"; return 1; }
        m.games = int(opt("games", 100));
        m.conc = int(opt("conc", 1));
        m.seed = uint64_t(opt("seed", 1));
        for (size_t i = 4; i + 2 < w.size(); ++i)
            if (w[i] == "sprt") {
                try { m.params.elo0 = std::stod(w[i + 1]); m.params.elo1 = std::stod(w[i + 2]); m.sprt = true; } catch (...) { return zero_usage(out); }
            }
        const auto line = [&](const game::SprtState& s) {
            std::ostringstream o;
            o << std::fixed << std::setprecision(1) << "+" << s.w << " =" << s.d << " -" << s.l << "  (" << s.games() << "판)  Elo " << std::showpos
              << s.elo() << std::noshowpos << " ± " << s.elo_error95();
            return o.str();
        };
        const game::SprtState s = run_zero_match(m, [&](const game::SprtState& x) {
            if (x.games() % 20 == 0) out << "  " << line(x) << "\n" << std::flush;
        });
        out << w[2] << " 대 " << w[3] << "\n결과: " << line(s);
        if (m.sprt) out << "  LLR " << s.llr() << (s.decide() > 0 ? " → H1 채택" : s.decide() < 0 ? " → H0 채택" : " → 판정 없음");
        out << "\n";
        return 0;
    }
    if (c != "eval" && c != "explain" && c != "stats" && c != "tweak" && c != "play") return zero_usage(out);
    auto net = load_zero_net(w[2], out);
    if (!net) return 1;
    if (c == "tweak") {
        if (w.size() < 6) return zero_usage(out);
        const int t = token_from_key(w[3]);
        double k = 0;
        if (t < 0 || !(FEATURE_MASK >> t & 1) || !ZeroConfig::parse(w[4], k)) { out << "토큰 키(zero tokens)와 배율을 확인하세요\n"; return 1; }
        for (size_t i = 0; i < size_t(info_rows(net->cfg.kind, t)) * size_t(net->cfg.d); ++i) net->w[net->emb[t] + i] *= float(k);
        if (!net->save(w[5])) { out << "저장 실패: " << w[5] << "\n"; return 1; }
        out << token_name(t) << " 가중치 × " << k << " → " << w[5] << "\n";
        return 0;
    }
    if (c == "stats") {
        long long n = 200;
        if (w.size() > 3) try { n = std::max(1LL, std::stoll(w[3])); } catch (...) { return zero_usage(out); }
        explain_stats(net, int(n), 1, threads, w.size() > 4 && w[4] != "threads" ? w[4] : "", out);
        return 0;
    }
    const std::string search_file = util::file_exists(w[2]) ? w[2] : "runs/" + w[2] + "/net.d4";
    SearchConfig sc=search_for_file(search_file);
    if (c == "play") {
        const bool side = w.size() > 3 && (w[3] == "white" || w[3] == "black");
        size_t first=side?4:3;
        if(w.size()>first&&!w[first].empty()&&w[first][0]=='@'){if(!tae_limits(w[first++],sc,&err)){out<<err<<"\n";return 1;}}
        zero_play(net, side && w[3] == "black" ? BLACK : WHITE, join_from(w, first), out, sc);
        return 0;
    }
    Position pos;
    StateInfo si;
    size_t first=3;
    if(w.size()>first&&!w[first].empty()&&w[first][0]=='@'){if(!tae_limits(w[first++],sc,&err)){out<<err<<"\n";return 1;}}
    const std::string fen = w.size()>first?join_from(w,first):std::string(StartFEN);
    if (!pos.set(fen, si, &err)) { out << "FEN 오류: " << err << "\n"; return 1; }
    Explainer ex(net);
    ex.agent().set_search_config(sc);
    if (c == "explain") explain_position(ex, pos, out);
    else {
        util::Stopwatch sw;
        std::vector<MoveScore> ms = ex.agent().evaluate(pos);
        out<<"TAE 노드 "<<ex.agent().nodes()<<", 깊이 "<<ex.agent().max_depth()<<", 시간 "<<sw.elapsed_ms()<<" ms\n";
        std::stable_sort(ms.begin(), ms.end(), [](const MoveScore& a, const MoveScore& b) { return a.score > b.score; });
        for (const MoveScore& m : ms) {
            out << "  " << pad(game::to_san(pos, m.move), 9) << std::fixed << std::setprecision(3) << m.score;
            if (m.hasWDL) out << "  W/D/L " << std::setprecision(1) << 100 * m.wdl[0] << "/"
                              << 100 * m.wdl[1] << "/" << 100 * m.wdl[2] << "%"
                              << ", Progress " << std::setprecision(3) << (m.wdl[0]*m.progress[0]+m.wdl[1]*m.progress[1]+m.wdl[2]*m.progress[2]);
            out << "  N=" << m.visits << " Q=" << m.q << " R=" << m.r << " P=" << m.prior << "  " << (m.eligible ? "선택 후보" : "제외") << (m.proof == ProofStatus::WIN ? " 승리 확정" : m.proof == ProofStatus::LOSS ? " 패배 확정" : m.proof == ProofStatus::DRAW ? " 무승부 확정" : "") << (m.exact ? " (즉시 종국)" : "") << "\n";
        }
    }
    return 0;
}

}  // namespace dolus::cli
