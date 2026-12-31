// ======================================================================
// Dolus 4 — src/test/zero_mcts_tests.h
// ======================================================================
// 책임: PUCT 결과의 관점과 할인, 증명 전파, 수 선택 분포 및 실제 Position
//       규칙·do/undo 이력 보존 검증.
// ======================================================================
#pragma once

#include <cmath>
#include <string>

#include "../zero/agent.h"
#include "../zero/trainer.h"
#include "../zero/zero_match.h"

namespace dolus::test {
inline bool zero_mcts_tests(std::string& msg) {
    using namespace core;
    using namespace zero;
    using namespace zero::mcts_detail;
    auto check = [&](bool good, const char* why) { if (!good) msg = why; return good; };
    auto close = [](double a, double b) { return std::abs(a - b) < 1e-6; };
    {
        SearchConfig timed;
        std::string err;
        if (!check(tae_limits("@t1000@p",timed,&err) && !timed.learned &&
                   timed.time_ms == 1000 && !timed.nodes && !timed.depth,
                   "PUCT 수당 1초에서 기본 노드 및 깊이 제한 해제")) return false;
        if (!check(!tae_limits("@pv",timed,&err) && !tae_limits("@t1000@pv",timed,&err),
                   "제거된 최선수순 옵션 거부")) return false;
    }
    // 두 번 역전파 후 WDL 은 같은 관점, t 에는 두 반수의 할인이 적용된다.
    zero::mcts_detail::Value v;
    v.p = {.8, .1, .1}; v.pt = {.64, .05, .02};
    const auto parent = v.parent(), grand = parent.parent();
    if (!check(close(parent.q(), -.7) && close(parent.r(), -.613) && close(grand.q(), .7) && close(grand.r(), .606),
               "MCTS 관점/할인")) return false;
    zero::mcts_detail::Value sum = v;
    sum.add(parent);
    if (!check(close(sum.mean(2).q(), 0) && close(sum.mean(2).r(), .0035), "MCTS 결과별 가중합")) return false;

    // A는 협조 응수에 승률 95%, 최선 응수에 5%. B는 어느 쪽도 40% 이상.
    Node tree;
    tree.edges.resize(2);
    for (int i=0; i<2; ++i) {
        Edge& e = tree.edges[i];
        e.visits = 2;
        e.child = std::make_unique<Node>();
        e.child->edges.resize(2);
        for (int j=0; j<2; ++j) {
            auto& reply = e.child->edges[j];
            reply.visits = 1;
            reply.child = std::make_unique<Node>();
            const double win = i ? (j ? .4 : .5) : (j ? .05 : .95);
            reply.child->minimax.p = {win, 1-win, 0};
        }
        e.child->minimax = minimax_value(*e.child,1);
    }
    if (!check(close(line_value(tree.edges[0]).p[0],.05) && close(minimax_value(tree,0).p[0],.4),
               "협조 응수를 배제한 루트 승률 미니맥스")) return false;

    // 자식 결과는 차례를 바꾸어 얻고, 알려진 일부 승패로 전체 포지션을 확정하지 않는다.
    Node n;
    n.edges.resize(3);
    auto mark = [&](size_t i, ProofStatus child, int distance) {
        n.edges[i].child = std::make_unique<Node>();
        n.edges[i].child->proof = child;
        n.edges[i].child->distance = distance;
    };
    mark(0, ProofStatus::WIN, 3); mark(1, ProofStatus::DRAW, 5);
    update_proof(n);
    if (!check(n.proof == ProofStatus::UNKNOWN, "미증명 자식이 있는 노드")) return false;
    mark(2, ProofStatus::WIN, 8); update_proof(n);
    if (!check(n.proof == ProofStatus::DRAW, "모든 자식 증명 후 무승부")) return false;
    mark(1, ProofStatus::WIN, 4); update_proof(n);
    if (!check(n.proof == ProofStatus::LOSS && n.distance == 9, "모든 자식 승리인 경우 패배")) return false;
    mark(2, ProofStatus::LOSS, 4); update_proof(n);
    if (!check(n.proof == ProofStatus::WIN && n.distance == 5, "한 자식 패배인 경우 승리")) return false;

    // 최종 후보 선정: 확정 패배, 미탐색, 점수 차이 필터를 독립 확인한다.
    std::vector<MoveScore> ms(5);
    ms[0].visits = 5; ms[0].score = .30;
    ms[1].visits = 20; ms[1].score = .25;
    ms[2].visits = 8; ms[2].score = .18;
    ms[3].score = 1;
    ms[4].visits = 1; ms[4].score = 1; ms[4].proof = ProofStatus::LOSS;
    std::vector<double> p;
    final_policy(ms, .1, .03, p);
    if (!check(p[0] > p[1] && p[1] > 0 && close(p[0] + p[1], 1) && p[2] == 0 && p[3] == 0 && p[4] == 0,
               "방문/패배/점수 차이/softmax")) return false;
    final_policy(ms, .1, 0, p);
    if (!check(p[0] == 1 && p[1] == 0, "결정적 수 선택")) return false;
    ms[0].proof = ms[1].proof = ProofStatus::WIN;
    final_policy(ms, .1, .03, p);
    if (!check(p[0] == .5 && p[1] == .5 && p[2] == 0 && p[3] == 0 && p[4] == 0, "승리 확정 수 균등")) return false;
    for (MoveScore& m : ms) { m.proof = ProofStatus::LOSS; m.visits = 1; m.score = -.8f; }
    final_policy(ms, .1, .03, p);
    if (!check(close(p[0], .2) && close(p[4], .2), "모든 수 패배인 경우 합법수 유지")) return false;
    ms[3].proof = ProofStatus::UNKNOWN; ms[3].visits = 0;
    final_policy(ms, .1, .03, p);
    if (!check(p[3] == 1 && p[4] == 0, "미패배 방문 수가 없는 경우 예외")) return false;

    NetConfig nc;
    nc.d=16;nc.mlp=16;
    auto net = std::make_shared<Net>(nc); net->init(19);
    SearchConfig sc; sc.nodes=9;
    Agent a(net, sc);
    Position pos; StateInfo si;
    if (!check(pos.set(StartFEN, si), "시작 FEN")) return false;
    const std::string fen = pos.fen(); const auto key = pos.key();
    const int chosen = a.choose(pos, nullptr, 0);
    if (!check(chosen >= 0 && pos.fen() == fen && pos.key() == key && pos.state() == &si && pos.pos_is_ok(), "탐색 do/undo")) return false;
    // 깊이 1은 모든 수를 직접 평가한다. 확장망의 출력으로 최종 선택을 뒤집지 않는다.
    {
        SearchConfig cfg;
        cfg.nodes = 0; cfg.depth = 1;
        auto model = std::make_shared<Net>(*net);
        Agent student(model,cfg);
        cfg.learned = false;
        Agent replies(model,cfg);
        student.evaluate(pos);
        const auto moves = student.scores();
        std::vector<double> exact(moves.size());
        int cost = 0;
        for (size_t i = 0; i < moves.size(); ++i)
            if (!audit_move(pos,moves[i],replies,{},exact[i],cost)) return check(false,"전수 채점");
        const int worst = int(std::min_element(exact.begin(),exact.end()) - exact.begin());
        const double best = *std::max_element(exact.begin(),exact.end());
        DeepTeacher teacher;
        if (!check(teacher.find(pos,*model,moves,worst,-1,{},16384,{},2,-1,0) &&
                   teacher.best != worst && close(teacher.value,best) && close(exact[teacher.best],best),
                   "PVS 전수 검사 일치")) return false;
        if (!check(!teacher.find(pos,*model,moves,worst,-1,{},16384,[]{return true;}) &&
                   pos.key() == key && pos.state() == &si, "PVS 중단 시 복원")) return false;
        const int before = student.pick();
        std::fill(model->search.w.begin(),model->search.w.end(),1.f);
        if (!check(student.choose(pos)==before && student.nodes()==21, "깊이 1 확장망 독립성")) return false;

        // 시작 위치는 첫 수마다 응수가 20개다. 완성되지 않은 응수 집합은 반영하지 않는다.
        cfg.learned = true; cfg.depth = 2;
        {
            cfg.nodes = 40;
            Agent partial(model,cfg);
            if (!check(partial.choose(pos)==before && partial.nodes()==21, "부분 확장 금지")) return false;
            cfg.nodes = 41;
            Agent one(model,cfg);
            one.evaluate(pos);
            int expanded = 0;
            for (size_t i=0;i<moves.size();++i) {
                const auto& m = one.scores()[i];
                if (m.visits==1) continue;
                ++expanded;
                StateInfo child;
                pos.do_move(m.move,child);
                const int reply = student.choose(pos);
                pos.undo_move(m.move);
                if (!check(reply>=0 && close(m.wdl[0],student.scores()[reply].wdl[2]),
                           "모든 응수 중 상대 최고 승률을 역전파")) return false;
            }
            if (!check(expanded==1 && one.nodes()==41 && pos.state()==&si && pos.key()==key,
                       "한 번의 완전 확장 및 복원")) return false;
        }
    }
    {
        Position board;
        StateInfo initial;
        if (!board.set("7k/8/8/8/8/8/P7/K7 w - - 0 1",initial)) return false;
        const auto start = board.key();
        SearchConfig cfg;
        cfg.depth = 1; cfg.nodes = 0;
        Agent root(net,cfg);
        const auto moves = root.evaluate(board);
        DeepTeacher deep;
        if (!check(!deep.find(board,*net,moves,0,1,{},2,{}) && deep.exhausted &&
                   deep.nodes == 2 && board.key() == start && board.state() == &initial,
                   "깊이 4 예산 소진과 이력 복원")) return false;
        Pass pass;
        Features features;
        std::function<float(int)> full = [&](int d) -> float {
            float t;
            if (terminal_after(board,t)) return (d%2 && t == 1) ? 1.f : 0.f;
            if (!d) {
                extract(board_of(board),features,net->cfg.kind,net->cfg.tokens);
                const Features* f = &features;
                pass.forward(*net,&f,1);
                return pass.wdl_prob(0)[0];
            }
            float v = d%2 ? 1.f : 0.f;
            for (auto m : MoveList<LEGAL>(board)) {
                StateInfo st;
                board.do_move(m.move,st);
                const float x = full(d-1);
                board.undo_move(m.move);
                v = d%2 ? std::min(v,x) : std::max(v,x);
            }
            return v;
        };
        if (!check(deep.find(board,*net,moves,0,1,{},16384,{},4,-1,0) && close(deep.value,full(4)) &&
                   deep.hits > 0 && board.key() == start, "깊이 4 PVS와 전수 미니맥스 일치")) return false;
        StateInfo child;
        board.do_move(moves[deep.best].move,child);
        const float selected = full(3);
        board.undo_move(moves[deep.best].move);
        if (!check(close(selected,deep.value),"깊이 4 최선수 일치")) return false;
    }
    {
        Agent survey(net,SearchConfig{});
        SearchChoice defense;
        const auto& root = survey.evaluate(pos,nullptr,{},nullptr,nullptr,&defense);
        if (!check(!defense.moves.empty() && survey.nodes() <= 128, "첫 수 조사와 반박 표본")) return false;
        const int leader = int(defense.chosen);
        for (const auto& m : root)
            if (!check(m.visits && m.initialWin <= root[leader].initialWin, "깊이 1 최고 승률")) return false;
        Features features;
        extract(board_of(pos),features,net->cfg.kind,net->cfg.tokens);
        const Features* f = &features;
        Pass pass;
        pass.forward(*net,&f,1);
        if (!check(std::equal(pass.hidden(0).begin(),pass.hidden(0).end(),defense.input[0].begin()+37),
                   "평가망 출력 직전 특징 전달")) return false;
        DeepTeacher teacher;
        if (!check(teacher.find(pos,*net,root,survey.pick(),leader,{},100000,{},2,leader) &&
                   teacher.leaderWin >= 0 && teacher.value >= teacher.leaderWin &&
                   teacher.value >= teacher.baseWin, "선두 반박과 개선 수 동시 채점")) return false;
        std::vector<float> grad(SearchNet::COUNT);
        if (!check(teach_expansion(net->search,defense,root[leader].move,1,grad) &&
                   std::any_of(grad.begin(),grad.end(),[](float g){ return g != 0; }),
                   "반박을 위한 선두 확장 기울기")) return false;
        Position tactic;
        StateInfo state;
        if (!tactic.set("7k/6p1/5KQ1/8/8/8/8/8 w - - 0 1",state)) return false;
        const auto key0 = tactic.key();
        if (!check(teacher.search(tactic,*net,0,-1,2,100000,{}) == 1 &&
                   tactic.key() == key0 && tactic.state() == &state, "정적 탐색 체크 회피와 잡는 메이트")) return false;
    }
    int visits = 0;
    for (const auto& m : a.scores()) {
        visits += m.visits;
        if (!check(close(m.prior, 1.0 / a.scores().size()), "균등 사전확률")) return false;
        if (!check(pos.is_pseudo_legal(m.move) && pos.is_legal(m.move), "탐색 합법수")) return false;
        if (m.hasWDL && !check(close(m.wdl[0] + m.wdl[1] + m.wdl[2], 1), "탐색 WDL 합")) return false;
    }
    if (!check(visits == sc.nodes-1 && a.nodes()==sc.nodes, "PUCT 방문")) return false;
    util::Rng rng(7);
    if (!check(a.pick(&rng, .03) >= 0, "표본 수 선택")) return false;

    // 실제 같은 탐색 경로·수 선택 분포에서 캐시 사용 여부를 비교한다.
    SearchConfig changed = sc;
    changed.cpuct = 999; changed.kappa = 100; changed.lambda = 1;
    Agent independent(net,changed);
    independent.evaluate(pos);
    for (size_t i=0; i<a.scores().size(); ++i)
        if (!check(independent.scores()[i].visits == a.scores()[i].visits &&
                   independent.scores()[i].score == a.scores()[i].score, "PUCT 계수 독립성")) return false;
    SearchConfig noCache = sc; noCache.use_cache = false;
    Agent uncached(net, noCache);
    util::Rng crng(21), nrng(21);
    const int cidx = a.choose(pos, &crng, .03), nidx = uncached.choose(pos, &nrng, .03);
    if (!check(cidx == nidx && a.scores().size() == uncached.scores().size(), "캐시 적용 수 선택")) return false;
    for (size_t i = 0; i < a.scores().size(); ++i) {
        const MoveScore& x = a.scores()[i]; const MoveScore& y = uncached.scores()[i];
        if (!check(x.move == y.move && x.visits == y.visits && x.proof == y.proof && close(x.q, y.q)
                   && close(x.r, y.r) && close(x.score, y.score), "캐시 적용 탐색 통계")) return false;
    }

    sc.nodes=128;a.set_search_config(sc);
    if (!check(pos.set("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 99 1", si), "메이트 FEN")) return false;
    const int mate = a.choose(pos, &rng, .03);
    if (!check(mate >= 0 && a.scores()[size_t(mate)].proof == ProofStatus::WIN && a.scores()[size_t(mate)].exact,
               "직접 메이트 사전 확정")) return false;
    const Move m = a.scores()[size_t(mate)].move;
    std::vector<SearchChoice> trace;
    a.evaluate(pos, nullptr, {}, &rng, &trace);
    if (!check(a.proof() == ProofStatus::WIN && a.backed().p[0] == 1 && trace.size() == 1
               && trace.front().supervised && trace.front().moves.size() == a.scores().size(),
               "즉시 메이트 학습 신호 및 루트 증명 우선")) return false;
    if (!check(trace[0].input.size() > 1 && trace[0].input[0] != trace[0].input[1],
               "균등 prior에서도 미방문 수 구분")) return false;
    if (!check(a.cache_stats().qkv_hits > 0 && a.cache_stats().feature_hits > 0
               && uncached.cache_stats().qkv_hits == 0, "캐시 재사용")) return false;
    StateInfo after;
    pos.do_move(m, after);
    float score = 0;
    if (!check(terminal_after(pos, score) && score == 1 && a.evaluate(pos).empty(), "실제 체크메이트")) return false;
    pos.undo_move(m);

    if (!check(pos.set("4k3/8/8/8/8/8/3R4/4K3 w - - 99 1", si), "50수 FEN")) return false;
    const int draw = a.choose(pos, &rng, .03);
    if (!check(draw >= 0 && a.scores()[size_t(draw)].proof == ProofStatus::DRAW && a.scores()[size_t(draw)].exact,
               "50수 무승부 사전 확정")) return false;
    // 같은 판이어도 이력의 반복 횟수에 따라 종국 규칙이 다르다.
    if (!check(pos.set(StartFEN, si), "동형 시작 FEN")) return false;
    const Move repeat[4] = {make_move(SQ_G1, SQ_F3, FLAG_QUIET), make_move(SQ_G8, SQ_F6, FLAG_QUIET),
                            make_move(SQ_F3, SQ_G1, FLAG_QUIET), make_move(SQ_F6, SQ_G8, FLAG_QUIET)};
    StateInfo history[8];
    for (int i = 0; i < 8; ++i) pos.do_move(repeat[i % 4], history[i]);
    if (!check(pos.is_threefold() && a.evaluate(pos).empty() && pos.state() == &history[7], "실제 3회 동형 종국")) return false;
    if (!check(pos.set(StartFEN, si), "중단 FEN")) return false;
    const int stopped = a.choose(pos, nullptr, 0, nullptr, [] { return true; });
    if (!check(stopped >= 0 && a.scores()[size_t(stopped)].visits == 0 && pos.state() == &si, "중단 및 미방문 fallback")) return false;
    sc.nodes=200;sc.depth=1;sc.time_ms=0;a.set_search_config(sc);
    if(!check(a.choose(pos)>=0&&a.max_depth()==1&&a.nodes()<=21,"깊이 한도"))return false;
    sc.nodes=1;sc.depth=10;a.set_search_config(sc);
    if(!check(a.choose(pos)>=0&&a.nodes()==1,"노드 한도"))return false;
    sc.nodes=100000;sc.time_ms=1;a.set_search_config(sc);
    if(!check(a.choose(pos)>=0&&a.nodes()<sc.nodes,"시간 한도"))return false;
    return true;
}
}  // namespace dolus::test
