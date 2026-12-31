// ======================================================================
// Dolus TAE — src/zero/deep_teacher.h
// 책임: 학습 전용 2·4반수 PVS와 제한 정적 탐색, 루트 승률 관점의 창 탐색과 잎 전이표.
// 반복 이력이 다른 내부 노드의 경계를 공유하지 않고 종국 확인 후 평가값만 재사용한다.
// ======================================================================
#pragma once
#include "agent.h"

namespace dolus::zero {
struct DeepTeacher {
    struct Entry {
        uint64_t key;
        int rule;
        bool repeated;
        float win;
    };
    std::vector<Entry> table;
    FeatureCache cache;
    FirstLayerCache first;
    Pass pass;
    Features features;
    int nodes = 0, hits = 0, evaluations = 0, best = -1;
    float value = -1;
    bool exhausted = false;
    std::vector<Move> replies;
    int qlimit = 2, qnodes = 0;
    float leaderWin = -1, baseWin = -1;

    float leaf(Position& pos, const Net& net, bool maximize) {
        const auto key = pos.key();
        auto& e = table[key % table.size()];
        const bool rep = pos.state()->repetition != 0;
        if (e.key == key && e.rule == pos.rule50_count()+1 && e.repeated == rep) {
            ++hits;
            return e.win;
        }
        ++evaluations;
        extract(board_of(pos),features,net.cfg.kind,net.cfg.tokens,false,&cache);
        const Features* f = &features;
        pass.forward(net,&f,1,nullptr,nullptr,nullptr,nullptr,nullptr,&first);
        e = {key,pos.rule50_count()+1,rep,pass.wdl_prob(0)[maximize ? WDL_WIN : WDL_LOSS]};
        return e.win;
    }

    float search(Position& pos, const Net& net, int depth, float alpha, float beta,
                 int budget, const std::function<bool()>& stop, Move hint = MOVE_NONE, Move* reply = nullptr) {
        if (nodes >= budget || (stop && stop())) {
            exhausted = true;
            return 0;
        }
        ++nodes;
        const bool maximize = depth % 2 == 0;
        float result;
        if (terminal_after(pos,result)) return !maximize && result == 1 ? 1.f : 0.f;
        float v = maximize ? -1.f : 2.f;
        if (depth <= 0) {
            ++qnodes;
            // 체크 중에는 현 상태에 머물 수 없다. 절대 한도에서는 정적 WDL로 마친다.
            if (!pos.checkers() || depth <= -qlimit) {
                v = leaf(pos,net,maximize);
                if (depth <= -qlimit) return v;
                if (maximize) alpha = std::max(alpha,v);
                else beta = std::min(beta,v);
                if (alpha >= beta) return v;
            }
        }
        Move moves[MAX_MOVES];
        int n = 0;
        for (auto e : MoveList<LEGAL>(pos))
            if (depth > 0 || pos.checkers() || is_capture(e.move) || is_promotion(e.move))
                moves[n++] = e.move;
        auto priority = [&](Move m) { return m == hint ? 2 : int(is_capture(m)); };
        std::stable_sort(moves,moves+n,[&](Move a, Move b) { return priority(a) > priority(b); });
        for (int i = 0; i < n; ++i) {
            StateInfo state;
            pos.do_move(moves[i],state);
            // 부동소수 승률에서 바로 이웃한 두 값으로 영창을 만든다.
            const bool probe = i && depth > 1;
            float x = search(pos,net,depth-1,
                probe && !maximize ? std::nextafter(beta,-2.f) : alpha,
                probe && maximize ? std::nextafter(alpha,2.f) : beta,budget,stop);
            if (!exhausted && probe && alpha < x && x < beta)
                x = search(pos,net,depth-1,alpha,beta,budget,stop);
            pos.undo_move(moves[i]);
            if (exhausted) return 0;
            if (reply && (maximize ? x > v : x < v)) *reply = moves[i];
            if (maximize) { v = std::max(v,x); alpha = std::max(alpha,v); }
            else { v = std::min(v,x); beta = std::min(beta,v); }
            if (alpha >= beta) break;
        }
        return v;
    }

    bool find(Position& pos, const Net& net, const std::vector<MoveScore>& moves,
              int base, int shallow, const std::vector<Move>& hints, int budget,
              const std::function<bool()>& stop, int depth = 4, int leader = -1, int quiet = 2) {
        qlimit = quiet;
        qnodes = 0;
        leaderWin = baseWin = -1;
        replies.assign(moves.size(),MOVE_NONE);
        nodes = hits = evaluations = 0;
        exhausted = false;
        best = -1;
        value = -1;
        table.assign(depth == 2 ? 1024 : 16384,Entry{});
        first.clear();
        cache.clear();
        std::vector<int> order;
        for (int i = 0; i < int(moves.size()); ++i) order.push_back(i);
        // 기준 수를 먼저 정확히 채점해 동률이면 교정하지 않는다.
        auto priority = [&](int i) { return i == base ? 3 : i == leader ? 2 : int(i == shallow); };
        std::stable_sort(order.begin(),order.end(),[&](int i, int j) {
            if (priority(i) != priority(j)) return priority(i) > priority(j);
            return moves[i].initialWin > moves[j].initialWin;
        });
        for (int i : order) {
            const auto& m = moves[i];
            float x = m.proof == ProofStatus::WIN ? 1.f : 0.f;
            if (m.proof == ProofStatus::UNKNOWN) {
                StateInfo state;
                pos.do_move(m.move,state);
                const Move hint = hints.empty() ? MOVE_NONE : hints[i];
                // 깊이 1 선두와 실전 선택은 완전한 창으로 비교해 반박 수와 하락폭을 보존한다.
                if (i == base || i == leader)
                    x = search(pos,net,depth-1,-1.f,2.f,budget,stop,hint,&replies[i]);
                else {
                    x = search(pos,net,depth-1,value,std::nextafter(value,2.f),budget,stop,hint,&replies[i]);
                    if (!exhausted && x > value && x < 1)
                        x = search(pos,net,depth-1,value,2.f,budget,stop,hint,&replies[i]);
                }
                pos.undo_move(m.move);
                if (exhausted) return false;
            }
            if (i == base) baseWin = x;
            if (i == leader) leaderWin = x;
            if (x > value) { value = x; best = i; }
            if (value == 1 && (leader < 0 || leaderWin >= 0)) break;
        }
        return !(stop && stop());
    }
};
} // namespace dolus::zero
