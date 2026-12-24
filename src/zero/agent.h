// ======================================================================
// Dolus 4 (예비) — src/zero/agent.h
// ======================================================================
// 책임: 한 수 앞만 보는 수 선택. 합법수마다 "둔 뒤의 포지션"을 망으로 평가해 가장 좋은 수를 고른다.
//       선택 기능으로 두 수 앞(내 수 → 상대의 모든 응수)까지 보는 choose2 가 있다. 학습은 한 수 앞만 쓴다.
//
// 포함할 내용:
//   - struct MoveScore { Move move; float score; bool exact; }   score = 두는 쪽 기준 가치 (−1 ~ 1)
//   - struct Lookahead : 몇 수 앞을 볼지 ("망@2", "망@2t200" 표기), 층 반복 횟수 ("망@1x4")
//   - class Agent { evaluate(pos), choose(pos, rng, temperature), choose2(pos, 시간 제한), decide(pos, Lookahead) }
//
// 끝난 포지션은 망을 쓰지 않는다: 체크메이트 +1, 스테일메이트·50수·3회 동형·기물 불충분 0.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "vit.h"
#include "../core/movegen.h"

namespace dolus::zero {

inline double win_percent(double v) { return 50.0 * (v + 1.0); }

struct MoveScore {
    Move move = MOVE_NONE;
    float score = 0;
    bool exact = false;  // 규칙으로 끝난 포지션 (망 평가가 아님)
};

// 수를 둔 뒤의 포지션이 규칙으로 끝났으면 true, 두는 쪽 기준 점수를 준다
inline bool terminal_after(const Position& after, float& score) {
    if (!has_legal_move(after)) score = after.checkers() ? 1.0f : 0.0f;
    else if (after.rule50_count() >= 100 || after.has_insufficient_material() || after.state()->repetition < 0) score = 0.0f;
    else return false;
    return true;
}

struct Lookahead {
    int plies = 1;    // 1 또는 2
    int time_ms = 0;  // plies 2 의 수당 제한 (0 = 끝까지)
    int loops = 0;    // 층 묶음 반복 횟수 (0 = 망을 학습한 값)
    // "이름@<1|2>[x<반복>][t<ms>]" 의 뒤쪽을 떼어 읽는다 (예: @1x4, @2, @2x3t200). 표기가 틀리면 false
    static bool split(std::string& s, Lookahead& l) {
        l = Lookahead();
        const size_t at = s.rfind('@');
        if (at == std::string::npos) return true;
        const std::string v = s.substr(at + 1);
        s.resize(at);
        if (v[0] != '1' && v[0] != '2') return false;
        l.plies = v[0] - '0';
        size_t i = 1;
        auto num = [&](char key, int& out) {  // key 뒤의 1~6자리 양수. key 가 없으면 그대로
            if (i >= v.size() || v[i] != key) return true;
            const size_t b = ++i;
            while (i < v.size() && v[i] >= '0' && v[i] <= '9') ++i;
            if (i == b || i - b > 6) return false;
            out = std::stoi(v.substr(b, i - b));
            return out > 0;
        };
        return num('x', l.loops) && num('t', l.time_ms) && i == v.size() && l.loops <= LOOPS_MAX && (l.plies == 2 || !l.time_ms);
    }
};

class Agent {
public:
    explicit Agent(std::shared_ptr<const Net> net) : net_(std::move(net)) {}
    const Net& net() const { return *net_; }
    void set_net(std::shared_ptr<const Net> n) { net_ = std::move(n); }

    // 모든 합법수의 점수. tokenScale: 정보별 배율 TOKEN_NB 개 (해석용, null = 1)
    const std::vector<MoveScore>& evaluate(Position& pos, const float* tokenScale = nullptr) {
        MoveList<LEGAL> list(pos);
        ms_.clear();
        slot_.clear();
        if (feats_.size() < list.size()) feats_.resize(list.size());
        StateInfo si;
        for (const ExtMove& e : list) {
            MoveScore m;
            m.move = e.move;
            pos.do_move(e.move, si);
            m.exact = terminal_after(pos, m.score);
            if (!m.exact) {
                extract(board_of(pos), feats_[slot_.size()], net_->cfg.kind, net_->cfg.tokens);
                slot_.push_back(int(ms_.size()));
            }
            pos.undo_move(e.move);
            ms_.push_back(m);
        }
        run(tokenScale);
        return ms_;
    }

    // 직전 evaluate 와 같은 후보를 다른 토큰 배율로 다시 평가 (특징은 그대로)
    const std::vector<MoveScore>& rescore(const float* tokenScale) {
        run(tokenScale);
        return ms_;
    }

    // temperature 0 = 최선수, 아니면 확률 ∝ exp(점수 / T). best: 최선 점수. 반환: 고른 수의 번호 (−1 = 합법수 없음)
    int choose(Position& pos, util::Rng* rng = nullptr, double temperature = 0, float* best = nullptr) {
        evaluate(pos);
        return pick(rng, temperature, best);
    }
    int pick(util::Rng* rng = nullptr, double temperature = 0, float* best = nullptr) {
        int b = -1;
        for (int i = 0; i < int(ms_.size()); ++i)
            if (b < 0 || ms_[size_t(i)].score > ms_[size_t(b)].score) b = i;
        if (b < 0) return -1;
        if (best) *best = ms_[size_t(b)].score;
        if (!rng || temperature <= 0) return b;
        double sum = 0;
        prob_.resize(ms_.size());
        for (size_t i = 0; i < ms_.size(); ++i)
            sum += prob_[i] = std::exp((double(ms_[i].score) - ms_[size_t(b)].score) / temperature);
        double r = rng->real01() * sum;
        for (size_t i = 0; i < ms_.size(); ++i)
            if ((r -= prob_[i]) < 0) return int(i);
        return b;
    }
    const std::vector<MoveScore>& scores() const { return ms_; }

    // 두 수 앞: 수의 점수 = 상대의 모든 응수 뒤 값 중 최솟값. 반환과 best 는 choose 와 같다.
    // 한 수 앞 점수 순서로 보고, 최선보다 나을 수 없는 수는 남은 응수를 건너뛴다 (고르는 수의 값은 전부 볼 때와 같다).
    // timeMs > 0: 시간이 지나면 거기까지 끝까지 본 수 중에서 고른다. 첫 후보는 항상 끝까지 본다.
    // 끝까지 보지 않은 수의 scores() 는 상한이거나 한 수 앞 점수다.
    int choose2(Position& pos, int timeMs = 0, float* best = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const int first = choose(pos);
        if (first < 0) return -1;
        order_.resize(ms_.size());
        for (size_t i = 0; i < order_.size(); ++i) order_[i] = int(i);
        std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return ms_[size_t(a)].score > ms_[size_t(b)].score; });
        int b = -1;
        float bs = -2;
        Move killer = MOVE_NONE;  // 직전에 수를 반박한 응수. 다른 수에도 통하는 일이 많다
        StateInfo si;
        for (int i : order_) {
            MoveScore& m = ms_[size_t(i)];
            if (!m.exact) {
                if (b >= 0 && timeMs > 0 && std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(timeMs)) break;
                pos.do_move(m.move, si);
                m.score = replies(pos, bs, killer);
                pos.undo_move(m.move);
            }
            if (m.score > bs) {
                bs = m.score;
                b = i;
            }
            if (bs >= 1.0f) break;
        }
        if (best) *best = bs;
        return b;
    }
    int decide(Position& pos, const Lookahead& l, float* best = nullptr) {
        loops_ = l.loops;
        return l.plies == 2 ? choose2(pos, l.time_ms, best) : choose(pos, nullptr, 0, best);
    }

private:
    // 상대 차례인 pos 에서 모든 응수 뒤 내 값의 최솟값. alpha 이하로 내려가면 그만둔다 (그때 값은 상한)
    float replies(Position& pos, float alpha, Move& killer) {
        MoveList<LEGAL> list(pos);
        rep_.clear();
        for (const ExtMove& e : list) {
            const Piece cap = pos.piece_on(to_sq(e.move));
            const int k = e.move == killer ? 100 : cap != NO_PIECE ? 10 + 8 * type_of(cap) - type_of(pos.piece_on(from_sq(e.move))) : 0;
            rep_.push_back({-k, e.move});
        }
        std::stable_sort(rep_.begin(), rep_.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        float low = 2;
        StateInfo si;
        size_t batch = 4;  // 앞쪽 응수에서 끝나는 일이 많아 작게 시작한다
        for (size_t i = 0; i < rep_.size(); batch = 16) {
            if (feats_.size() < batch) feats_.resize(batch);
            size_t n = 0;
            for (; i < rep_.size() && n < batch; ++i) {
                const Move r = rep_[i].second;
                float s;
                pos.do_move(r, si);
                const bool end = terminal_after(pos, s);
                if (!end) {
                    extract(board_of(pos), feats_[n], net_->cfg.kind, net_->cfg.tokens);
                    rmv_[n++] = r;
                }
                pos.undo_move(r);
                if (end && -s < low) {
                    low = -s;
                    if (low <= alpha) { killer = r; return low; }
                }
            }
            if (!n) continue;
            ptr_.resize(n);
            val_.resize(n);
            for (size_t k = 0; k < n; ++k) ptr_[k] = &feats_[k];
            pass_.forward(*net_, ptr_.data(), int(n), val_.data(), nullptr, nullptr, loops_);  // 내 차례 = 내 기준 값
            for (size_t k = 0; k < n; ++k)
                if (val_[k] < low) {
                    low = val_[k];
                    if (low <= alpha) { killer = rmv_[k]; return low; }
                }
        }
        return low;
    }

    void run(const float* tokenScale) {
        const int B = int(slot_.size());
        if (!B) return;
        ptr_.resize(size_t(B));
        val_.resize(size_t(B));
        for (int i = 0; i < B; ++i) ptr_[size_t(i)] = &feats_[size_t(i)];
        const float* sc = nullptr;
        if (tokenScale) {
            sc_.resize(size_t(B) * TOKEN_NB);
            for (int i = 0; i < B; ++i) std::copy_n(tokenScale, TOKEN_NB, &sc_[size_t(i) * TOKEN_NB]);
            sc = sc_.data();
        }
        pass_.forward(*net_, ptr_.data(), B, val_.data(), sc, nullptr, loops_);
        for (int i = 0; i < B; ++i) ms_[size_t(slot_[size_t(i)])].score = -val_[size_t(i)];  // 망은 상대(차례) 기준
    }

    std::shared_ptr<const Net> net_;
    Pass pass_;
    std::vector<Features> feats_;
    std::vector<const Features*> ptr_;
    std::vector<int> slot_;
    std::vector<float> val_, sc_;
    std::vector<double> prob_;
    std::vector<MoveScore> ms_;
    std::vector<int> order_;
    std::vector<std::pair<int, Move>> rep_;
    Move rmv_[16];
    int loops_ = 0;
};

}  // namespace dolus::zero
