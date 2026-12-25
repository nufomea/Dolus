// ======================================================================
// Dolus 4 (예비) — src/zero/agent.h
// ======================================================================
// 책임: 한 수 앞만 보는 수 선택. 합법수마다 "둔 뒤의 포지션"을 망으로 평가해 가장 좋은 수를 고른다 (탐색 없음).
//
// 포함할 내용:
//   - struct MoveScore { Move move; float score; bool exact; }   score = 두는 쪽 기준 가치 (−1 ~ 1)
//   - class Agent { evaluate(pos), choose(pos, rng, temperature) }
//
// 끝난 포지션은 망을 쓰지 않는다: 체크메이트 +1, 스테일메이트·50수·3회 동형·기물 불충분 0.
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <array>
#include <memory>
#include <vector>

#include "vit.h"
#include "../core/movegen.h"

namespace dolus::zero {

// 효용의 표시 척도. 실제 승률이 아닌 점수이다.
inline double win_percent(double v) { return 50.0 * (v + 1.0); }

struct MoveScore {
    Move move = MOVE_NONE;
    float score = 0;
    bool exact = false;  // 규칙으로 끝난 포지션 (망 평가가 아님)
    std::array<float, WDL_NB> wdl{};  // 두는 쪽 기준 승·무·패
    std::array<float, WDL_NB> progress{};  // 같은 관점의 결과별 조건부 진척도
    bool hasWDL = true;  // 새 형식은 항상 WDL 을 예측한다
};

// 수를 둔 뒤의 포지션이 규칙으로 끝났으면 true, 두는 쪽 기준 점수를 준다
inline bool terminal_after(const Position& after, float& score) {
    if (!has_legal_move(after)) score = after.checkers() ? 1.0f : 0.0f;
    else if (after.rule50_count() >= 100 || after.has_insufficient_material() || after.state()->repetition < 0) score = 0.0f;
    else return false;
    return true;
}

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
            } else {
                m.progress.fill(1.f);  // 이미 끝난 포지션. 실제 결과는 아래 one-hot 에 담는다.
                m.wdl[m.score > 0 ? WDL_WIN : m.score < 0 ? WDL_LOSS : WDL_DRAW] = 1;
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

private:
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
        pass_.forward(*net_, ptr_.data(), B, val_.data(), sc);
        for (int i = 0; i < B; ++i) {
            MoveScore& m = ms_[size_t(slot_[size_t(i)])];
            m.score = -val_[size_t(i)];  // 망은 상대(차례) 기준
            const float* p = pass_.wdl_prob(i);
            const float* t = pass_.progress_prob(i);
            m.wdl = {p[WDL_LOSS], p[WDL_DRAW], p[WDL_WIN]};
            m.progress = {t[WDL_LOSS], t[WDL_DRAW], t[WDL_WIN]};
        }
    }

    std::shared_ptr<const Net> net_;
    Pass pass_;
    std::vector<Features> feats_;
    std::vector<const Features*> ptr_;
    std::vector<int> slot_;
    std::vector<float> val_, sc_;
    std::vector<double> prob_;
    std::vector<MoveScore> ms_;
};

}  // namespace dolus::zero
