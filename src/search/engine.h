// ======================================================================
// Dolus 3.0 — src/search/engine.h
// ======================================================================
// 책임: 엔진 퍼사드: TT + 망 + 옵션 + 쓰레드 풀. 상위 계층(game, train, test, cli)의 유일한 탐색 진입점.
//
// 포함할 내용:
//   - class Engine { set_options(EngineOptions); load_net(path); new_game() (keep_tt면 TT 유지); clear_hash();
//   -   SearchResult go(const Position&, const std::vector<Key>& history, SearchLimits, SelectionPolicy, std::function<void(const IterationInfo&)> on_iter);
//   -   void stop(); const SearchStats& last_stats() }
//   - struct SearchResult { Move best, ponder; Value score_stm; Color stm; IterationInfo last; SearchStats stats; }
//
// 사용처: game/match.h, train/selfplay.h, test/bench.h, cli/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "threads.h"
#include "search.h"

namespace dolus::search {

// 엔진 퍼사드: TT + 옵션 + Lazy SMP 쓰레드 풀. 상위 계층(game, train, test, cli)의 유일한 탐색 진입점.
class Engine {
public:
    Engine() : pool_(tt_) {
        tt_.resize(opt_.hash_mb);
        pool_.seed_rng(opt_.random_seed);
        apply_options();
    }

    const EngineOptions& options() const { return opt_; }

    // 해시 크기가 바뀌면 TT 재할당, 평가 모드·HCE 비중·가중치가 바뀌면 TT 비우기
    void set_options(const EngineOptions& o) {
        const bool resize = o.hash_mb != opt_.hash_mb;
        const bool evalChanged = o.eval_mode != opt_.eval_mode || o.hce_weight != opt_.hce_weight
                              || o.hce_weights != opt_.hce_weights || o.hce_exchange != opt_.hce_exchange;
        const bool reseed = o.random_seed != opt_.random_seed;
        opt_ = o;
        if (resize) tt_.resize(opt_.hash_mb);
        if (reseed) pool_.seed_rng(opt_.random_seed);
        apply_options();
        if (evalChanged) clear_hash();
    }

    bool ready(std::string* why = nullptr) { return eval::eval_ready(pool_.main().eval_context(), why); }

    // 새 대국: 히스토리·킬러는 항상 비우고, TT 는 keep_tt 가 꺼져 있을 때만 비운다
    void new_game() {
        pool_.for_each([](Worker& w) { w.clear_history(); });
        if (!opt_.keep_tt) clear_hash();
    }
    // TT·평가 캐시·히스토리 모두 비움 (벤치 결정성)
    void clear_hash() {
        tt_.clear();
        pool_.for_each([](Worker& w) {
            w.eval_context().clear();
            w.clear_history();
        });
    }
    int hashfull() const { return tt_.hashfull(); }
    int threads() const { return pool_.size(); }

    SearchResult go(const std::string& startFen, const std::vector<Move>& moves, const SearchLimits& limits,
                    const IterCallback& onIter = {}, const StopPoll& poll = {}) {
        // 공유 NNUE 망이 바뀌었으면 TT 를 비운다 (저장된 staticEval·점수가 이전 망의 값)
        const void* net = fixedNet_ ? fixedNet_.get() : eval::current_network().get();
        if (net != lastNet_) {
            if (opt_.eval_mode != eval::EvalMode::HCE) clear_hash();
            lastNet_ = net;
        }
        last_ = pool_.go(startFen, moves, limits, opt_.selection, onIter, poll);
        return last_;
    }

    void stop() { pool_.stop(); }

    // 공유 망 대신 이 엔진만 쓸 망을 고정한다 (학습 자기대국·망 비교). nullptr 이면 공유 망으로 되돌림
    void set_fixed_network(std::shared_ptr<const eval::Network> net) {
        fixedNet_ = std::move(net);
        apply_options();
        clear_hash();
    }
    // 근사 최선수 랜덤 선택용 난수를 다시 시드 (같은 시드 → 같은 선택, 학습 재현성)
    void reseed(uint64_t seed) { pool_.seed_rng(seed ? seed : 1); }
    const SearchResult& last_result() const { return last_; }
    eval::EvalContext& eval_context() { return pool_.main().eval_context(); }

private:
    void apply_options() {
        pool_.set_size(opt_.threads);
        pool_.for_each([this](Worker& w) {
            eval::EvalContext& ctx = w.eval_context();
            ctx.mode = opt_.eval_mode;
            ctx.hce_weight = opt_.hce_weight;
            ctx.weights = opt_.hce_weights ? opt_.hce_weights.get() : &eval::g_hceWeights;
            ctx.exchange = opt_.hce_exchange;
            w.set_features(opt_.features);
            if (fixedNet_) ctx.set_fixed_network(fixedNet_);
            else if (ctx.fixedNet) ctx.set_fixed_network(nullptr);
        });
    }

    EngineOptions opt_;
    TranspositionTable tt_;
    ThreadPool pool_;
    SearchResult last_;
    const void* lastNet_ = nullptr;
    std::shared_ptr<const eval::Network> fixedNet_;
};

}  // namespace dolus::search
