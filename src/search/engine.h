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

// 엔진 퍼사드: TT + 옵션 + 탐색기. 상위 계층(game, train, test, cli)의 유일한 탐색 진입점.
// M6 에서 내부가 Lazy SMP 쓰레드 풀로 바뀌어도 이 인터페이스는 유지된다.
class Engine {
public:
    Engine() : worker_(std::make_unique<Worker>(tt_)) {
        tt_.resize(opt_.hash_mb);
        apply_options();
    }

    const EngineOptions& options() const { return opt_; }

    // 해시 크기가 바뀌면 TT 재할당, 평가 모드나 HCE 비중이 바뀌면 TT 비우기
    void set_options(const EngineOptions& o) {
        const bool resize = o.hash_mb != opt_.hash_mb;
        const bool evalChanged = o.eval_mode != opt_.eval_mode || o.hce_weight != opt_.hce_weight;
        opt_ = o;
        if (resize) tt_.resize(opt_.hash_mb);
        if (evalChanged) clear_hash();
        apply_options();
    }

    bool ready(std::string* why = nullptr) const { return eval::eval_ready(worker_->eval_context(), why); }

    // 새 대국: 히스토리·킬러는 항상 비우고, TT 는 keep_tt 가 꺼져 있을 때만 비운다
    void new_game() {
        worker_->clear_history();
        if (!opt_.keep_tt) clear_hash();
    }
    // TT·평가 캐시·히스토리 모두 비움 (벤치 결정성)
    void clear_hash() {
        tt_.clear();
        worker_->eval_context().clear();
        worker_->clear_history();
    }
    int hashfull() const { return tt_.hashfull(); }

    SearchResult go(const std::string& startFen, const std::vector<Move>& moves, const SearchLimits& limits,
                    const IterCallback& onIter = {}, const StopPoll& poll = {}) {
        last_ = worker_->search(startFen, moves, limits, onIter, poll);
        return last_;
    }

    void stop() { worker_->request_stop(); }
    const SearchResult& last_result() const { return last_; }
    eval::EvalContext& eval_context() { return worker_->eval_context(); }

private:
    void apply_options() {
        eval::EvalContext& ctx = worker_->eval_context();
        ctx.mode = opt_.eval_mode;
        ctx.hce_weight = opt_.hce_weight;
        worker_->set_features(opt_.features);
    }

    EngineOptions opt_;
    TranspositionTable tt_;
    std::unique_ptr<Worker> worker_;
    SearchResult last_;
};

}  // namespace dolus::search
