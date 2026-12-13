// ======================================================================
// Dolus 3.0 — src/train/selfplay.h
// ======================================================================
// 책임: 자기대국 워커 (게임 단위 병렬). 엔진 평가는 NNUE 모드 고정. HCE는 샘플의 정답 구성요소(hce, hce_prev_own) 계산에만 사용.
//
// 포함할 내용:
//   - make_selfplay_engine(cfg, net), play_fast_game(engine, cfg, seed) (모드 A, 깊이 1 + QS, ε-무작위 수)
//   - play_deep_game(engine, cfg, seed) (모드 B, 깊이/노드 제한, 루트 랜덤 선택, 필터, 조기 판정)
//   - run_selfplay(cfg, gen, net, first, count, workers, commit, stop) (게임 번호 순서대로 commit)
//   - 게임 종료 후 result, plies_to_end, hce_prev_own(같은 쪽 직전 수 직후 HCE) 채움 (DEEP: h>0 또는 record_hce일 때만 HCE 계산)
//   - 조기 판정 (DEEP), max_plies 무승부
//
// 사용처: train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "../game/game.h"
#include "../game/match.h"  // Adjudicator
#include "../game/random_pos.h"
#include "../search/engine.h"
#include "../eval/hce.h"  // 정답 구성요소 계산 전용
#include "dataformat.h"
#include "targets.h"  // trap_trend
#include "train_config.h"
#include "trainer.h"  // mix_seed

namespace dolus::train {


// 게임 하나의 기록
struct SelfplayGame {
    std::vector<PackedSample> samples;
    game::GameResult result = game::GameResult::ONGOING;
    game::Termination term = game::Termination::NONE;
    int plies = 0;
};

// 자기대국 엔진 하나 (워커별). NNUE 고정, 쓰레드 1, 작은 TT.
inline std::unique_ptr<search::Engine> make_selfplay_engine(const TrainConfig& cfg,
                                                           std::shared_ptr<const eval::Network> net) {
    auto e = std::make_unique<search::Engine>();
    search::EngineOptions o = e->options();
    o.threads = 1;
    o.hash_mb = size_t(cfg.selfplay_hash_mb);
    o.eval_mode = eval::EvalMode::NNUE;  // 학습 엔진은 항상 nnue (설정으로 바꿀 수 없음)
    o.keep_tt = false;
    o.random_seed = 1;
    o.features = search::SearchFeatures::v3();  // 학습 탐색은 3.0 기법으로 고정 (재현성; iir·see 는 대국 SPRT 로만 검증됨)
    o.features.qsearch = cfg.mode == TrainMode::FAST ? cfg.fast_qsearch : true;
    auto& sel = o.selection;
    if (cfg.mode == TrainMode::FAST) {
        sel.random_margin_cp = cfg.fast_random_margin;
        sel.random_until_ply = 0;
        sel.random_max_candidates = cfg.fast_random_candidates;
    } else {
        sel.random_margin_cp = cfg.deep_random_margin;
        sel.random_until_ply = cfg.deep_random_until_ply;
    }
    sel.weighted = false;
    e->set_options(o);
    e->set_fixed_network(std::move(net));
    return e;
}

// 게임 시드 → 한 판 (모드 A). 같은 망·설정·시드면 항상 같은 기록이 나온다.
// 기록: 수를 둔 직후 포지션 s_t 마다 1개 (종료 포지션 포함).
//   search_score: 둔 수의 깊이 1 점수를 s_t 의 차례 기준으로 (ε-무작위 수는 0)
//   hce: hce(s_t), hce_prev_own: hce(s_{t-2}) (같은 쪽의 직전 수가 없으면 hce(s_t) → 개선 점수 0)
inline SelfplayGame play_fast_game(search::Engine& e, const TrainConfig& cfg, uint64_t gameSeed) {
    SelfplayGame out;
    util::Rng rng(gameSeed);
    const std::string fen = game::random_start_fen(rng, cfg.pos);
    game::Game g;
    if (!g.start(fen)) g.start(StartFEN);
    e.clear_hash();  // 게임마다 같은 초기 상태 (재현성)
    e.reseed(mix_seed(gameSeed, 0x5E1));
    eval::PawnCache pawns(1024);
    search::SearchLimits lim;
    lim.depth = 1;
    lim.nodes = uint64_t(cfg.fast_max_nodes);
    while (!g.over()) {
        if (int(g.ply_count()) >= cfg.max_plies) {
            g.adjudicate(game::GameResult::DRAW, game::Termination::MAX_PLIES);
            break;
        }
        const search::SearchResult r = e.go(g.start_fen(), g.moves(), lim);
        Move m = r.ok ? r.best : MOVE_NONE;
        int score = r.ok ? -r.score_stm : 0;
        if (m == MOVE_NONE || rng.real01() < cfg.fast_epsilon) {
            MoveList<LEGAL> ml(g.pos());
            const Move rm = ml.begin()[rng.uniform(ml.size())].move;
            if (rm != m) score = 0;
            m = rm;
        }
        g.play(m);
        PackedSample smp = pack(g.pos());
        smp.ply = uint16_t(std::min<size_t>(65535, g.ply_count()));
        smp.search_score = clamp_i16(score);
        smp.hce = clamp_i16(eval::evaluate_hce(g.pos(), pawns));
        smp.flags |= SF_HAS_HCE;
        if (is_noisy(g.pos(), cfg.quiet_margin)) smp.flags |= SF_NOISY;  // 기록은 모두, 거르기는 학습 때 (fast_quiet_only)
        const size_t i = out.samples.size();
        smp.hce_prev_own = i >= 2 ? out.samples[i - 2].hce : smp.hce;
        out.samples.push_back(smp);
    }
    out.result = g.result();
    out.term = g.termination();
    out.plies = int(g.ply_count());
    const size_t T = out.samples.size();
    for (size_t i = 0; i < T; ++i) {
        PackedSample& smp = out.samples[i];
        smp.plies_to_end = uint16_t(T - 1 - i);
        if (i + 4 < T) smp.trap = int16_t(trap_trend(smp.hce, out.samples[i + 2].hce, out.samples[i + 4].hce));
        const Color stm = smp.stm();
        if (out.result == game::GameResult::DRAW) smp.result = 0;
        else {
            const bool whiteWon = out.result == game::GameResult::WHITE_WIN;
            smp.result = int8_t((whiteWon == (stm == WHITE)) ? 1 : -1);
        }
    }
    return out;
}

// 모드 B 조기 판정 설정 (DESIGN §6.4, 양쪽 수 기준)
inline game::Adjudication deep_adjudication(const TrainConfig& cfg) {
    game::Adjudication a;
    a.enabled = cfg.adjudicate;
    return a;
}

// 게임 시드 → 한 판 (모드 B). 같은 망·설정·시드면 항상 같은 기록이 나온다.
// 기록: 탐색한 포지션 s_t 마다 1개 (수를 두기 전). search_score = 그 포지션의 루트 점수(차례 기준).
//   필터(기본 켬): 체크 중인 포지션, 최선수(탐색 결과 수)가 캡처인 포지션은 기록하지 않는다 (게임은 그대로 진행).
//   hce / hce_prev_own: record_hce 또는 h0 > 0 일 때만 계산 (hce_prev_own = 같은 쪽 직전 탐색 포지션 s_{t-2} 의 HCE).
//   조기 판정: 매 수 루트 점수를 백 기준으로 Adjudicator 에 넣는다.
//   plies_to_end = (게임 총 ply) − (s_t 의 ply 번호)
inline SelfplayGame play_deep_game(search::Engine& e, const TrainConfig& cfg, uint64_t gameSeed) {
    SelfplayGame out;
    util::Rng rng(gameSeed);
    const std::string fen = game::random_start_fen(rng, cfg.pos);
    game::Game g;
    if (!g.start(fen)) g.start(StartFEN);
    e.clear_hash();
    e.reseed(mix_seed(gameSeed, 0x5E2));
    const bool withHce = cfg.record_hce || cfg.h0 > 0;
    eval::PawnCache pawns(1024);
    search::SearchLimits lim;
    lim.depth = cfg.deep_depth;
    lim.nodes = uint64_t(cfg.deep_nodes);
    game::Adjudicator judge(deep_adjudication(cfg));
    std::vector<int> plyOf;      // 샘플별 ply 번호
    std::vector<int16_t> hceAt;  // ply 별 HCE (withHce)
    while (!g.over()) {
        const int ply = int(g.ply_count());
        if (ply >= cfg.max_plies) {
            g.adjudicate(game::GameResult::DRAW, game::Termination::MAX_PLIES);
            break;
        }
        const search::SearchResult r = e.go(g.start_fen(), g.moves(), lim);
        Move m = r.ok ? r.best : MOVE_NONE;
        if (m == MOVE_NONE) {  // 탐색 실패 (정상적으로는 없음): 첫 합법수
            MoveList<LEGAL> ml(g.pos());
            m = ml.begin()->move;
        }
        const Position& pos = g.pos();
        const int16_t h = withHce ? clamp_i16(eval::evaluate_hce(pos, pawns)) : int16_t(0);
        if (withHce) hceAt.push_back(h);
        const bool skip = (cfg.filter_check && pos.checkers()) || (cfg.filter_capture && is_capture(m));
        if (!skip && r.ok) {
            PackedSample smp = pack(pos);
            smp.ply = uint16_t(std::min(65535, ply));
            smp.search_score = clamp_i16(r.score_stm);
            if (withHce) {
                smp.hce = h;
                smp.hce_prev_own = ply >= 2 ? hceAt[size_t(ply - 2)] : h;
                smp.flags |= SF_HAS_HCE;
            }
            out.samples.push_back(smp);
            plyOf.push_back(ply);
        }
        const Color stm = pos.side_to_move();
        if (!g.play(m)) break;
        if (r.ok) {
            const game::GameResult j = judge.push(stm == WHITE ? r.score_stm : -r.score_stm, ply);
            if (j != game::GameResult::ONGOING && !g.over()) {
                g.adjudicate(j, game::Termination::ADJUDICATION);
                break;
            }
        }
    }
    out.result = g.result();
    out.term = g.termination();
    out.plies = int(g.ply_count());
    for (size_t i = 0; i < out.samples.size(); ++i) {
        PackedSample& smp = out.samples[i];
        smp.plies_to_end = uint16_t(std::min(65535, out.plies - plyOf[i]));
        const Color stm = smp.stm();
        if (out.result == game::GameResult::DRAW) smp.result = 0;
        else {
            const bool whiteWon = out.result == game::GameResult::WHITE_WIN;
            smp.result = int8_t((whiteWon == (stm == WHITE)) ? 1 : -1);
        }
    }
    return out;
}

inline uint64_t game_seed(const TrainConfig& cfg, int gen, int64_t index) {
    return mix_seed(cfg.seed, 0x6A3E, uint64_t(gen), uint64_t(index));
}

// 게임 단위 병렬 자기대국.
//   [first, first + count) 번 게임을 workers 개 쓰레드로 두고, 끝난 게임을 "번호 순서대로" commit 에 넘긴다
//   (앞 번호 게임이 끝나야 뒤 게임을 넘김 → 파일 내용이 쓰레드 수와 무관).
//   stop 이 서면 새 게임을 시작하지 않고 진행 중인 게임만 마친다. 연속으로 이어지지 않는 게임은 버린다
//   (재개 시 같은 시드로 다시 두므로 결과는 같다). 반환: commit 된 게임 수
struct SelfplayStats {
    int64_t games = 0, samples = 0;
    int w = 0, d = 0, l = 0;  // 백 기준
    int64_t plies = 0;
};

inline int64_t run_selfplay(const TrainConfig& cfg, int gen, std::shared_ptr<const eval::Network> net, int64_t first,
                            int64_t count, int workers,
                            const std::function<void(int64_t index, const SelfplayGame&)>& commit,
                            std::atomic<bool>* stop) {
    std::mutex mtx;
    std::map<int64_t, SelfplayGame> pending;
    int64_t nextCommit = first;
    std::atomic<int64_t> nextGame{first};
    const int64_t end = first + count;
    auto worker = [&]() {
        auto e = make_selfplay_engine(cfg, net);
        while (!(stop && stop->load())) {
            const int64_t idx = nextGame.fetch_add(1);
            if (idx >= end) break;
            SelfplayGame g = cfg.mode == TrainMode::FAST ? play_fast_game(*e, cfg, game_seed(cfg, gen, idx))
                                                         : play_deep_game(*e, cfg, game_seed(cfg, gen, idx));
            std::lock_guard<std::mutex> lk(mtx);
            pending.emplace(idx, std::move(g));
            while (!pending.empty() && pending.begin()->first == nextCommit) {
                commit(nextCommit, pending.begin()->second);
                pending.erase(pending.begin());
                ++nextCommit;
            }
        }
    };
    const int n = int(std::max<int64_t>(1, std::min<int64_t>(workers, count)));
    std::vector<std::thread> ts;
    for (int i = 1; i < n; ++i) ts.emplace_back(worker);
    worker();
    for (auto& t : ts) t.join();
    return nextCommit - first;
}

}  // namespace dolus::train
