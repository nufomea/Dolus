// ======================================================================
// Dolus 3 — src/search/limits.h
// ======================================================================
// 책임: 탐색 제한과 수 선택 정책 정의.
//
// 포함할 내용:
//   - struct SearchLimits { int64_t time_ms, nodes; int depth; int64_t wtime, btime, winc, binc; int movestogo; bool infinite; overhead_ms; exclude_root }
//   - struct SelectionPolicy { int random_margin_cp, random_until_ply, random_max_candidates; enum {UNIFORM, WEIGHTED} mode; double temperature; }
//   - struct EngineOptions { int threads; size_t hash_mb; EvalMode(nnue/hce/hybrid); double hce_weight; bool keep_tt; bool phase2_pruning; std::string net_path; }
//
// 사용처: search/timeman.h, search/search.h, cli/settings.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::search, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../core/types.h"
#include "../eval/evaluate.h"

namespace dolus::search {

using namespace core;

// 탐색 제한. 0 은 "제한 없음".
//   time_ms : 수당 시간. 도달하면 즉시 중단 (hard)
//   nodes   : 전체 노드 수. 도달하면 즉시 중단
//   depth   : 반복 깊이 상한
//   wtime/btime/winc/binc/movestogo : 시계 대국 (soft/hard 계산, timeman.h)
struct SearchLimits {
    int64_t time_ms = 0;
    uint64_t nodes = 0;
    int depth = 0;
    int64_t wtime = 0, btime = 0, winc = 0, binc = 0;
    int movestogo = 0;
    bool infinite = false;
    bool stop_on_mate = true;  // 메이트가 증명되면 중단 (UCI go infinite 만 false)
    int64_t overhead_ms = 20;  // 시계 대국에서 남겨 둘 입출력 지연 여유 (UCI Move Overhead)
    std::vector<Move> exclude_root;  // 루트에서 두지 않을 수 (기보 평가: 2번째로 좋은 수·메이트 없는 최선수)

    bool use_clock() const { return wtime > 0 || btime > 0; }
    bool unlimited() const { return !time_ms && !nodes && !depth && !use_clock(); }
};

// 근사 최선수 랜덤 선택 (구현: M6, search/root_select.h)
struct SelectionPolicy {
    int random_margin_cp = 0;  // 0 = 끔
    int random_until_ply = 0;  // 0 = 항상
    int random_max_candidates = 4;
    bool weighted = false;
    double temperature = 1.0;  // weighted: 확률 ∝ exp((점수 − 최선) / (100·T))
    int verify_budget_pct = 20;  // 후보 검증 비용 상한 (원래 탐색 대비 %)
};

// 탐색 기법 스위치 (M5). v1 비교·회귀 확인과 Phase 2 실험에 쓴다. 기본은 모두 켬.
struct SearchFeatures {
    bool aspiration = true;
    bool null_move = true;   // 검증 탐색 포함
    bool lmr = true;
    bool history = true;     // 버터플라이·캡처 히스토리, 카운터무브 (끄면 MVV-LVA + 킬러)
    bool check_ext = true;
    bool qsearch = true;     // 끄면 깊이 0 에서 정적 평가 (학습 FAST 모드 선택 사항)
    // [Phase 2] (M10 실험, DESIGN §4.2). SPRT 를 통과한 것만 기본으로 켠다 (rfp, lmp, futility, iir, see)
    bool rfp = true;        // Reverse futility: !PV, depth ≤ 6, eval − 80·depth ≥ β → eval
    bool iir = true;        // IIR: TT 수가 없고 depth ≥ 4 → depth − 1
    bool lmp = true;        // LMP: !PV, depth ≤ 8, 조용한 수 moveCount > 3 + depth² → 나머지 조용한 수 생략
    bool futility = true;   // Futility: depth ≤ 6, eval + 100 + 100·depth ≤ α 인 조용한(체크 아닌) 수 생략
    bool see_prune = true;  // SEE 가지치기: depth ≤ 6, 조용한 수 SEE < −50·depth, 캡처 SEE < −100·depth 생략

    static SearchFeatures v1() {
        SearchFeatures f{false, false, false, false, false};
        f.rfp = f.iir = f.lmp = f.futility = f.see_prune = false;
        return f;
    }
    // M5~M9 의 탐색 (Phase 2 모두 끔): SPRT 비교용 프리셋 v2
    static SearchFeatures v2() {
        SearchFeatures f;
        f.rfp = f.iir = f.lmp = f.futility = f.see_prune = false;
        return f;
    }
    // iir·see 를 넣기 전 탐색: 비교용 프리셋 v3
    static SearchFeatures v3() {
        SearchFeatures f;
        f.iir = f.see_prune = false;
        return f;
    }
    // 이름으로 스위치 켜기/끄기 (Phase 2: rfp, iir, lmp, futility, see / 기본 기법: asp, nmp, lmr, history, checkext).
    // 모르는 이름이면 false. 엔진 대 엔진 정밀 검사(test match, sprt 워크플로)에 쓴다
    bool set_phase2(const std::string& name, bool on) {
        if (name == "asp") aspiration = on;
        else if (name == "nmp") null_move = on;
        else if (name == "lmr") lmr = on;
        else if (name == "history") history = on;
        else if (name == "checkext") check_ext = on;
        else if (name == "rfp") rfp = on;
        else if (name == "iir") iir = on;
        else if (name == "lmp") lmp = on;
        else if (name == "futility") futility = on;
        else if (name == "see") see_prune = on;
        else return false;
        return true;
    }
};

struct EngineOptions {
    int threads = 1;  // Lazy SMP 쓰레드 수 (엔진 기본 1, CLI 설정 기본은 코어 수/2)
    size_t hash_mb = 32;
    eval::EvalMode eval_mode = eval::EvalMode::NNUE;  // 기본 NNUE
    double hce_weight = 0.3;                          // HYBRID 의 HCE 비중
    bool keep_tt = true;                              // 대국 간 TT 유지
    bool phase2_pruning = false;
    SearchFeatures features;
    std::shared_ptr<const eval::HceWeights> hce_weights;  // null = 전역 g_hceWeights
    bool hce_exchange = eval::HceExchangeDefault;         // HCE 교환 성향 항 (재료 차 × 교환 진행도)
    SelectionPolicy selection;   // 근사 최선수 랜덤 선택 (기본 끔)
    uint64_t random_seed = 0;    // 0 = 매번 다른 시드
    std::string net_path = "nets/dolus.nnue";
};

}  // namespace dolus::search
