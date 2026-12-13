// ======================================================================
// Dolus 3.0 — src/eval/evaluate.h
// ======================================================================
// 책임: 평가 모드 선택(nnue 기본 / hce / hybrid), 평가 캐시, 평가 캐시, 탐색용 차례 기준 변환.
//
// 포함할 내용:
//   - enum class EvalMode { NNUE, HCE, HYBRID } (사용자 선택, 자동 전환 없음); double hce_weight (HYBRID: (1-w)·NNUE + w·HCE, 기본 0.3)
//   - struct EvalCache { key → Value(차례 기준), 쓰레드별 }
//   - struct EvalContext { AccumulatorStack acc; RootCache root; net(공유 망 스냅숏); PawnCache pawns; EvalCache cache; EvalMode mode; double hce_weight; }
//   - Value evaluate(const Position&, EvalContext&) → 차례(side-to-move) 기준 cp. 엔진 내부의 모든 평가값은 차례 기준이며,
//     백 기준 변환은 사람에게 보여 줄 때(CLI)만 한다.
//   - NNUE 모드에서 망이 없으면 HCE로 전환하지 않음: bool ready(std::string* why) 가 false → 엔진이 탐색 거부
//
// 사용처: search/search.h, cli/play_session.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "hce.h"
#include "nnue.h"

namespace dolus::eval {

using namespace core;

// 엔진 평가 모드 (사용자 선택, 자동 전환 없음)
enum class EvalMode { NNUE, HCE, HYBRID };

inline const char* eval_mode_name(EvalMode m) {
    return m == EvalMode::NNUE ? "nnue" : m == EvalMode::HCE ? "hce" : "hybrid";
}
inline bool parse_eval_mode(const std::string& s, EvalMode& out) {
    if (s == "nnue") out = EvalMode::NNUE;
    else if (s == "hce") out = EvalMode::HCE;
    else if (s == "hybrid") out = EvalMode::HYBRID;
    else return false;
    return true;
}

// 엔진 공유 망이 불러와져 있는가
inline bool nnue_available() { return current_network() != nullptr; }

// key → 차례 기준 평가값 캐시 (쓰레드별). key 에 차례가 포함되므로 그대로 안전하다.
class EvalCache {
public:
    explicit EvalCache(size_t entries = 16384) : table_(entries) {}
    bool probe(Key k, Value& v) const {
        const Entry& e = table_[k & (table_.size() - 1)];
        if (e.key != k || !e.valid) return false;
        v = e.value;
        return true;
    }
    void store(Key k, Value v) {
        Entry& e = table_[k & (table_.size() - 1)];
        e.key = k;
        e.value = v;
        e.valid = true;
    }
    void clear() {
        for (Entry& e : table_) e.valid = false;
    }

private:
    struct Entry {
        Key key = 0;
        Value value = 0;
        bool valid = false;
    };
    std::vector<Entry> table_;
};

struct EvalContext {
    PawnCache pawns;
    EvalCache cache;
    AccumulatorStack acc;  // NNUE 증분 갱신 스택 (쓰레드별)
    RootCache root;        // NNUE 루트 캐시 (쓰레드별, 탐색 사이에 유지)
    std::shared_ptr<const Network> net;  // 이 컨텍스트가 쓰는 망 (탐색 시작 시 공유 망을 복사)
    bool fixedNet = false;               // true 면 공유 망 대신 net 을 고정 사용 (엔진 비교·시험용)
    EvalMode mode = EvalMode::NNUE;
    double hce_weight = 0.3;  // HYBRID: (1-w)·NNUE + w·HCE
    const HceWeights* weights = &g_hceWeights;  // HCE 가중치 (엔진 비교 시 엔진마다 다르게 줄 수 있음)
    bool exchange = HceExchangeDefault;          // HCE 교환 성향 항 스위치
    void clear() {
        pawns.clear();
        cache.clear();
        root.clear();
    }
    bool uses_nnue() const { return mode != EvalMode::HCE; }
    // 공유 망 스냅숏 갱신 (탐색 시작 전, 엔진이 멈춰 있을 때). 망이 바뀌면 평가 캐시를 비운다.
    void sync_network() {
        if (fixedNet) return;
        auto cur = current_network();
        if (cur != net) {
            net = std::move(cur);
            cache.clear();
            root.clear();
        }
    }
    void set_fixed_network(std::shared_ptr<const Network> n) {
        fixedNet = n != nullptr;
        net = std::move(n);
        cache.clear();
        root.clear();
    }
    // 탐색 루트 설정 (search.h prepare)
    void begin_search(const Position& pos) {
        if (uses_nnue() && net) acc.reset(*net, pos, &root);
    }
    void push(const Position& pos) { acc.push(pos); }
    void pop() { acc.pop(); }
};

// 현재 모드로 평가할 수 있는가 (NNUE·HYBRID 는 망이 필요)
inline bool eval_ready(EvalContext& ctx, std::string* why = nullptr) {
    ctx.sync_network();
    if (ctx.mode == EvalMode::HCE) return true;
    if (ctx.net) return true;
    if (why)
        *why = std::string(eval_mode_name(ctx.mode))
             + " 모드에 필요한 NNUE 망이 없습니다. "
               "`net <file>`로 망을 지정하거나 `evalmode hce`로 모드를 바꾸세요.";
    return false;
}

// NNUE 평가 (차례 기준). 스택이 pos 와 맞지 않으면(탐색 밖에서 부른 경우) 루트로 다시 맞춘다.
inline Value evaluate_nnue(const Position& pos, EvalContext& ctx) {
    const Network& net = *ctx.net;
    if (!ctx.acc.in_sync(net, pos)) ctx.acc.reset(net, pos, &ctx.root);
    return evaluate(net, pos, ctx.acc);
}

// 차례 기준 평가값 (NNUE·HCE 모두 차례 기준을 그대로 반환하므로 변환이 없다)
// 전제: NNUE·HYBRID 는 eval_ready() 가 true 를 돌려준 뒤에 부른다.
inline Value evaluate(const Position& pos, EvalContext& ctx) {
    Value v = 0;
    if (ctx.cache.probe(pos.key(), v)) return v;
    switch (ctx.mode) {
    case EvalMode::HCE:
        v = evaluate_hce(pos, ctx.pawns, nullptr, *ctx.weights, ctx.exchange);
        break;
    case EvalMode::NNUE:
        v = evaluate_nnue(pos, ctx);
        break;
    case EvalMode::HYBRID: {
        const Value nn = evaluate_nnue(pos, ctx);
        const Value hc = evaluate_hce(pos, ctx.pawns, nullptr, *ctx.weights, ctx.exchange);
        v = Value(std::lround((1.0 - ctx.hce_weight) * nn + ctx.hce_weight * hc));
        break;
    }
    }
    ctx.cache.store(pos.key(), v);
    return v;
}


}  // namespace dolus::eval
