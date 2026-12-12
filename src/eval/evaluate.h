// ======================================================================
// Dolus 3.0 — src/eval/evaluate.h
// ======================================================================
// 책임: 평가 모드 선택(nnue 기본 / hce / hybrid), 평가 캐시, 평가 캐시, 탐색용 차례 기준 변환.
//
// 포함할 내용:
//   - enum class EvalMode { NNUE, HCE, HYBRID } (사용자 선택, 자동 전환 없음); double hce_weight (HYBRID: (1-w)·NNUE + w·HCE, 기본 0.3)
//   - struct EvalCache { key → Value(차례 기준), 쓰레드별 }
//   - struct EvalContext { AccumulatorStack acc; PawnCache pawns; EvalCache cache; EvalMode mode; double hce_weight; }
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

// NNUE 추론은 M7 에서 구현된다. 그 전까지 망은 항상 "없음".
inline bool nnue_available() { return false; }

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
    EvalMode mode = EvalMode::NNUE;
    double hce_weight = 0.3;  // HYBRID: (1-w)·NNUE + w·HCE
    const HceWeights* weights = &g_hceWeights;  // HCE 가중치 (엔진 비교 시 엔진마다 다르게 줄 수 있음)
    void clear() {
        pawns.clear();
        cache.clear();
    }
};

// 현재 모드로 평가할 수 있는가 (NNUE·HYBRID 는 망이 필요)
inline bool eval_ready(const EvalContext& ctx, std::string* why = nullptr) {
    if (ctx.mode == EvalMode::HCE) return true;
    if (nnue_available()) return true;
    if (why)
        *why = std::string(eval_mode_name(ctx.mode))
             + " 모드에 필요한 NNUE 망이 없습니다 (NNUE는 M7에서 구현). "
               "`net <file>`로 망을 지정하거나 `evalmode hce`로 모드를 바꾸세요.";
    return false;
}

// 차례 기준 평가값 (NNUE·HCE 모두 차례 기준을 그대로 반환하므로 변환이 없다)
inline Value evaluate(const Position& pos, EvalContext& ctx) {
    Value v = 0;
    if (ctx.cache.probe(pos.key(), v)) return v;
    switch (ctx.mode) {
    case EvalMode::HCE:
        v = evaluate_hce(pos, ctx.pawns, nullptr, *ctx.weights);
        break;
    case EvalMode::NNUE:
        v = 0;  // TODO(M7): nnue::evaluate(pos, acc) (차례 기준)
        break;
    case EvalMode::HYBRID: {
        const Value nn = 0;  // TODO(M7)
        const Value hc = evaluate_hce(pos, ctx.pawns, nullptr, *ctx.weights);
        v = Value(std::lround((1.0 - ctx.hce_weight) * nn + ctx.hce_weight * hc));
        break;
    }
    }
    ctx.cache.store(pos.key(), v);
    return v;
}


}  // namespace dolus::eval
