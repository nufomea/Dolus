// ======================================================================
// Dolus 3.0 — src/train/float_net.h
// ======================================================================
// 책임: 학습용 float 망 (eval/nnue_arch.h와 같은 구조).
//
// 포함할 내용:
//   - struct FloatNet { std::vector<float> ftW, ftB, outW; float outB; init(Rng&) }
//   - forward(sparse 특징 2관점) → 차례 기준 출력 (cp/100)
//   - backward(grad) → 희소 FT 기울기(활성 행만) + 출력층 기울기
//   - Network quantize() const (SCALE=100), write/read float 상태, from_network (시작 망)
//   - struct Grad (건드린 FT 행만 추적), backward()
//
// 사용처: train/optimizer.h, train/trainer.h, train/checkpoint.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "../eval/nnue.h"
#include "../util/rng.h"

namespace dolus::train {


// 양자화 범위 안에 머물도록 학습 중 가중치를 자르는 한계 (FT·출력 모두).
//  - FT: |w|·QA ≤ 505 → 활성 특징 37개 + 편향이 모두 최대여도 accumulator 19,190 < 32,767 (int16)
//  - 출력: |w|·QB ≤ 127 → Σ QA²·|w| (256개) = 2.11e9 < 2^31 이라 int32 SIMD 경로를 항상 쓸 수 있다
constexpr float WEIGHT_CLIP = 1.98f;
constexpr uint32_t EXPORT_SCALE = 100;  // 학습 단위(출력 1.0 = 100cp) 그대로 내보낸다

struct FloatNet {
    std::vector<float> ftW, ftB, outW;
    float outB = 0;

    FloatNet() : ftW(size_t(eval::INPUTS) * eval::HIDDEN), ftB(eval::HIDDEN), outW(2 * eval::HIDDEN) {}

    static constexpr size_t param_count() { return size_t(eval::INPUTS) * eval::HIDDEN + eval::HIDDEN + 2 * eval::HIDDEN + 1; }

    void init(util::Rng& rng) {
        auto u = [&](float a) { return float((rng.real01() * 2.0 - 1.0) * a); };
        for (float& w : ftW) w = u(0.05f);
        for (float& b : ftB) b = 0.1f + u(0.05f);
        for (float& w : outW) w = u(0.1f);
        outB = 0;
    }

    // 정방향: 차례 기준 출력 (cp/100). accUs/accThem 에 은닉 accumulator 를 남긴다(역전파용)
    float forward(const int* us, int nu, const int* them, int nt, float* accUs, float* accThem) const {
        constexpr int H = eval::HIDDEN;
        for (int i = 0; i < H; ++i) accUs[i] = accThem[i] = ftB[i];
        for (int k = 0; k < nu; ++k) {
            const float* r = &ftW[size_t(us[k]) * H];
            for (int i = 0; i < H; ++i) accUs[i] += r[i];
        }
        for (int k = 0; k < nt; ++k) {
            const float* r = &ftW[size_t(them[k]) * H];
            for (int i = 0; i < H; ++i) accThem[i] += r[i];
        }
        float y = outB;
        for (int i = 0; i < H; ++i) {
            const float a = std::min(1.0f, std::max(0.0f, accUs[i]));
            const float b = std::min(1.0f, std::max(0.0f, accThem[i]));
            y += a * a * outW[i] + b * b * outW[H + i];
        }
        return y;
    }

    void clip() {
        auto c = [](float& w) { w = std::min(WEIGHT_CLIP, std::max(-WEIGHT_CLIP, w)); };
        for (float& w : ftW) c(w);
        for (float& w : ftB) c(w);
        for (float& w : outW) c(w);
    }

    // 양자화된 엔진 망으로 내보내기 (SCALE = 100: 출력 1.0 = 100cp)
    std::unique_ptr<eval::Network> quantize() const {
        using namespace eval;
        auto net = std::make_unique<Network>();
        auto q16 = [](double v) { return int16_t(std::lround(std::max(-32767.0, std::min(32767.0, v)))); };
        for (size_t i = 0; i < ftW.size(); ++i) net->ftW[i] = q16(double(ftW[i]) * QA);
        for (int i = 0; i < HIDDEN; ++i) net->ftB[i] = q16(double(ftB[i]) * QA);
        for (int i = 0; i < 2 * HIDDEN; ++i) net->outW[i] = q16(double(outW[i]) * QB);
        net->outB = int32_t(std::lround(double(outB) * QA * QB));
        net->scale = EXPORT_SCALE;
        net->update_bounds();
        return net;
    }

    void write(util::BinWriter& w) const {
        w.f32_array(ftW.data(), ftW.size());
        w.f32_array(ftB.data(), ftB.size());
        w.f32_array(outW.data(), outW.size());
        w.f32(outB);
    }
    void read(util::BinReader& r) {
        r.f32_array(ftW.data(), ftW.size());
        r.f32_array(ftB.data(), ftB.size());
        r.f32_array(outW.data(), outW.size());
        outB = r.f32();
    }

    // 양자화 망에서 되돌리기 (from <net> 으로 시작할 때). 정밀도는 양자화 단위로 제한된다
    void from_network(const eval::Network& n) {
        using namespace eval;
        for (size_t i = 0; i < ftW.size(); ++i) ftW[i] = float(n.ftW[i]) / QA;
        for (int i = 0; i < HIDDEN; ++i) ftB[i] = float(n.ftB[i]) / QA;
        const double s = double(n.scale) / EXPORT_SCALE;  // 다른 SCALE 로 저장된 망도 출력 단위를 맞춘다
        for (int i = 0; i < 2 * HIDDEN; ++i) outW[i] = float(n.outW[i] * s / QB);
        outB = float(n.outB * s / (double(QA) * QB));
    }
};

// 기울기 버퍼. FT 는 크기가 크므로 이번 배치에서 건드린 행만 기록·초기화한다.
struct Grad {
    std::vector<float> ftW, ftB, outW;
    float outB = 0;
    std::vector<uint8_t> touched;  // 행별
    std::vector<int> rows;         // 건드린 행 목록 (추가 순서)

    Grad() : ftW(size_t(eval::INPUTS) * eval::HIDDEN), ftB(eval::HIDDEN), outW(2 * eval::HIDDEN), touched(eval::INPUTS) {}

    void clear() {
        constexpr int H = eval::HIDDEN;
        for (int r : rows) {
            std::fill(ftW.begin() + size_t(r) * H, ftW.begin() + size_t(r + 1) * H, 0.0f);
            touched[r] = 0;
        }
        rows.clear();
        std::fill(ftB.begin(), ftB.end(), 0.0f);
        std::fill(outW.begin(), outW.end(), 0.0f);
        outB = 0;
    }
    float* row(int r) {
        if (!touched[r]) {
            touched[r] = 1;
            rows.push_back(r);
        }
        return &ftW[size_t(r) * eval::HIDDEN];
    }
    // other 를 더한다 (샤드 합산, 고정 순서로 호출해 결정적)
    void add(const Grad& o) {
        constexpr int H = eval::HIDDEN;
        for (int r : o.rows) {
            float* d = row(r);
            const float* s = &o.ftW[size_t(r) * H];
            for (int i = 0; i < H; ++i) d[i] += s[i];
        }
        for (int i = 0; i < H; ++i) ftB[i] += o.ftB[i];
        for (int i = 0; i < 2 * H; ++i) outW[i] += o.outW[i];
        outB += o.outB;
    }
};

// 역전파: dy = dL/dy. accUs/accThem 은 forward 가 남긴 값
inline void backward(const FloatNet& net, const int* us, int nu, const int* them, int nt, const float* accUs,
                     const float* accThem, float dy, Grad& g) {
    constexpr int H = eval::HIDDEN;
    float dUs[H], dThem[H];
    for (int i = 0; i < H; ++i) {
        const float a = std::min(1.0f, std::max(0.0f, accUs[i]));
        const float b = std::min(1.0f, std::max(0.0f, accThem[i]));
        g.outW[i] += dy * a * a;
        g.outW[H + i] += dy * b * b;
        dUs[i] = (accUs[i] > 0.0f && accUs[i] < 1.0f) ? dy * net.outW[i] * 2.0f * accUs[i] : 0.0f;
        dThem[i] = (accThem[i] > 0.0f && accThem[i] < 1.0f) ? dy * net.outW[H + i] * 2.0f * accThem[i] : 0.0f;
        g.ftB[i] += dUs[i] + dThem[i];
    }
    g.outB += dy;
    for (int k = 0; k < nu; ++k) {
        float* r = g.row(us[k]);
        for (int i = 0; i < H; ++i) r[i] += dUs[i];
    }
    for (int k = 0; k < nt; ++k) {
        float* r = g.row(them[k]);
        for (int i = 0; i < H; ++i) r[i] += dThem[i];
    }
}

}  // namespace dolus::train
