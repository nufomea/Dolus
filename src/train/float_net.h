// ======================================================================
// Dolus 3.0 — src/train/float_net.h
// ======================================================================
// 책임: 학습용 float 망 (eval/nnue_arch.h와 같은 구조).
//
// 포함할 내용:
//   - struct FloatNet { ftW, ftB, 출력 버킷별 outW·outB, 수지상 가지 dW·dB·dA; nb, nd; init(Rng&) }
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

// 출력층 확장 상수 (엔진과 같음)
constexpr int OB_MAX = eval::OUT_BUCKETS_MAX;
constexpr int DN_MAX = eval::DENDRITES_MAX;
constexpr uint64_t DENDRITE_SEED = 0xDE4D417EULL;  // 가지 초기값 전용 난수 (결정적)

// 정방향 중간값 (역전파용)
struct Fwd {
    float accUs[eval::HIDDEN], accThem[eval::HIDDEN];
    float z[DN_MAX];  // 수지상 가지 입력 (clamp 전)
    float yBase = 0;  // 본체(선형 출력층)만의 출력. 가지는 정답 − yBase 를 배운다 (잔차 학습)
    int bucket = 0;
};

// 학습용 float 망. 출력층은 버킷·가지를 최대 크기로 잡아 두고 nb·nd 만큼만 쓴다
// (체크포인트·Adam 상태 크기가 설정과 무관하게 일정).
//   h_i = clamp(acc_i, 0, 1)²                       (us 관점 H개 + them 관점 H개 = 2H)
//   y   = outB[b] + Σ outW[b]·h + Σ_k dA[b][k] · clamp(z_k, 0, 1)²,   z_k = dB[b][k] + Σ dW[b][k]·h
// 은닉 크기 hidden(≤ HIDDEN)은 망마다 정한다. 배열의 행 간격은 항상 HIDDEN 이고 앞의 hidden 칸만 쓴다
// (2H 행은 [차례 관점: 0..hidden) [상대 관점: HIDDEN..HIDDEN+hidden)).
struct FloatNet {
    std::vector<float> ftW, ftB, outW, outB, dW, dB, dA;
    int nb = 1, nd = 0;  // 사용 중인 출력 버킷 수, 수지상 가지 수
    int hidden = eval::HIDDEN;

    FloatNet()
        : ftW(size_t(eval::INPUTS) * eval::HIDDEN), ftB(eval::HIDDEN), outW(size_t(OB_MAX) * 2 * eval::HIDDEN), outB(OB_MAX),
          dW(size_t(OB_MAX) * DN_MAX * 2 * eval::HIDDEN), dB(OB_MAX * DN_MAX), dA(OB_MAX * DN_MAX) {}

    // Adam 상태 배치: [ftW][ftB][outW][outB][dW][dB][dA]
    static constexpr size_t FT_N = size_t(eval::INPUTS) * eval::HIDDEN;
    static constexpr size_t OFF_FTB = FT_N;
    static constexpr size_t OFF_OUTW = OFF_FTB + eval::HIDDEN;
    static constexpr size_t OFF_OUTB = OFF_OUTW + size_t(OB_MAX) * 2 * eval::HIDDEN;
    static constexpr size_t OFF_DW = OFF_OUTB + OB_MAX;
    static constexpr size_t OFF_DB = OFF_DW + size_t(OB_MAX) * DN_MAX * 2 * eval::HIDDEN;
    static constexpr size_t OFF_DA = OFF_DB + OB_MAX * DN_MAX;
    static constexpr size_t param_count() { return OFF_DA + OB_MAX * DN_MAX; }
    // 3.0 형식(버킷·가지 없음)의 매개변수 수
    static constexpr size_t legacy_param_count() { return FT_N + eval::HIDDEN + 2 * eval::HIDDEN + 1; }

    void init(util::Rng& rng) {
        auto u = [&](util::Rng& g, float a) { return float((g.real01() * 2.0 - 1.0) * a); };
        for (float& w : ftW) w = u(rng, 0.05f);
        for (float& b : ftB) b = 0.1f + u(rng, 0.05f);
        for (int i = 0; i < 2 * eval::HIDDEN; ++i) outW[i] = u(rng, 0.1f);
        outB[0] = 0;
        // 확장 부분은 별도 난수로 (버킷·가지를 쓰지 않는 학습은 3.0 과 같은 초기값)
        util::Rng r2(DENDRITE_SEED);  // 호출자 난수 상태를 건드리지 않는다
        init_extension(r2);
        zero_unused();
    }
    // hidden < HIDDEN 이면 쓰지 않는 칸을 0 으로 (양자화 망에도 0 이 들어간다)
    void zero_unused() {
        constexpr int HS = eval::HIDDEN;
        if (hidden >= HS) return;
        auto z = [&](std::vector<float>& v) {
            for (size_t base = 0; base < v.size(); base += HS)
                std::fill(v.begin() + base + hidden, v.begin() + base + HS, 0.0f);
        };
        z(ftW); z(ftB); z(outW); z(dW);
    }
    // 버킷 0 을 나머지 버킷에 복사하고, 가지는 a = 0 (출력에 영향 없음), d·e 는 작은 무작위로 둔다
    void init_extension(util::Rng& rng) {
        constexpr int H2 = 2 * eval::HIDDEN;
        for (int b = 1; b < OB_MAX; ++b) {
            std::copy(outW.begin(), outW.begin() + H2, outW.begin() + size_t(b) * H2);
            outB[b] = outB[0];
        }
        for (int k = 0; k < DN_MAX; ++k) {
            for (int i = 0; i < H2; ++i) dW[size_t(k) * H2 + i] = float((rng.real01() * 2.0 - 1.0) * 0.05);
            dB[k] = 0.5f;
            dA[k] = 0.0f;
        }
        for (int b = 1; b < OB_MAX; ++b)
            for (int k = 0; k < DN_MAX; ++k) {
                std::copy(dW.begin() + size_t(k) * H2, dW.begin() + size_t(k + 1) * H2, dW.begin() + size_t(b * DN_MAX + k) * H2);
                dB[b * DN_MAX + k] = dB[k];
                dA[b * DN_MAX + k] = 0.0f;
            }
    }

    // 사용할 버킷·가지 수를 바꾼다. 버킷 1개 → 여러 개: 버킷 0 을 나머지에 복사 (출력이 그대로).
    // 가지를 새로 켜면 그 가지는 a = 0 에서 시작한다 (출력이 그대로). 반환: 버킷을 복사했는지
    bool set_shape(int newNb, int newNd) {
        constexpr int H2 = 2 * eval::HIDDEN;
        bool copied = false;
        for (int b = 0; b < OB_MAX; ++b)
            for (int k = nd; k < newNd; ++k) dA[b * DN_MAX + k] = 0.0f;
        if (nb == 1 && newNb > 1) {
            for (int b = 1; b < OB_MAX; ++b) {
                std::copy(outW.begin(), outW.begin() + H2, outW.begin() + size_t(b) * H2);
                outB[b] = outB[0];
                for (int k = 0; k < newNd; ++k) {
                    std::copy(dW.begin() + size_t(k) * H2, dW.begin() + size_t(k + 1) * H2, dW.begin() + size_t(b * DN_MAX + k) * H2);
                    dB[b * DN_MAX + k] = dB[k];
                    dA[b * DN_MAX + k] = dA[k];
                }
            }
            copied = true;
        }
        nb = newNb;
        nd = newNd;
        return copied;
    }

    // 정방향: 차례 기준 출력 (cp/100). f 에 역전파용 중간값을 남긴다
    float forward(const int* us, int nu, const int* them, int nt, int bucket, Fwd& f) const {
        constexpr int HS = eval::HIDDEN;  // 행 간격
        const int H = hidden;
        float* accUs = f.accUs;
        float* accThem = f.accThem;
        f.bucket = bucket;
        for (int i = 0; i < H; ++i) accUs[i] = accThem[i] = ftB[i];
        for (int k = 0; k < nu; ++k) {
            const float* r = &ftW[size_t(us[k]) * HS];
            for (int i = 0; i < H; ++i) accUs[i] += r[i];
        }
        for (int k = 0; k < nt; ++k) {
            const float* r = &ftW[size_t(them[k]) * HS];
            for (int i = 0; i < H; ++i) accThem[i] += r[i];
        }
        const float* w = &outW[size_t(bucket) * 2 * HS];
        float y = outB[bucket];
        for (int k = 0; k < nd; ++k) f.z[k] = dB[bucket * DN_MAX + k];
        for (int i = 0; i < H; ++i) {
            const float a = std::min(1.0f, std::max(0.0f, accUs[i]));
            const float b = std::min(1.0f, std::max(0.0f, accThem[i]));
            const float ha = a * a, hb = b * b;
            y += ha * w[i] + hb * w[HS + i];
            for (int k = 0; k < nd; ++k) {
                const float* d = &dW[size_t(bucket * DN_MAX + k) * 2 * HS];
                f.z[k] += ha * d[i] + hb * d[HS + i];
            }
        }
        f.yBase = y;
        for (int k = 0; k < nd; ++k) {
            const float c = std::min(1.0f, std::max(0.0f, f.z[k]));
            y += dA[bucket * DN_MAX + k] * c * c;
        }
        return y;
    }
    // 3.0 호환 (버킷 0, 가지 없음 가정 없이 현재 nb·nd 로 계산)
    float forward(const int* us, int nu, const int* them, int nt, float* accUs, float* accThem) const {
        Fwd f;
        const float y = forward(us, nu, them, nt, 0, f);
        std::copy(f.accUs, f.accUs + eval::HIDDEN, accUs);
        std::copy(f.accThem, f.accThem + eval::HIDDEN, accThem);
        return y;
    }

    void clip() {
        auto c = [](std::vector<float>& v) {
            for (float& w : v) w = std::min(WEIGHT_CLIP, std::max(-WEIGHT_CLIP, w));
        };
        c(ftW); c(ftB); c(outW); c(dW); c(dA);
    }

    // 양자화된 엔진 망으로 내보내기 (SCALE = 100: 출력 1.0 = 100cp)
    std::unique_ptr<eval::Network> quantize() const {
        using namespace eval;
        auto net = std::make_unique<Network>();
        auto q16 = [](double v) { return int16_t(std::lround(std::max(-32767.0, std::min(32767.0, v)))); };
        auto q32 = [](double v) { return int32_t(std::lround(std::max(-2.0e9, std::min(2.0e9, v)))); };
        for (size_t i = 0; i < ftW.size(); ++i) net->ftW[i] = q16(double(ftW[i]) * QA);
        for (int i = 0; i < HIDDEN; ++i) net->ftB[i] = q16(double(ftB[i]) * QA);
        net->hidden = hidden;
        net->nBuckets = nb;
        net->nDendrites = nd;
        for (int b = 0; b < nb; ++b) {
            for (int i = 0; i < 2 * HIDDEN; ++i) net->outW[size_t(b) * 2 * HIDDEN + i] = q16(double(outW[size_t(b) * 2 * HIDDEN + i]) * QB);
            net->outB[b] = q32(double(outB[b]) * QA * QB);
            for (int k = 0; k < nd; ++k) {
                const int idx = b * DN_MAX + k;
                for (int i = 0; i < 2 * HIDDEN; ++i) net->dW[size_t(idx) * 2 * HIDDEN + i] = q16(double(dW[size_t(idx) * 2 * HIDDEN + i]) * QB);
                net->dB[idx] = q32(double(dB[idx]) * QA * QB);
                net->dA[idx] = q16(double(dA[idx]) * QB);
            }
        }
        net->scale = EXPORT_SCALE;
        net->update_bounds();
        return net;
    }

    void write(util::BinWriter& w) const {
        w.u32(uint32_t(nb));
        w.u32(uint32_t(nd));
        w.f32_array(ftW.data(), ftW.size());
        w.f32_array(ftB.data(), ftB.size());
        w.f32_array(outW.data(), outW.size());
        w.f32_array(outB.data(), outB.size());
        w.f32_array(dW.data(), dW.size());
        w.f32_array(dB.data(), dB.size());
        w.f32_array(dA.data(), dA.size());
    }
    // hidden 은 체크포인트 v4 부터 (checkpoint.h 가 따로 읽고 쓴다)
    void read(util::BinReader& r) {
        nb = int(r.u32());
        nd = int(r.u32());
        r.f32_array(ftW.data(), ftW.size());
        r.f32_array(ftB.data(), ftB.size());
        r.f32_array(outW.data(), outW.size());
        r.f32_array(outB.data(), outB.size());
        r.f32_array(dW.data(), dW.size());
        r.f32_array(dB.data(), dB.size());
        r.f32_array(dA.data(), dA.size());
    }
    // 3.0 체크포인트 형식 (FT + 출력 1개). 확장 부분은 DENDRITE_SEED 로 초기화한다 (버킷 0 복사, 가지 a = 0)
    void read_legacy(util::BinReader& r) {
        r.f32_array(ftW.data(), ftW.size());
        r.f32_array(ftB.data(), ftB.size());
        r.f32_array(outW.data(), 2 * eval::HIDDEN);
        outB[0] = r.f32();
        util::Rng rng(DENDRITE_SEED);
        init_extension(rng);
        nb = 1;
        nd = 0;
    }

    // 양자화 망에서 되돌리기 (from <net> 으로 시작할 때). 정밀도는 양자화 단위로 제한된다.
    // 망의 버킷·가지 수가 학습 설정보다 적으면 확장 부분은 init_extension 규칙(버킷 0 복사, a = 0)으로 채운다.
    void from_network(const eval::Network& n) {
        using namespace eval;
        constexpr int H2 = 2 * HIDDEN;
        for (size_t i = 0; i < ftW.size(); ++i) ftW[i] = float(n.ftW[i]) / QA;
        for (int i = 0; i < HIDDEN; ++i) ftB[i] = float(n.ftB[i]) / QA;
        const double s = double(n.scale) / EXPORT_SCALE;  // 다른 SCALE 로 저장된 망도 출력 단위를 맞춘다
        for (int i = 0; i < H2; ++i) outW[i] = float(n.outW[i] * s / QB);
        outB[0] = float(n.outB[0] * s / (double(QA) * QB));
        util::Rng rng(DENDRITE_SEED);
        init_extension(rng);  // 버킷 0 을 모두에 복사, 가지 기본값
        for (int b = 1; b < n.nBuckets; ++b) {
            for (int i = 0; i < H2; ++i) outW[size_t(b) * H2 + i] = float(n.outW[size_t(b) * H2 + i] * s / QB);
            outB[b] = float(n.outB[b] * s / (double(QA) * QB));
        }
        for (int b = 0; b < n.nBuckets; ++b)
            for (int k = 0; k < n.nDendrites; ++k) {
                const int idx = b * DN_MAX + k;
                for (int i = 0; i < H2; ++i) dW[size_t(idx) * H2 + i] = float(n.dW[size_t(idx) * H2 + i]) / QB;
                dB[idx] = float(n.dB[idx] / (double(QA) * QB));
                dA[idx] = float(n.dA[idx] * s / QB);
            }
        // 망이 버킷 1개이고 학습이 버킷 여러 개면 버킷 0 을 나머지에 다시 복사 (init_extension 이 이미 처리)
        if (n.nBuckets == 1)
            for (int b = 1; b < OB_MAX; ++b) {
                std::copy(outW.begin(), outW.begin() + H2, outW.begin() + size_t(b) * H2);
                outB[b] = outB[0];
                for (int k = 0; k < n.nDendrites; ++k) {
                    const int s0 = k, sb = b * DN_MAX + k;
                    std::copy(dW.begin() + size_t(s0) * H2, dW.begin() + size_t(s0 + 1) * H2, dW.begin() + size_t(sb) * H2);
                    dB[sb] = dB[s0];
                    dA[sb] = dA[s0];
                }
            }
        nb = n.nBuckets;
        nd = n.nDendrites;
        hidden = n.hidden;
    }
};

// 기울기 버퍼. FT 는 크기가 크므로 이번 배치에서 건드린 행만 기록·초기화한다.
// 출력층은 이번 배치에서 쓴 버킷만 기록한다.
struct Grad {
    std::vector<float> ftW, ftB, outW, outB, dW, dB, dA;
    std::vector<uint8_t> touched;  // 행별
    std::vector<int> rows;         // 건드린 행 목록 (추가 순서)
    uint8_t usedBucket[OB_MAX] = {};

    Grad()
        : ftW(size_t(eval::INPUTS) * eval::HIDDEN), ftB(eval::HIDDEN), outW(size_t(OB_MAX) * 2 * eval::HIDDEN), outB(OB_MAX),
          dW(size_t(OB_MAX) * DN_MAX * 2 * eval::HIDDEN), dB(OB_MAX * DN_MAX), dA(OB_MAX * DN_MAX), touched(eval::INPUTS) {}

    void clear() {
        constexpr int H = eval::HIDDEN;
        for (int r : rows) {
            std::fill(ftW.begin() + size_t(r) * H, ftW.begin() + size_t(r + 1) * H, 0.0f);
            touched[r] = 0;
        }
        rows.clear();
        std::fill(ftB.begin(), ftB.end(), 0.0f);
        for (int b = 0; b < OB_MAX; ++b) {
            if (!usedBucket[b]) continue;
            std::fill(outW.begin() + size_t(b) * 2 * H, outW.begin() + size_t(b + 1) * 2 * H, 0.0f);
            outB[b] = 0;
            std::fill(dW.begin() + size_t(b) * DN_MAX * 2 * H, dW.begin() + size_t(b + 1) * DN_MAX * 2 * H, 0.0f);
            std::fill(dB.begin() + b * DN_MAX, dB.begin() + (b + 1) * DN_MAX, 0.0f);
            std::fill(dA.begin() + b * DN_MAX, dA.begin() + (b + 1) * DN_MAX, 0.0f);
            usedBucket[b] = 0;
        }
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
        for (int b = 0; b < OB_MAX; ++b) {
            if (!o.usedBucket[b]) continue;
            usedBucket[b] = 1;
            for (size_t i = size_t(b) * 2 * H; i < size_t(b + 1) * 2 * H; ++i) outW[i] += o.outW[i];
            outB[b] += o.outB[b];
            for (size_t i = size_t(b) * DN_MAX * 2 * H; i < size_t(b + 1) * DN_MAX * 2 * H; ++i) dW[i] += o.dW[i];
            for (int i = b * DN_MAX; i < (b + 1) * DN_MAX; ++i) {
                dB[i] += o.dB[i];
                dA[i] += o.dA[i];
            }
        }
    }
};

// 역전파 (잔차 학습).
//  - 본체(FT·출력층): dyBase = ∂L(yBase, 정답)/∂yBase. 본체는 가지가 없는 것처럼 원래 정답을 배운다.
//  - 수지상 가지: dyFull = ∂L(yBase + 가지, 정답)/∂y. 가지의 정답은 "정답 − 본체 출력"(본체가 틀린 만큼)이고,
//    가지의 기울기는 은닉층(FT)으로 흘려보내지 않는다(기울기 차단). 가지가 없으면 dyFull 은 쓰지 않는다.
inline void backward(const FloatNet& net, const int* us, int nu, const int* them, int nt, const Fwd& f, float dyBase,
                     float dyFull, Grad& g) {
    constexpr int HS = eval::HIDDEN;
    const int H = net.hidden;
    const int bk = f.bucket;
    const float dy = dyBase;
    const float* accUs = f.accUs;
    const float* accThem = f.accThem;
    const float* w = &net.outW[size_t(bk) * 2 * HS];
    float* gw = &g.outW[size_t(bk) * 2 * HS];
    g.usedBucket[bk] = 1;
    // 가지: dL/dz_k (본체 쪽으로는 흐르지 않음)
    float gz[DN_MAX] = {};
    for (int k = 0; k < net.nd; ++k) {
        const int idx = bk * DN_MAX + k;
        const float z = f.z[k];
        const float c = std::min(1.0f, std::max(0.0f, z));
        g.dA[idx] += dyFull * c * c;
        gz[k] = (z > 0.0f && z < 1.0f) ? dyFull * net.dA[idx] * 2.0f * z : 0.0f;
        g.dB[idx] += gz[k];
    }
    float dUs[HS], dThem[HS];
    for (int i = 0; i < H; ++i) {
        const float a = std::min(1.0f, std::max(0.0f, accUs[i]));
        const float b = std::min(1.0f, std::max(0.0f, accThem[i]));
        gw[i] += dy * a * a;  // 3.0 과 같은 연산 순서 (가지 끔일 때 비트 일치)
        gw[HS + i] += dy * b * b;
        const float dha = dy * w[i], dhb = dy * w[HS + i];
        if (net.nd) {
            const float ha = a * a, hb = b * b;
            for (int k = 0; k < net.nd; ++k) {
                if (gz[k] == 0.0f) continue;
                const size_t base = size_t(bk * DN_MAX + k) * 2 * HS;
                g.dW[base + i] += gz[k] * ha;
                g.dW[base + HS + i] += gz[k] * hb;
            }
        }
        dUs[i] = (accUs[i] > 0.0f && accUs[i] < 1.0f) ? dha * 2.0f * accUs[i] : 0.0f;
        dThem[i] = (accThem[i] > 0.0f && accThem[i] < 1.0f) ? dhb * 2.0f * accThem[i] : 0.0f;
        g.ftB[i] += dUs[i] + dThem[i];
    }
    g.outB[bk] += dy;
    for (int k = 0; k < nu; ++k) {
        float* r = g.row(us[k]);
        for (int i = 0; i < H; ++i) r[i] += dUs[i];
    }
    for (int k = 0; k < nt; ++k) {
        float* r = g.row(them[k]);
        for (int i = 0; i < H; ++i) r[i] += dThem[i];
    }
}

// 3.0 호환 역전파 (버킷 0, 가지 없음). accUs/accThem 은 forward(…, accUs, accThem) 가 남긴 값
inline void backward(const FloatNet& net, const int* us, int nu, const int* them, int nt, const float* accUs,
                     const float* accThem, float dy, Grad& g) {
    Fwd f;
    net.forward(us, nu, them, nt, 0, f);
    (void)accUs;
    (void)accThem;
    backward(net, us, nu, them, nt, f, dy, dy, g);
}

}  // namespace dolus::train
