// ======================================================================
// Dolus 3.0 — src/train/optimizer.h
// ======================================================================
// 책임: AdamW와 학습률 스케줄.
//
// 포함할 내용:
//   - class AdamW { m, v, t; step(FloatNet&, Grad&, lr) (FT 는 건드린 행만: LazyAdam, 가중치 클리핑 포함); 직렬화 }
//   - 학습률 스케줄은 세대 단위 스텝 감쇠 (TrainConfig::lr_at_gen)
//
// 사용처: train/trainer.h, train/checkpoint.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "float_net.h"

namespace dolus::train {


// AdamW. FT 가중치는 그 배치에서 기울기가 있는 행만 갱신하는 희소 지연 방식(LazyAdam):
// 건드리지 않은 행은 m·v 도, 가중치 감쇠도 진행하지 않는다. 편향 보정은 전체 스텝 수로 한다.
class AdamW {
public:
    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = 1e-5;
    uint64_t t = 0;  // 스텝 수

    AdamW() : m_(FloatNet::param_count(), 0.0f), v_(FloatNet::param_count(), 0.0f) {}

    void reset() {
        std::fill(m_.begin(), m_.end(), 0.0f);
        std::fill(v_.begin(), v_.end(), 0.0f);
        t = 0;
    }

    // grad 는 배치 평균 기울기
    void step(FloatNet& net, const Grad& g, double lr) {
        ++t;
        const double bc1 = 1.0 - std::pow(beta1, double(t)), bc2 = 1.0 - std::pow(beta2, double(t));
        constexpr int H = eval::HIDDEN;
        const size_t ftN = net.ftW.size();
        // FT: 건드린 행만 (행 번호 오름차순으로 처리해 순서 무관하게 결정적)
        std::vector<int> rows = g.rows;
        std::sort(rows.begin(), rows.end());
        for (int r : rows)
            for (int i = 0; i < H; ++i) {
                const size_t k = size_t(r) * H + i;
                upd(net.ftW[k], g.ftW[k], k, lr, bc1, bc2);
            }
        for (int i = 0; i < H; ++i) upd(net.ftB[i], g.ftB[i], ftN + i, lr, bc1, bc2);
        for (int i = 0; i < 2 * H; ++i) upd(net.outW[i], g.outW[i], ftN + H + i, lr, bc1, bc2);
        upd(net.outB, g.outB, ftN + 3 * H, lr, bc1, bc2, false);
    }

    void write(util::BinWriter& w) const {
        w.u64(t);
        w.f32_array(m_.data(), m_.size());
        w.f32_array(v_.data(), v_.size());
    }
    void read(util::BinReader& r) {
        t = r.u64();
        r.f32_array(m_.data(), m_.size());
        r.f32_array(v_.data(), v_.size());
    }

private:
    void upd(float& w, float g, size_t k, double lr, double bc1, double bc2, bool decay = true) {
        float& m = m_[k];
        float& v = v_[k];
        m = float(beta1 * m + (1.0 - beta1) * g);
        v = float(beta2 * v + (1.0 - beta2) * double(g) * g);
        const double mh = m / bc1, vh = v / bc2;
        double nw = w - lr * (mh / (std::sqrt(vh) + eps) + (decay ? wd * w : 0.0));
        if (nw > WEIGHT_CLIP) nw = WEIGHT_CLIP;
        if (nw < -WEIGHT_CLIP) nw = -WEIGHT_CLIP;
        w = float(nw);
    }
    std::vector<float> m_, v_;
};

}  // namespace dolus::train
