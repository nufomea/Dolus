// ======================================================================
// Dolus 3.0 — src/train/trainer.h
// ======================================================================
// 책임: 배치 구성, 손실, 증강, 데이터 병렬 학습.
//
// 포함할 내용:
//   - class Trainer { FloatNet net; AdamW opt; train_batch(...); evaluate(...) ; permutation(n, seed, gen, epoch) }
//   - 증강: 좌우 미러(캐슬링 없는 샘플만, 선택). 색 반전은 구조상 항등이라 하지 않는다
//   - 차례 기준 타깃과 망 출력(차례 기준)으로 바로 손실 계산 (MSE/Huber/Sigmoid), 관점 변환 없음
//   - 고정 8조각 기울기 버퍼 → 조각 순서대로 합산 (쓰레드 수와 무관한 비트 일치)
//   - 에폭 루프·중단·체크포인트는 train_loop.h
//
// 사용처: train/checkpoint.h, train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <atomic>
#include <cmath>
#include <functional>
#include <thread>
#include <vector>

#include "float_net.h"
#include "optimizer.h"
#include "dataformat.h"
#include "targets.h"

namespace dolus::train {


inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline uint64_t mix_seed(uint64_t a, uint64_t b, uint64_t c = 0, uint64_t d = 0) {
    return mix64(mix64(mix64(mix64(a) ^ b) ^ c) ^ d);
}

// 손실과 dL/dy (단위 cp/100)
// 출력 버킷 (엔진 eval::bucket_of 와 같은 규칙: 기물 수 기준)
inline int sample_bucket(const PackedSample& s, int nb) { return eval::out_bucket(core::popcount(s.occupancy), nb); }

inline double loss_and_grad(LossKind k, float y, float t, float& dy) {
    const double e = double(y) - t;
    switch (k) {
    case LossKind::MSE:
        dy = float(2.0 * e);
        return e * e;
    case LossKind::HUBER:
        if (std::abs(e) <= 1.0) {
            dy = float(e);
            return 0.5 * e * e;
        }
        dy = e > 0 ? 1.0f : -1.0f;
        return std::abs(e) - 0.5;
    case LossKind::SIGMOID: {
        const double p = 1.0 / (1.0 + std::exp(-y / 4.0)), q = 1.0 / (1.0 + std::exp(-t / 4.0));
        dy = float(2.0 * (p - q) * p * (1.0 - p) / 4.0);
        return (p - q) * (p - q);
    }
    }
    dy = 0;
    return 0;
}

// 고정 개수 작업을 쓰레드 n 개로 나눠 실행 (작업 → 쓰레드 배정만 바뀌고 결과는 같다)
inline void parallel_for(int jobs, int threads, const std::function<void(int)>& fn) {
    threads = std::max(1, std::min(threads, jobs));
    if (threads == 1) {
        for (int j = 0; j < jobs; ++j) fn(j);
        return;
    }
    std::atomic<int> next{0};
    auto run = [&]() {
        for (int j; (j = next.fetch_add(1)) < jobs;) fn(j);
    };
    std::vector<std::thread> ts;
    for (int i = 1; i < threads; ++i) ts.emplace_back(run);
    run();
    for (auto& t : ts) t.join();
}

struct EvalStats {
    double loss = 0;    // 평균 손실
    double mae_hce = 0;  // |망 출력(cp) − HCE(cp)| 평균
    int64_t n = 0;
};

// 데이터 병렬 학습기. 배치를 SHARDS 개 고정 조각으로 나눠 조각별 기울기를 만든 뒤 조각 순서대로 더한다.
// 그래서 결과가 쓰레드 수와 무관하게 비트 단위로 같다(재개 시 쓰레드 수를 바꿔도 같음).
class Trainer {
public:
    static constexpr int SHARDS = 8;

    FloatNet net;
    AdamW opt;

    Trainer() : shard_(SHARDS), shardLoss_(SHARDS) {}

    void init(uint64_t seed) {
        util::Rng rng(mix_seed(seed, 0xF10A7));
        net.init(rng);
        opt.reset();
    }

    // 에폭의 샘플 순서 (gen, epoch 로 결정)
    static std::vector<uint32_t> permutation(size_t n, uint64_t seed, int gen, int epoch) {
        std::vector<uint32_t> p(n);
        for (size_t i = 0; i < n; ++i) p[i] = uint32_t(i);
        util::Rng rng(mix_seed(seed, 0x5EED, uint64_t(gen), uint64_t(epoch)));
        for (size_t i = n; i > 1; --i) std::swap(p[i - 1], p[rng.uniform(i)]);
        return p;
    }

    // 한 배치 학습: perm[begin, end) 의 샘플. 반환: 손실 합
    double train_batch(const TrainConfig& cfg, const std::vector<PackedSample>& data, const std::vector<uint32_t>& perm,
                       size_t begin, size_t end, int gen, int epoch, double lr, int threads) {
        const size_t len = end - begin;
        const float inv = 1.0f / float(len);
        parallel_for(SHARDS, threads, [&](int k) {
            Grad& g = shard_[k];
            g.clear();
            double lsum = 0;
            const size_t a = begin + len * size_t(k) / SHARDS, b = begin + len * size_t(k + 1) / SHARDS;
            int us[eval::MAX_ACTIVE], them[eval::MAX_ACTIVE];
            Fwd f;
            for (size_t i = a; i < b; ++i) {
                const PackedSample& s = data[perm[i]];
                const bool mirror = cfg.mirror_aug && s.castling() == 0
                                 && (mix_seed(cfg.seed, uint64_t(gen), uint64_t(epoch), i) & 1);
                int nu, nt;
                sample_features(s, mirror, us, nu, them, nt);
                const float y = net.forward(us, nu, them, nt, sample_bucket(s, net.nb), f);
                const float t = compute_target(s, cfg, gen);
                float dy, dyBase;
                lsum += loss_and_grad(cfg.loss, y, t, dy);  // 보고하는 손실은 최종 출력(본체 + 가지) 기준
                if (net.nd) loss_and_grad(cfg.loss, f.yBase, t, dyBase);  // 본체는 가지 없이 원래 정답을 배운다
                else dyBase = dy;
                backward(net, us, nu, them, nt, f, dyBase * inv, dy * inv, g);
            }
            shardLoss_[k] = lsum;
        });
        total_.clear();
        double loss = 0;
        for (int k = 0; k < SHARDS; ++k) {
            total_.add(shard_[k]);
            loss += shardLoss_[k];
        }
        opt.beta1 = cfg.beta1;
        opt.beta2 = cfg.beta2;
        opt.wd = cfg.wd;
        opt.step(net, total_, lr);
        return loss;
    }

    // 검증: 평균 손실, 망 출력과 HCE 의 평균 절대 차(cp)
    EvalStats evaluate(const TrainConfig& cfg, const std::vector<PackedSample>& data, int gen, int threads) const {
        EvalStats st;
        if (data.empty()) return st;
        std::vector<double> l(SHARDS), m(SHARDS);
        std::vector<int64_t> nh(SHARDS);
        parallel_for(SHARDS, threads, [&](int k) {
            const size_t a = data.size() * size_t(k) / SHARDS, b = data.size() * size_t(k + 1) / SHARDS;
            int us[eval::MAX_ACTIVE], them[eval::MAX_ACTIVE];
            Fwd f;
            for (size_t i = a; i < b; ++i) {
                const PackedSample& s = data[i];
                int nu, nt;
                sample_features(s, false, us, nu, them, nt);
                const float y = net.forward(us, nu, them, nt, sample_bucket(s, net.nb), f);
                float dy;
                l[k] += loss_and_grad(cfg.loss, y, compute_target(s, cfg, gen), dy);
                if (s.has_hce()) {
                    m[k] += std::abs(100.0 * y - s.hce);
                    ++nh[k];
                }
            }
        });
        int64_t hn = 0;
        for (int k = 0; k < SHARDS; ++k) {
            st.loss += l[k];
            st.mae_hce += m[k];
            hn += nh[k];
        }
        st.n = int64_t(data.size());
        st.loss /= double(st.n);
        st.mae_hce = hn ? st.mae_hce / double(hn) : 0.0;
        return st;
    }

private:
    std::vector<Grad> shard_;
    std::vector<double> shardLoss_;
    Grad total_;
};

}  // namespace dolus::train
