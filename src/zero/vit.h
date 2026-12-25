// ======================================================================
// Dolus 4 (예비) — src/zero/vit.h
// ======================================================================
// 책임: 승·무·패 및 조건부 진척도 ViT 의 순전파·역전파·저장 (외부 라이브러리 없음, float32).
//
// 구조 (docs/DOLUS4.md §3):
//   토큰 하나의 입력 = 편향 + Σ 배율[정보] · 임베딩[정보][특징]     (배율은 해석용, 평소 1)
//   [CLS] + 정보별·기물별·칸별 토큰 + 학습 가능한 레지스터 → L × { x += 어텐션(LN x), x += MLP(LN x) (ReLU) } → LN → CLS
//   CLS 에서 승·무·패 확률(softmax)와 각 결과의 조건부 진척도(sigmoid)를 출력한다. 모두 차례인 쪽 기준이다.
//   효용 = P(승)·t승 − P(패)·t패 는 빠른 승리와 늦은 패배에 유리한 수 선택용 척도이다.
//
// 포함할 내용:
//   - gemm(R, K, M, A, lda, B, ldb, C, ldc) : C += A·B (벡터 확장, AVX2/NEON 공통)
//   - struct NetConfig, class Net (매개변수 한 줄 배열), class Pass (배치 forward/backward 작업 공간)
// 구현 규칙: 헤더 구현, namespace dolus::zero, 상대 경로 include.
// ======================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "features.h"
#include "../util/fileio.h"
#include "../util/rng.h"

namespace dolus::zero {

typedef float V8 __attribute__((vector_size(32), aligned(4), may_alias));  // 어느 주소든 읽을 수 있는 float 8개

// ---------------------------------------------------------------- 행렬 곱 C += A·B  (A: R×K, B: K×M, C: R×M)
namespace detail {
template <int MR>
inline void kernel(int K, const float* a, int lda, const float* bp, float* c, int ldc) {
    V8 s0[MR] = {}, s1[MR] = {};
    for (int k = 0; k < K; ++k, bp += 16) {
        const V8 b0 = *reinterpret_cast<const V8*>(bp), b1 = *reinterpret_cast<const V8*>(bp + 8);
        for (int r = 0; r < MR; ++r) {
            const float x = a[r * lda + k];
            s0[r] += x * b0;
            s1[r] += x * b1;
        }
    }
    for (int r = 0; r < MR; ++r) {
        *reinterpret_cast<V8*>(c + r * ldc) += s0[r];
        *reinterpret_cast<V8*>(c + r * ldc + 8) += s1[r];
    }
}
inline void kernel_n(int mr, int K, const float* a, int lda, const float* bp, float* c, int ldc) {
    switch (mr) {
    case 6: kernel<6>(K, a, lda, bp, c, ldc); break;
    case 5: kernel<5>(K, a, lda, bp, c, ldc); break;
    case 4: kernel<4>(K, a, lda, bp, c, ldc); break;
    case 3: kernel<3>(K, a, lda, bp, c, ldc); break;
    case 2: kernel<2>(K, a, lda, bp, c, ldc); break;
    default: kernel<1>(K, a, lda, bp, c, ldc);
    }
}
}  // namespace detail

inline void gemm(int R, int K, int M, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    static thread_local std::vector<float> pack;
    if (pack.size() < size_t(K) * 16) pack.resize(size_t(K) * 16);
    for (int j = 0; j < M; j += 16) {
        const int w = std::min(16, M - j);
        for (int k = 0; k < K; ++k) {
            float* p = &pack[size_t(k) * 16];
            for (int x = 0; x < w; ++x) p[x] = B[size_t(k) * ldb + j + x];
            for (int x = w; x < 16; ++x) p[x] = 0;
        }
        for (int i = 0; i < R; i += 6) {
            const int mr = std::min(6, R - i);
            const float* a = A + size_t(i) * lda;
            float* c = C + size_t(i) * ldc + j;
            if (w == 16) detail::kernel_n(mr, K, a, lda, pack.data(), c, ldc);
            else {
                float tmp[6 * 16] = {};
                detail::kernel_n(mr, K, a, lda, pack.data(), tmp, 16);
                for (int r = 0; r < mr; ++r)
                    for (int x = 0; x < w; ++x) c[size_t(r) * ldc + x] += tmp[r * 16 + x];
            }
        }
    }
}

inline void transpose(int R, int M, const float* A, int lda, float* T) {  // T: M×R
    for (int i = 0; i < R; i += 16)
        for (int j = 0; j < M; ++j)
            for (int x = i; x < std::min(R, i + 16); ++x) T[size_t(j) * R + x] = A[size_t(x) * lda + j];
}

inline float fast_exp(float x) {  // 상대 오차 약 1e-7·수 배, 자동 벡터화 가능
    x = x < -87.0f ? -87.0f : x > 88.0f ? 88.0f : x;
    const float t = x * 1.44269504f;
    const int n = int(t + (t < 0 ? -0.5f : 0.5f));
    const float r = (x - float(n) * 0.693359375f) + float(n) * 2.12194440e-4f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f + r * (0.0083333333f + r * 0.0013888889f)))));
    const int32_t bits = (n + 127) << 23;
    float s;
    std::memcpy(&s, &bits, 4);
    return p * s;
}

// ---------------------------------------------------------------- 망
enum WDLClass { WDL_WIN = 0, WDL_DRAW = 1, WDL_LOSS = 2, WDL_NB = 3 };

struct NetConfig {
    int d = 128, layers = 4, heads = 4, mlp = 256;
    uint32_t tokens = (1u << TOKEN_NB) - 1;  // 켜진 정보 비트
    int kind = TK_INFO;                      // 토큰화 방식
    int registers = 4;                      // 위치 정보가 없는 학습 가능 토큰 수
    bool operator==(const NetConfig& o) const {
        return d == o.d && layers == o.layers && heads == o.heads && mlp == o.mlp && tokens == o.tokens && kind == o.kind
            && registers == o.registers;
    }
    bool valid() const {
        return d >= 16 && d <= 1024 && layers >= 1 && layers <= 24 && heads >= 1 && d % heads == 0 && mlp >= 16 && mlp <= 4096
            && tokens && tokens < (1u << TOKEN_NB) && kind >= 0 && kind < TOKEN_KIND_NB && registers >= 0 && registers <= 32;
    }
};

class Net {
public:
    NetConfig cfg;
    std::vector<float> w;

    // 매개변수 위치
    size_t emb[TOKEN_NB] = {}, tokBias = 0, finLN = 0;
    size_t registerW = 0, wdlW = 0, wdlB = 0, progressW = 0, progressB = 0;
    struct Layer {
        size_t ln1, qkv, qkvB, out, outB, ln2, w1, b1, w2, b2;  // ln: 이득 d, 편향 d
    };
    std::vector<Layer> layer;

    explicit Net(const NetConfig& c = NetConfig()) : cfg(c) {
        size_t n = 0;
        auto take = [&n](size_t k) {
            const size_t o = n;
            n += k;
            return o;
        };
        const size_t d = size_t(c.d), m = size_t(c.mlp);
        for (int t = 0; t < TOKEN_NB; ++t) emb[t] = take(size_t(info_rows(c.kind, t)) * d);
        tokBias = take(size_t(slot_biases(c.kind)) * d);  // [0] = CLS (features.h slot_biases)
        for (int l = 0; l < c.layers; ++l)
            layer.push_back({take(2 * d), take(3 * d * d), take(3 * d), take(d * d), take(d), take(2 * d), take(d * m), take(m), take(m * d), take(d)});
        finLN = take(2 * d);
        registerW = take(size_t(c.registers) * d);
        wdlW = take(size_t(WDL_NB) * d);  // 클래스별 d 개
        wdlB = take(WDL_NB);
        progressW = take(size_t(WDL_NB) * d);
        progressB = take(WDL_NB);
        w.assign(n, 0.0f);
    }

    void init(uint64_t seed) {
        util::Rng rng(seed);
        auto fill = [&](size_t o, size_t n, double std) {
            for (size_t i = 0; i < n; ++i) {
                const double u = std::max(1e-12, rng.real01()), v = rng.real01();
                w[o + i] = float(std * std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v));
            }
        };
        const size_t d = size_t(cfg.d), m = size_t(cfg.mlp);
        std::fill(w.begin(), w.end(), 0.0f);
        for (int t = 0; t < TOKEN_NB; ++t) fill(emb[t], size_t(info_rows(cfg.kind, t)) * d, 0.05);
        fill(tokBias, size_t(slot_biases(cfg.kind)) * d, 0.1);
        const double res = 1.0 / std::sqrt(2.0 * cfg.layers);  // 잔차 출력은 층 수만큼 작게
        for (const Layer& l : layer) {
            std::fill_n(w.begin() + long(l.ln1), d, 1.0f);
            std::fill_n(w.begin() + long(l.ln2), d, 1.0f);
            fill(l.qkv, 3 * d * d, 1.0 / std::sqrt(double(d)));
            fill(l.out, d * d, res / std::sqrt(double(d)));
            fill(l.w1, d * m, std::sqrt(2.0 / double(d)));
            fill(l.w2, m * d, res / std::sqrt(double(m)));
        }
        std::fill_n(w.begin() + long(finLN), d, 1.0f);
        fill(registerW, size_t(cfg.registers) * d, 0.1);
        fill(wdlW, size_t(WDL_NB) * d, 0.01);
        fill(progressW, size_t(WDL_NB) * d, 0.01);
    }

    // ---- 파일: "D4ZN" | 버전 | 구조 | 매개변수 | crc32
    void write(util::BinWriter& b) const {
        b.bytes("D4ZN", 4);
        b.u32(4);  // WDL·조건부 진척도, 이전 할인 가치 망과 호환되지 않는다.
        b.u32(uint32_t(cfg.d));
        b.u32(uint32_t(cfg.layers));
        b.u32(uint32_t(cfg.heads));
        b.u32(uint32_t(cfg.mlp));
        b.u32(cfg.tokens);
        b.u32(uint32_t(cfg.kind));
        b.u32(uint32_t(cfg.registers));
        b.u64(w.size());
        b.f32_array(w.data(), w.size());
    }
    static std::shared_ptr<Net> read(util::BinReader& r, std::string* err = nullptr) {
        auto fail = [&](const char* m) {
            if (err) *err = m;
            return nullptr;
        };
        char magic[4] = {};
        r.bytes(magic, 4);
        const uint32_t ver = r.u32();
        if (!r.ok() || std::memcmp(magic, "D4ZN", 4)) return fail("Dolus 4 망 파일이 아닙니다");
        if (ver != 4) return fail("망 버전이 다릅니다 (WDL·진척도 v4 필요). 새 실행을 만드세요");
        NetConfig c;
        c.d = int(r.u32());
        c.layers = int(r.u32());
        c.heads = int(r.u32());
        c.mlp = int(r.u32());
        c.tokens = r.u32();
        c.kind = int(r.u32());
        c.registers = int(r.u32());
        const uint64_t n = r.u64();
        if (!r.ok() || !c.valid()) return fail("망 구조 값이 잘못되었습니다");
        auto net = std::make_shared<Net>(c);
        if (net->w.size() != n) return fail("매개변수 수가 다릅니다");
        r.f32_array(net->w.data(), net->w.size());
        if (!r.ok()) return fail("파일이 잘렸습니다");
        return net;
    }
    bool save(const std::string& path) const {
        util::BinWriter b;
        write(b);
        b.u32(util::crc32(b.data()));
        return util::atomic_save(path, b.data(), false);
    }
    static std::shared_ptr<Net> load(const std::string& path, std::string* err = nullptr) {
        std::vector<uint8_t> v;
        if (!util::read_file(path, v) || v.size() < 8) {
            if (err) *err = "파일을 읽을 수 없습니다";
            return nullptr;
        }
        util::BinReader tail(v.data() + v.size() - 4, 4);
        if (tail.u32() != util::crc32(v.data(), v.size() - 4)) {
            if (err) *err = "파일이 손상되었습니다 (crc)";
            return nullptr;
        }
        util::BinReader r(v);
        return read(r, err);
    }
};

// ---------------------------------------------------------------- 배치 순전파·역전파 (쓰레드마다 하나)
class Pass {
public:
    // scale: 포지션마다 TOKEN_NB 개의 정보별 배율 (null = 모두 1). slotOff[b]: 특징을 지울 슬롯 (−1 = 없음). out[i] = P(승)·t승 − P(패)·t패
    // wdlOut, progressOut: 포지션마다 W,D,L 확률·조건부 진척도 세 개씩 (각각 선택 사항).
    // 포지션마다 토큰 수가 달라도 채움 없이 이어 붙인다: b 번째 포지션의 행 = [off_[b], off_[b + 1])
    void forward(const Net& net, const Features* const* f, int B, float* out, const float* scale = nullptr, const int* slotOff = nullptr, float* wdlOut = nullptr, float* progressOut = nullptr) {
        const int d = net.cfg.d, L = net.cfg.layers, H = net.cfg.heads, m = net.cfg.mlp, dh = d / H;
        const float* w = net.w.data();
        off_.assign(1, 0);
        offA_.assign(1, 0);
        int NM = 0;
        for (int b = 0; b < B; ++b) {
            const int n = f[b]->slots + 1 + net.cfg.registers;
            off_.push_back(off_.back() + size_t(n));
            offA_.push_back(offA_.back() + size_t(n) * n);
            NM = std::max(NM, n);
        }
        B_ = B;
        const int R = int(off_.back());
        const size_t AN = offA_.back() * H;
        const size_t RD = size_t(R) * d;
        fit(x_, RD);
        fit(xf_, size_t(B) * d);
        c_.resize(size_t(L));
        for (Cache& c : c_) {
            fit(c.n1, RD);
            fit(c.is1, size_t(R));
            fit(c.qkv, 3 * RD);
            fit(c.att, AN);
            fit(c.z, RD);
            fit(c.n2, RD);
            fit(c.is2, size_t(R));
            fit(c.h, size_t(R) * m);
        }
        // 임베딩
        for (int b = 0; b < B; ++b) {
            const Features& F = *f[b];
            float* x = &x_[off_[size_t(b)] * d];
            std::memcpy(x, w + net.tokBias, size_t(d) * 4);
            for (int i = 0; i < F.slots; ++i) {
                float* r = x + size_t(i + 1) * d;
                std::memcpy(r, w + net.tokBias + size_t(F.bias[i]) * d, size_t(d) * 4);
                if (slotOff && slotOff[b] == i) continue;
                for (int k = F.start[i]; k < F.start[i + 1]; ++k) {
                    const int t = F.info[k];
                    const float s = scale ? scale[size_t(b) * TOKEN_NB + t] : 1.0f;
                    axpy(d, s * F.value(k), w + net.emb[t] + size_t(F.idx[k]) * d, r);
                }
            }
            // 보드 슬롯 번호를 바꾸지 않도록 레지스터는 맨 뒤에 놓는다.
            for (int i = 0; i < net.cfg.registers; ++i)
                std::memcpy(x + size_t(F.slots + 1 + i) * d, w + net.registerW + size_t(i) * d, size_t(d) * 4);
        }
        const float ds = 1.0f / std::sqrt(float(dh));
        fit(kt_, size_t(dh) * NM);
        for (int l = 0; l < L; ++l) {
            const Net::Layer& p = net.layer[size_t(l)];
            Cache& c = c_[size_t(l)];
            norm(R, d, x_.data(), w + p.ln1, c.n1.data(), c.is1.data());
            rows(R, 3 * d, w + p.qkvB, c.qkv.data());
            gemm(R, d, 3 * d, c.n1.data(), d, w + p.qkv, 3 * d, c.qkv.data(), 3 * d);
            std::fill_n(c.z.begin(), RD, 0.0f);
            std::fill_n(c.att.begin(), AN, 0.0f);
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < H; ++h) {
                    const int N = rows_of(b);
                    const float* q = &c.qkv[off_[size_t(b)] * 3 * d + size_t(h) * dh];
                    float* a = &c.att[offA_[size_t(b)] * H + size_t(h) * N * N];
                    transpose(N, dh, q + d, 3 * d, kt_.data());
                    gemm(N, dh, N, q, 3 * d, kt_.data(), N, a, N);
                    for (int i = 0; i < N; ++i) softmax(N, ds, a + size_t(i) * N);
                    gemm(N, N, dh, a, N, q + 2 * d, 3 * d, &c.z[off_[size_t(b)] * d + size_t(h) * dh], d);
                }
            add_rows(R, d, w + p.outB, x_.data());
            gemm(R, d, d, c.z.data(), d, w + p.out, d, x_.data(), d);

            norm(R, d, x_.data(), w + p.ln2, c.n2.data(), c.is2.data());
            rows(R, m, w + p.b1, c.h.data());
            gemm(R, d, m, c.n2.data(), d, w + p.w1, m, c.h.data(), m);
            for (size_t i = 0; i < size_t(R) * m; ++i) c.h[i] = c.h[i] > 0 ? c.h[i] : 0.0f;
            add_rows(R, d, w + p.b2, x_.data());
            gemm(R, m, d, c.h.data(), m, w + p.w2, d, x_.data(), d);
        }
        fit(cls_, size_t(B) * d);
        fit(isf_, size_t(B));
        out_.resize(size_t(B));
        wdl_.resize(size_t(B) * WDL_NB);
        wdlLog_.resize(wdl_.size());
        progress_.resize(wdl_.size());
        for (int b = 0; b < B; ++b) std::memcpy(&cls_[size_t(b) * d], &x_[off_[size_t(b)] * d], size_t(d) * 4);
        norm(B, d, cls_.data(), w + net.finLN, xf_.data(), isf_.data());
        for (int b = 0; b < B; ++b) {
            float logits[WDL_NB];
            for (int k = 0; k < WDL_NB; ++k) {
                logits[k] = w[net.wdlB + k];
                float z = w[net.progressB + k];
                for (int i = 0; i < d; ++i) {
                    const float x = xf_[size_t(b) * d + i];
                    logits[k] += x * w[net.wdlW + size_t(k) * d + i];
                    z += x * w[net.progressW + size_t(k) * d + i];
                }
                // 진척도는 결과별 조건부 sigmoid. 큰 음수 로짓에서 exp(-z) 넘침을 피한다.
                const double e = std::exp(-std::abs(double(z)));
                const size_t j = size_t(b) * WDL_NB + k;
                progress_[j] = float(z >= 0 ? 1 / (1 + e) : e / (1 + e));
                if (progressOut) progressOut[j] = progress_[j];
            }
            const float mx = *std::max_element(logits, logits + WDL_NB);
            // log-softmax 를 함께 계산해 CE 에서 log(0) 을 피한다.
            double sum = 0;
            for (float q : logits) sum += std::exp(double(q) - mx);
            const double logSum = std::log(sum);
            for (int k = 0; k < WDL_NB; ++k) {
                const size_t j = size_t(b) * WDL_NB + k;
                const double logp = double(logits[k]) - mx - logSum;
                wdlLog_[j] = float(logp);
                wdl_[j] = float(std::exp(logp));
                if (wdlOut) wdlOut[j] = wdl_[j];
            }
            const size_t o = size_t(b) * WDL_NB;
            out_[size_t(b)] = wdl_[o + WDL_WIN] * progress_[o + WDL_WIN] - wdl_[o + WDL_LOSS] * progress_[o + WDL_LOSS];
            if (out) out[b] = out_[size_t(b)];
        }
    }

    // 직전 forward 의 WDL / 조건부 진척도 결과.
    const float* wdl_prob(int b) const { return &wdl_[size_t(b) * WDL_NB]; }
    const float* progress_prob(int b) const { return &progress_[size_t(b) * WDL_NB]; }
    float wdl_nll(int b, int label) const { return -wdlLog_[size_t(b) * WDL_NB + label]; }

    // 직전 forward 의 역전파. dOut[b] = ∂손실/∂v_b, dWdlLogits[b*3+k] = ∂손실/∂logit_bk
    // (교차 엔트로피라면 확률 − 정답), dProgress[b*3+k] = ∂손실/∂t_bk (sigmoid 이후).
    // nullptr 은 해당 손실을 쓰지 않는다는 뜻. grad(매개변수 크기)에 더한다.
    // 끝난 뒤 input_grad(b, 슬롯) 으로 ∂손실/∂(토큰 입력 행) 을 볼 수 있다 (해석용)
    void backward(const Net& net, const Features* const* f, const float* dOut, float* grad, const float* dWdlLogits = nullptr, const float* dProgress = nullptr) {
        const int d = net.cfg.d, H = net.cfg.heads, m = net.cfg.mlp, dh = d / H, B = B_, R = int(off_.back());
        int NM = 0;
        for (int b = 0; b < B; ++b) NM = std::max(NM, rows_of(b));
        const size_t RD = size_t(R) * d;
        const float* w = net.w.data();
        fit(g_, RD);
        std::fill_n(g_.begin(), RD, 0.0f);
        fit(t1_, size_t(R) * std::max(3 * d, m));
        fit(t2_, size_t(R) * std::max(3 * d, m));
        fit(wt_, std::max(size_t(d) * std::max(3 * d, m), size_t(NM) * NM));
        fit(xt_, size_t(R) * std::max(d, m));
        // 머리
        fit(gc_, size_t(B) * d);
        for (int b = 0; b < B; ++b) {
            float* gc = &gc_[size_t(b) * d];
            std::fill_n(gc, d, 0.0f);
            const size_t j = size_t(b) * WDL_NB;
            const float dv = dOut ? dOut[b] : 0;
            for (int k = 0; k < WDL_NB; ++k) {
                const float t = progress_[j + k], pk = wdl_[j + k];
                const float sign = k == WDL_WIN ? 1.f : k == WDL_LOSS ? -1.f : 0.f;
                // 효용 v=Σ_k p_k·sign_k·t_k 의 softmax 로짓 편미분은 p_k·(sign_k·t_k−v).
                float dl = dv * pk * (sign * t - out_[size_t(b)]);
                if (dWdlLogits) dl += dWdlLogits[j + k];
                float dt = dv * pk * sign;
                if (dProgress) dt += dProgress[j + k];
                const float dz = dt * t * (1 - t);
                const size_t ow = net.wdlW + size_t(k) * d, ot = net.progressW + size_t(k) * d;
                grad[net.wdlB + k] += dl;
                grad[net.progressB + k] += dz;
                axpy(d, dl, &xf_[size_t(b) * d], grad + ow);
                axpy(d, dz, &xf_[size_t(b) * d], grad + ot);
                axpy(d, dl, w + ow, gc);
                axpy(d, dz, w + ot, gc);
            }
        }
        fit(gc2_, size_t(B) * d);
        std::fill_n(gc2_.begin(), size_t(B) * d, 0.0f);
        norm_back(B, d, xf_.data(), isf_.data(), w + net.finLN, grad + net.finLN, gc_.data(), gc2_.data());
        for (int b = 0; b < B; ++b) std::memcpy(&g_[off_[size_t(b)] * d], &gc2_[size_t(b) * d], size_t(d) * 4);

        fit(kt_, size_t(dh) * NM);
        std::vector<float>& da = da_;
        fit(da, size_t(NM) * NM);
        for (int l = net.cfg.layers - 1; l >= 0; --l) {
            const Net::Layer& p = net.layer[size_t(l)];
            Cache& c = c_[size_t(l)];
            // MLP: x += relu(n2·W1 + b1)·W2 + b2
            linear_back(R, m, d, c.h.data(), w + p.w2, grad + p.w2, grad + p.b2, g_.data(), t1_.data());
            for (size_t i = 0; i < size_t(R) * m; ++i) t1_[i] = c.h[i] > 0 ? t1_[i] : 0.0f;
            linear_back(R, d, m, c.n2.data(), w + p.w1, grad + p.w1, grad + p.b1, t1_.data(), t2_.data());
            norm_back(R, d, c.n2.data(), c.is2.data(), w + p.ln2, grad + p.ln2, t2_.data(), g_.data());
            // 어텐션
            linear_back(R, d, d, c.z.data(), w + p.out, grad + p.out, grad + p.outB, g_.data(), t1_.data());  // t1 = dz
            std::fill_n(t2_.begin(), 3 * RD, 0.0f);  // d(qkv)
            const float ds = 1.0f / std::sqrt(float(dh));
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < H; ++h) {
                    const int N = rows_of(b);
                    const float* q = &c.qkv[off_[size_t(b)] * 3 * d + size_t(h) * dh];
                    const float* a = &c.att[offA_[size_t(b)] * H + size_t(h) * N * N];
                    const float* dz = &t1_[off_[size_t(b)] * d + size_t(h) * dh];
                    float* dq = &t2_[off_[size_t(b)] * 3 * d + size_t(h) * dh];
                    // dV = Aᵀ·dz
                    transpose(N, N, a, N, wt_.data());
                    gemm(N, N, dh, wt_.data(), N, dz, d, dq + 2 * d, 3 * d);
                    // dA = dz·Vᵀ → softmax 역전파
                    transpose(N, dh, q + 2 * d, 3 * d, kt_.data());
                    std::fill_n(da.begin(), size_t(N) * N, 0.0f);
                    gemm(N, dh, N, dz, d, kt_.data(), N, da.data(), N);
                    for (int i = 0; i < N; ++i) {
                        float* r = &da[size_t(i) * N];
                        const float* ar = a + size_t(i) * N;
                        float s = 0;
                        for (int j = 0; j < N; ++j) s += r[j] * ar[j];
                        for (int j = 0; j < N; ++j) r[j] = ds * ar[j] * (r[j] - s);
                    }
                    // dQ = dS·K, dK = dSᵀ·Q
                    gemm(N, N, dh, da.data(), N, q + d, 3 * d, dq, 3 * d);
                    transpose(N, N, da.data(), N, wt_.data());
                    gemm(N, N, dh, wt_.data(), N, q, 3 * d, dq + d, 3 * d);
                }
            linear_back(R, d, 3 * d, c.n1.data(), w + p.qkv, grad + p.qkv, grad + p.qkvB, t2_.data(), t1_.data());
            norm_back(R, d, c.n1.data(), c.is1.data(), w + p.ln1, grad + p.ln1, t1_.data(), g_.data());
        }
        for (int b = 0; b < B; ++b) {
            const Features& F = *f[b];
            axpy(d, 1.0f, &g_[off_[size_t(b)] * d], grad + net.tokBias);
            for (int i = 0; i < F.slots; ++i) {
                const float* r = &g_[(off_[size_t(b)] + size_t(i + 1)) * d];
                axpy(d, 1.0f, r, grad + net.tokBias + size_t(F.bias[i]) * d);
                for (int k = F.start[i]; k < F.start[i + 1]; ++k)
                    axpy(d, F.value(k), r, grad + net.emb[F.info[k]] + size_t(F.idx[k]) * d);
            }
            for (int i = 0; i < net.cfg.registers; ++i)
                axpy(d, 1.0f, &g_[(off_[size_t(b)] + size_t(F.slots + 1 + i)) * d], grad + net.registerW + size_t(i) * d);
        }
    }
    // 직전 backward 의 b 번째 포지션, 슬롯 i 입력에 대한 기울기 (d 개)
    const float* input_grad(const Net& net, int b, int i) const { return &g_[(off_[size_t(b)] + size_t(i + 1)) * size_t(net.cfg.d)]; }

    // 직전 forward 의 CLS 어텐션: 층·머리 평균. 보드 슬롯, 레지스터 순 (CLS 자신은 뺀다)
    std::vector<double> cls_attention(const Net& net, int b) const {
        const int N = rows_of(b);
        std::vector<double> out(size_t(N - 1), 0.0);
        double sum = 0;
        for (const Cache& c : c_)
            for (int h = 0; h < net.cfg.heads; ++h) {
                const float* a = &c.att[offA_[size_t(b)] * net.cfg.heads + size_t(h) * N * N];
                for (int i = 1; i < N; ++i) {
                    out[size_t(i - 1)] += a[i];
                    sum += a[i];
                }
            }
        for (double& x : out) x /= std::max(sum, 1e-12);
        return out;
    }

private:
    struct Cache {
        std::vector<float> n1, is1, qkv, att, z, n2, is2, h;
    };
    static void fit(std::vector<float>& v, size_t n) {
        if (v.size() < n) v.resize(n);
    }
    static void axpy(int n, float a, const float* x, float* y) {
        for (int i = 0; i < n; ++i) y[i] += a * x[i];
    }
    static void rows(int R, int n, const float* b, float* y) {
        for (int r = 0; r < R; ++r) std::memcpy(y + size_t(r) * n, b, size_t(n) * 4);
    }
    static void add_rows(int R, int n, const float* b, float* y) {
        for (int r = 0; r < R; ++r) axpy(n, 1.0f, b, y + size_t(r) * n);
    }
    static float sum8(const float* a, int n) {
        float s[8] = {};
        int i = 0;
        for (; i + 8 <= n; i += 8)
            for (int j = 0; j < 8; ++j) s[j] += a[i + j];
        for (; i < n; ++i) s[0] += a[i];
        return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
    }
    static float dot8(const float* a, const float* b, int n) {
        float s[8] = {};
        int i = 0;
        for (; i + 8 <= n; i += 8)
            for (int j = 0; j < 8; ++j) s[j] += a[i + j] * b[i + j];
        for (; i < n; ++i) s[0] += a[i] * b[i];
        return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
    }
    static void softmax(int n, float scale, float* a) {
        float mx = a[0];
        for (int i = 1; i < n; ++i) mx = a[i] > mx ? a[i] : mx;
        for (int i = 0; i < n; ++i) a[i] = fast_exp((a[i] - mx) * scale);
        const float inv = 1.0f / sum8(a, n);
        for (int i = 0; i < n; ++i) a[i] *= inv;
    }
    // LayerNorm: y = g ⊙ (x − 평균)·is + b,  is = 1/√(분산 + ε)
    static void norm(int R, int d, const float* x, const float* gb, float* y, float* is) {
        const float *g = gb, *b = gb + d;
        for (int r = 0; r < R; ++r, x += d, y += d) {
            const float mean = sum8(x, d) / float(d);
            for (int i = 0; i < d; ++i) y[i] = x[i] - mean;
            const float s = 1.0f / std::sqrt(dot8(y, y, d) / float(d) + 1e-5f);
            is[r] = s;
            for (int i = 0; i < d; ++i) y[i] = y[i] * s * g[i] + b[i];
        }
    }
    // dy(덮어씀) → dx 에 더함. 정규화 값 u = (y − b)/g 는 g 가 0 에 가까우면 불안정하므로 y 대신 다시 구하지 않고
    // g ≥ 1e-3 을 학습에서 보장한다 (trainer.h)
    static void norm_back(int R, int d, const float* y, const float* is, const float* gb, float* ggb, float* dy, float* dx) {
        const float *g = gb, *b = gb + d;
        float u[1024];
        for (int r = 0; r < R; ++r, y += d, dy += d, dx += d) {
            for (int i = 0; i < d; ++i) u[i] = (y[i] - b[i]) / g[i];
            for (int i = 0; i < d; ++i) {
                ggb[i] += dy[i] * u[i];
                ggb[d + i] += dy[i];
                dy[i] *= g[i];
            }
            const float md = sum8(dy, d) / float(d), mu = dot8(dy, u, d) / float(d);
            const float s = is[r];
            for (int i = 0; i < d; ++i) dx[i] += s * (dy[i] - md - u[i] * mu);
        }
    }
    // y = x·W + b (x: R×K, W: K×M). gW += xᵀ·dy, gb += Σ dy, dx = dy·Wᵀ (덮어씀)
    void linear_back(int R, int K, int M, const float* x, const float* W, float* gW, float* gb, const float* dy, float* dx) {
        transpose(R, K, x, K, xt_.data());
        gemm(K, R, M, xt_.data(), R, dy, M, gW, M);
        for (int r = 0; r < R; ++r) axpy(M, 1.0f, dy + size_t(r) * M, gb);
        transpose(K, M, W, M, wt_.data());
        std::fill_n(dx, size_t(R) * K, 0.0f);
        gemm(R, M, K, dy, M, wt_.data(), K, dx, K);
    }

    int rows_of(int b) const { return int(off_[size_t(b) + 1] - off_[size_t(b)]); }
    int B_ = 0;
    std::vector<size_t> off_, offA_;  // 포지션별 시작 행 / 어텐션 행렬 시작 (머리 하나 기준)
    std::vector<float> x_, xf_, cls_, isf_, out_, wdl_, wdlLog_, progress_, kt_, g_, gc_, gc2_, t1_, t2_, wt_, xt_, da_;
    std::vector<Cache> c_;
};

}  // namespace dolus::zero
