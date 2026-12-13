// ======================================================================
// Dolus 3.0 — src/eval/nnue.h
// ======================================================================
// 책임: 양자화된 NNUE 망 로드/저장과 순전파.
//
// 포함할 내용:
//   - load_network / save_network / serialize (DESIGN §5.2.3 포맷, CRC-32 검증)
//     (struct Network 자체는 eval/nnue_accumulator.h)
//   - Value output(net, acc, stm) / evaluate(net, pos, stack) / evaluate_full(net, pos) → 차례 기준 cp
//   - g_network (엔진 공유, 읽기 전용, shared_ptr 로 교체) / set_network / current_network
//   - make_random_network(seed) (파이프라인 시험용; 학습 망은 M8)
//
// 사용처: eval/evaluate.h, train/float_net.h(양자화 내보내기)
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstring>
#include <algorithm>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "nnue_accumulator.h"
#include "../util/fileio.h"

namespace dolus::eval {


// ---- 순전파 ----------------------------------------------------------------
// 버킷 b 의 출력층:  sum = Σ clamp(us)²·W_us + Σ clamp(them)²·W_them   (단위 QA²·QB)
//                    out = sum / QA + outB[b]                          (단위 QA·QB)
// 수지상 가지 k:     z = (Σ clamp²·dW_k) / QA + dB_k  → [0, QA·QB] 로 자름
//                    out += (z² / (QA·QB)) · dA_k / QB                (모두 정수, 플랫폼 무관)
// 최종 cp = out · scale / (QA·QB)
inline int64_t screlu_pair_dot(const Network& net, const int16_t* us, const int16_t* them, const int16_t* w) {
    if (net.dotFits32)
        return int64_t(util::screlu_dot_i32(us, w, net.hidden, QA)) + int64_t(util::screlu_dot_i32(them, w + HIDDEN, net.hidden, QA));
    return util::screlu_dot_i64(us, w, net.hidden, QA) + util::screlu_dot_i64(them, w + HIDDEN, net.hidden, QA);
}

inline Value output(const Network& net, const Accumulator& acc, Color stm, int bucket = 0) {
    const int16_t* us = acc.v[stm];
    const int16_t* them = acc.v[~stm];
    int64_t out = screlu_pair_dot(net, us, them, net.out_row(bucket)) / QA + net.outB[bucket];
    constexpr int64_t ONE = int64_t(QA) * QB;
    for (int k = 0; k < net.nDendrites; ++k) {
        const int idx = bucket * DENDRITES_MAX + k;
        int64_t z = screlu_pair_dot(net, us, them, net.dend_row(bucket, k)) / QA + net.dB[idx];
        z = z < 0 ? 0 : z > ONE ? ONE : z;
        out += (z * z / ONE) * net.dA[idx] / QB;
    }
    int64_t cp = out * int64_t(net.scale) / ONE;
    // 메이트 범위와 겹치지 않게 자른다
    const int64_t lim = MATE_IN_MAX_PLY - 1;
    if (cp > lim) cp = lim;
    if (cp < -lim) cp = -lim;
    return Value(cp);
}

inline int bucket_of(const Network& net, const Position& pos) { return out_bucket(popcount(pos.pieces()), net.nBuckets); }

// 증분 경로: 스택 최상단(= pos)을 지연 갱신 후 평가
inline Value evaluate(const Network& net, const Position& pos, AccumulatorStack& stack) {
    return output(net, stack.top(net, pos), pos.side_to_move(), bucket_of(net, pos));
}

// 전체 재계산 경로 (CLI·테스트용, 증분 결과 검증의 기준)
inline Value evaluate_full(const Network& net, const Position& pos) {
    auto acc = std::make_unique<Accumulator>();
    refresh(net, pos, WHITE, *acc);
    refresh(net, pos, BLACK, *acc);
    return output(net, *acc, pos.side_to_move(), bucket_of(net, pos));
}

// ---- 파일 입출력 -------------------------------------------------------------
// magic "DLS3NNUE" | version u32 | arch_hash u32 | H u32 | QA u32 | QB u32 | SCALE u32   (H: 16의 배수 16~256, v1 은 256)
// [v2] nBuckets u32 | nDendrites u32
// ft_weights int16[780·H] | ft_bias int16[H] | out_weights int16[nb·2H] | out_bias int32[nb]
// [v2] dend_weights int16[nb·nd·2H] | dend_bias int32[nb·nd] | dend_amp int16[nb·nd]
// checksum u32 (앞의 모든 바이트의 CRC-32). 모든 값은 리틀엔디언.
// 아래 배열의 2H 행은 [차례 관점 H][상대 관점 H] 순서. 버킷 1·가지 0·H 256 인 망은 v1 형식으로 저장한다 (이전 엔진과 호환, 파일 크기 400,936바이트).
inline bool is_v1_shape(int nb, int nd, int h) { return nb == 1 && nd == 0 && h == HIDDEN; }
inline size_t nnue_file_size(int nb, int nd, int h = HIDDEN) {
    const bool v1 = is_v1_shape(nb, nd, h);
    return 8 + 6 * 4 + (v1 ? 0 : 8) + size_t(INPUTS) * h * 2 + h * 2 + size_t(nb) * (2 * h * 2 + 4)
         + size_t(nb) * nd * (2 * h * 2 + 4 + 2) + 4;
}
constexpr size_t NNUE_FILE_SIZE = 8 + 6 * 4 + size_t(INPUTS) * HIDDEN * 2 + HIDDEN * 2 + 2 * HIDDEN * 2 + 4 + 4;  // v1

inline std::vector<uint8_t> serialize(const Network& net) {
    const bool v1 = is_v1_shape(net.nBuckets, net.nDendrites, net.hidden);
    const int H = net.hidden;
    util::BinWriter w;
    w.bytes(NNUE_MAGIC, 8);
    w.u32(v1 ? NNUE_VERSION_V1 : NNUE_VERSION);
    w.u32(arch_hash());
    w.u32(uint32_t(H));
    w.u32(QA);
    w.u32(QB);
    w.u32(net.scale);
    if (!v1) {
        w.u32(uint32_t(net.nBuckets));
        w.u32(uint32_t(net.nDendrites));
    }
    for (int f = 0; f < INPUTS; ++f) w.i16_array(net.row(f), H);
    w.i16_array(net.ftB, H);
    for (int b = 0; b < net.nBuckets; ++b) {
        w.i16_array(net.out_row(b), H);
        w.i16_array(net.out_row(b) + HIDDEN, H);
    }
    for (int b = 0; b < net.nBuckets; ++b) w.i32(net.outB[b]);
    for (int b = 0; b < net.nBuckets; ++b)
        for (int k = 0; k < net.nDendrites; ++k) {
            w.i16_array(net.dend_row(b, k), H);
            w.i16_array(net.dend_row(b, k) + HIDDEN, H);
        }
    for (int b = 0; b < net.nBuckets; ++b)
        for (int k = 0; k < net.nDendrites; ++k) w.i32(net.dB[b * DENDRITES_MAX + k]);
    for (int b = 0; b < net.nBuckets; ++b)
        for (int k = 0; k < net.nDendrites; ++k) w.i16(net.dA[b * DENDRITES_MAX + k]);
    w.u32(util::crc32(w.data()));
    return std::move(w.data());
}

inline bool deserialize(const std::vector<uint8_t>& bytes, Network& net, std::string* err = nullptr) {
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (bytes.size() < 12) return fail("파일이 너무 짧습니다");
    if (std::memcmp(bytes.data(), NNUE_MAGIC, 8) != 0) return fail("NNUE 파일이 아닙니다 (magic 불일치)");
    util::BinReader r(bytes);
    char magic[8];
    r.bytes(magic, 8);
    const uint32_t ver = r.u32(), hash = r.u32(), h = r.u32(), qa = r.u32(), qb = r.u32(), scale = r.u32();
    if (ver != NNUE_VERSION && ver != NNUE_VERSION_V1)
        return fail("지원하지 않는 버전 " + std::to_string(ver) + " (엔진: " + std::to_string(NNUE_VERSION) + ")");
    if (hash != arch_hash() || h < uint32_t(HIDDEN_MIN) || h > uint32_t(HIDDEN) || h % 16 != 0)
        return fail("망 구조가 엔진과 다릅니다 (H=" + std::to_string(h) + ", 엔진은 16의 배수 " + std::to_string(HIDDEN_MIN)
                    + "~" + std::to_string(HIDDEN) + ")");
    if (ver == NNUE_VERSION_V1 && h != uint32_t(HIDDEN)) return fail("v1 망은 H=" + std::to_string(HIDDEN) + " 이어야 합니다");
    if (qa != uint32_t(QA) || qb != uint32_t(QB))
        return fail("양자화 상수가 다릅니다 (QA=" + std::to_string(qa) + ", QB=" + std::to_string(qb) + ")");
    if (scale == 0 || scale > 100000) return fail("SCALE 값이 잘못됐습니다: " + std::to_string(scale));
    uint32_t nb = 1, nd = 0;
    if (ver == NNUE_VERSION) {
        nb = r.u32();
        nd = r.u32();
        if (nb < 1 || nb > uint32_t(OUT_BUCKETS_MAX) || nd > uint32_t(DENDRITES_MAX))
            return fail("출력 버킷·수지상 가지 수가 잘못됐습니다 (" + std::to_string(nb) + ", " + std::to_string(nd) + ")");
    }
    const size_t expect = ver == NNUE_VERSION_V1 ? NNUE_FILE_SIZE
                                                 : nnue_file_size(int(nb), int(nd), int(h)) + (is_v1_shape(int(nb), int(nd), int(h)) ? 8 : 0);
    if (bytes.size() != expect)
        return fail("파일 크기 불일치 (" + std::to_string(bytes.size()) + " / 기대 " + std::to_string(expect) + " 바이트)");
    const uint32_t stored = uint32_t(bytes[bytes.size() - 4]) | uint32_t(bytes[bytes.size() - 3]) << 8
                          | uint32_t(bytes[bytes.size() - 2]) << 16 | uint32_t(bytes[bytes.size() - 1]) << 24;
    if (util::crc32(bytes.data(), bytes.size() - 4) != stored) return fail("체크섬 불일치 (파일 손상)");
    net.scale = scale;
    net.nBuckets = int(nb);
    net.nDendrites = int(nd);
    const int H = int(h);
    net.hidden = H;
    // 쓰지 않는 칸(H < HIDDEN)은 0 으로 둔다
    std::fill(std::begin(net.ftW), std::end(net.ftW), int16_t(0));
    std::fill(std::begin(net.ftB), std::end(net.ftB), int16_t(0));
    std::fill(std::begin(net.outW), std::end(net.outW), int16_t(0));
    std::fill(std::begin(net.dW), std::end(net.dW), int16_t(0));
    for (int f = 0; f < INPUTS; ++f) r.i16_array(net.ftW + size_t(f) * HIDDEN, H);
    r.i16_array(net.ftB, H);
    for (int b = 0; b < net.nBuckets; ++b) {
        r.i16_array(net.outW + size_t(b) * 2 * HIDDEN, H);
        r.i16_array(net.outW + size_t(b) * 2 * HIDDEN + HIDDEN, H);
    }
    for (int b = 0; b < net.nBuckets; ++b) net.outB[b] = r.i32();
    for (int b = 0; b < net.nBuckets; ++b)
        for (int k = 0; k < net.nDendrites; ++k) {
            int16_t* d = net.dW + size_t(b * DENDRITES_MAX + k) * 2 * HIDDEN;
            r.i16_array(d, H);
            r.i16_array(d + HIDDEN, H);
        }
    for (int b = 0; b < net.nBuckets; ++b)
        for (int k = 0; k < net.nDendrites; ++k) net.dB[b * DENDRITES_MAX + k] = r.i32();
    for (int b = 0; b < net.nBuckets; ++b)
        for (int k = 0; k < net.nDendrites; ++k) net.dA[b * DENDRITES_MAX + k] = r.i16();
    if (!r.ok()) return fail("읽기 오류");
    net.update_bounds();
    return true;
}

inline std::unique_ptr<Network> load_network(const std::string& path, std::string* err = nullptr) {
    std::vector<uint8_t> bytes;
    if (!util::read_file(path, bytes)) {
        if (err) *err = "파일을 열 수 없습니다: " + path;
        return nullptr;
    }
    auto net = std::make_unique<Network>();
    if (!deserialize(bytes, *net, err)) return nullptr;
    return net;
}

inline bool save_network(const Network& net, const std::string& path) {
    return util::atomic_save(path, serialize(net), false);
}

// ---- 엔진 공유 망 ------------------------------------------------------------
// 탐색 중에는 바꾸지 않는다(엔진이 멈춰 있을 때 CLI 가 교체). 각 탐색 쓰레드는 prepare 시점에
// shared_ptr 를 복사해 쥐므로 교체돼도 진행 중인 탐색의 망은 살아 있다.
struct NetworkSlot {
    std::mutex m;
    std::shared_ptr<const Network> net;
    std::string path;  // 불러온 파일 (없으면 빈 문자열)
};
inline NetworkSlot g_network;

inline std::shared_ptr<const Network> current_network() {
    std::lock_guard<std::mutex> lk(g_network.m);
    return g_network.net;
}
inline std::string current_network_path() {
    std::lock_guard<std::mutex> lk(g_network.m);
    return g_network.path;
}
inline void set_network(std::shared_ptr<const Network> net, const std::string& path) {
    std::lock_guard<std::mutex> lk(g_network.m);
    g_network.net = std::move(net);
    g_network.path = path;
}

// 파일을 불러와 공유 망으로 설정. 실패하면 기존 망을 그대로 둔다.
inline bool load_shared_network(const std::string& path, std::string* err = nullptr) {
    auto net = load_network(path, err);
    if (!net) return false;
    set_network(std::shared_ptr<const Network>(std::move(net)), path);
    return true;
}

// ---- 시험용 무작위 망 --------------------------------------------------------
// 학습되지 않은 망이다. 파이프라인(입출력·증분·탐색 연동) 시험용이며 기력은 의미 없다.
// 기물 가치가 대략 드러나도록 기물 종류별 편향을 조금 준다.
inline std::unique_ptr<Network> make_random_network(uint64_t seed) {
    auto net = std::make_unique<Network>();
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL;
    auto next = [&]() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        return x * 2685821657736338717ULL;
    };
    auto uni = [&](int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); };
    static const int pieceBias[6] = {6, 18, 19, 28, 52, 0};
    for (int f = 0; f < INPUTS; ++f) {
        int bias = 0;
        if (f < PSQ_FEATURES) {
            const int block = f / 64;  // 0~5 우리, 6~11 상대
            bias = block < 6 ? pieceBias[block] : -pieceBias[block - 6];
        }
        for (int i = 0; i < HIDDEN; ++i) {
            // 은닉 절반은 "우리 재료" 방향, 절반은 반대 방향으로 반응하게
            const int sgn = (i & 1) ? -1 : 1;
            net->ftW[size_t(f) * HIDDEN + i] = int16_t(sgn * bias / 2 + uni(-12, 12));
        }
    }
    for (int i = 0; i < HIDDEN; ++i) net->ftB[i] = int16_t(64 + uni(-16, 16));
    for (int i = 0; i < HIDDEN; ++i) {
        const int sgn = (i & 1) ? -1 : 1;
        net->outW[i] = int16_t(sgn * uni(8, 24));
        net->outW[HIDDEN + i] = int16_t(-sgn * uni(8, 24));
    }
    net->outB[0] = 0;
    net->scale = SCALE;
    net->update_bounds();
    return net;
}

}  // namespace dolus::eval
