// ======================================================================
// Dolus 3.0 — src/eval/nnue.h
// ======================================================================
// 책임: 양자화된 NNUE 망 로드/저장과 순전파.
//
// 포함할 내용:
//   - load_network / save_network / serialize (DESIGN §5.2.3 포맷, CRC-32 검증)
//     (struct Network 자체는 eval/nnue_accumulator.h)
//   - Value output(net, acc, stm) / evaluate(net, pos, stack) / evaluate_full(net, pos) → 차례 기준 cp (망 타입 H128·H256 별 커널)
//   - g_network (엔진 공유, 읽기 전용, shared_ptr 로 교체) / set_network / current_network
//   - make_random_network(seed, hidden) (파이프라인 시험용)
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
// 출력층:  sum = Σ clamp(us)²·W_us + Σ clamp(them)²·W_them   (단위 QA²·QB)
//          out = sum / QA + outB                            (단위 QA·QB)
// 최종 cp = out · scale / (QA·QB)
template <int H>
inline Value output_t(const Network& net, const Accumulator& acc, Color stm) {
    const int16_t* us = acc.v[stm];
    const int16_t* them = acc.v[~stm];
    const int64_t sum = net.dotFits32
        ? int64_t(util::screlu_dot_i32(us, net.outW, H, QA)) + int64_t(util::screlu_dot_i32(them, net.outW + H, H, QA))
        : util::screlu_dot_i64(us, net.outW, H, QA) + util::screlu_dot_i64(them, net.outW + H, H, QA);
    constexpr int64_t ONE = int64_t(QA) * QB;
    int64_t cp = (sum / QA + net.outB) * int64_t(net.scale) / ONE;
    // 메이트 범위와 겹치지 않게 자른다
    const int64_t lim = MATE_IN_MAX_PLY - 1;
    if (cp > lim) cp = lim;
    if (cp < -lim) cp = -lim;
    return Value(cp);
}
inline Value output(const Network& net, const Accumulator& acc, Color stm) {
    return with_hidden(net, [&](auto h) { return output_t<decltype(h)::value>(net, acc, stm); });
}

// 증분 경로: 스택 최상단(= pos)을 지연 갱신 후 평가 (망 타입 분기는 한 번)
inline Value evaluate(const Network& net, const Position& pos, AccumulatorStack& stack) {
    return with_hidden(net, [&](auto h) {
        constexpr int H = decltype(h)::value;
        return output_t<H>(net, stack.top_t<H>(net, pos), pos.side_to_move());
    });
}

// 전체 재계산 경로 (CLI·테스트용, 증분 결과 검증의 기준)
inline Value evaluate_full(const Network& net, const Position& pos) {
    auto acc = std::make_unique<Accumulator>();
    refresh(net, pos, WHITE, *acc);
    refresh(net, pos, BLACK, *acc);
    return output(net, *acc, pos.side_to_move());
}

// ---- 파일 입출력 -------------------------------------------------------------
// magic "DLS3NNUE" | version u32 (3) | arch_hash u32 | H u32 (128 | 256) | QA u32 | QB u32 | SCALE u32
// ft_weights int16[780·H] | ft_bias int16[H] | out_weights int16[2H] ([차례 관점 H][상대 관점 H]) | out_bias int32
// checksum u32 (앞의 모든 바이트의 CRC-32). 모든 값은 리틀엔디언.
constexpr size_t nnue_file_size(int h) { return 8 + 6 * 4 + size_t(INPUTS) * h * 2 + size_t(h) * 2 + size_t(h) * 4 + 4 + 4; }
constexpr size_t NNUE_FILE_SIZE = nnue_file_size(HIDDEN);  // H256: 400,936바이트 (H128: 200,488바이트)

inline std::vector<uint8_t> serialize(const Network& net) {
    const int H = net.hidden;
    util::BinWriter w;
    w.bytes(NNUE_MAGIC, 8);
    w.u32(NNUE_VERSION);
    w.u32(arch_hash());
    w.u32(uint32_t(H));
    w.u32(QA);
    w.u32(QB);
    w.u32(net.scale);
    w.i16_array(net.ftW, size_t(INPUTS) * H);
    w.i16_array(net.ftB, H);
    w.i16_array(net.outW, 2 * H);
    w.i32(net.outB);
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
    if (ver != NNUE_VERSION)
        return fail("지원하지 않는 버전 " + std::to_string(ver) + " (엔진: " + std::to_string(NNUE_VERSION)
                    + "). 이전 형식 망은 새로 학습해야 합니다");
    if (hash != arch_hash() || !valid_hidden(int(h)))
        return fail("망 구조가 엔진과 다릅니다 (H=" + std::to_string(h) + ", 엔진은 128 또는 256)");
    if (qa != uint32_t(QA) || qb != uint32_t(QB))
        return fail("양자화 상수가 다릅니다 (QA=" + std::to_string(qa) + ", QB=" + std::to_string(qb) + ")");
    if (scale == 0 || scale > 100000) return fail("SCALE 값이 잘못됐습니다: " + std::to_string(scale));
    const size_t expect = nnue_file_size(int(h));
    if (bytes.size() != expect)
        return fail("파일 크기 불일치 (" + std::to_string(bytes.size()) + " / 기대 " + std::to_string(expect) + " 바이트)");
    const uint32_t stored = uint32_t(bytes[bytes.size() - 4]) | uint32_t(bytes[bytes.size() - 3]) << 8
                          | uint32_t(bytes[bytes.size() - 2]) << 16 | uint32_t(bytes[bytes.size() - 1]) << 24;
    if (util::crc32(bytes.data(), bytes.size() - 4) != stored) return fail("체크섬 불일치 (파일 손상)");
    const int H = int(h);
    net.scale = scale;
    net.hidden = H;
    std::fill(std::begin(net.ftW), std::end(net.ftW), int16_t(0));
    std::fill(std::begin(net.ftB), std::end(net.ftB), int16_t(0));
    std::fill(std::begin(net.outW), std::end(net.outW), int16_t(0));
    r.i16_array(net.ftW, size_t(INPUTS) * H);
    r.i16_array(net.ftB, H);
    r.i16_array(net.outW, 2 * H);
    net.outB = r.i32();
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
inline std::unique_ptr<Network> make_random_network(uint64_t seed, int hidden = HIDDEN) {
    auto net = std::make_unique<Network>();
    const int H = valid_hidden(hidden) ? hidden : HIDDEN;
    net->hidden = H;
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
        for (int i = 0; i < H; ++i) {
            // 은닉 절반은 "우리 재료" 방향, 절반은 반대 방향으로 반응하게
            const int sgn = (i & 1) ? -1 : 1;
            net->ftW[size_t(f) * H + i] = int16_t(sgn * bias / 2 + uni(-12, 12));
        }
    }
    for (int i = 0; i < H; ++i) net->ftB[i] = int16_t(64 + uni(-16, 16));
    for (int i = 0; i < H; ++i) {
        const int sgn = (i & 1) ? -1 : 1;
        net->outW[i] = int16_t(sgn * uni(8, 24));
        net->outW[H + i] = int16_t(-sgn * uni(8, 24));
    }
    net->outB = 0;
    net->scale = SCALE;
    net->update_bounds();
    return net;
}

}  // namespace dolus::eval
