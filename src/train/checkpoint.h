// ======================================================================
// Dolus 3.0 — src/train/checkpoint.h
// ======================================================================
// 책임: 학습 상태 전체 저장·복원 (이어하기).
//
// 포함할 내용:
//   - struct TrainState { mode, cfg_hash, gen, phase(SELFPLAY/TRAIN/GATE), games_done, committed_samples(이번 세대 파일),
//       epoch, batch, 손실 누계, 결과 통계, best_net, gate W/D/L, 마스터 Rng }
//     v2(M9): gate_pairs, gates_passed/total, val_loss/val_mae/train_samples (게이트 뒤 로그용)
//     (게임·셔플·증강 난수는 (seed, gen, 번호)에서 파생되므로 따로 저장할 상태가 없다. h 감쇠는 gen 으로 계산)
//   - bool save_checkpoint(dir, const TrainState&, const Trainer&) (원자적 저장, checkpoint.prev.bin 보관, crc)
//   - bool load_checkpoint(dir, TrainState&, Trainer&) (crc 실패 시 .prev)
//
// 사용처: train/train_loop.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstring>
#include <string>
#include <vector>

#include "trainer.h"
#include "train_config.h"
#include "../util/fileio.h"
#include "../util/rng.h"

namespace dolus::train {


enum class Phase : uint32_t { SELFPLAY = 0, TRAIN = 1, GATE = 2 };
inline const char* phase_name(Phase p) {
    return p == Phase::SELFPLAY ? "자기대국" : p == Phase::TRAIN ? "학습" : "게이트";
}

constexpr char CKPT_MAGIC[8] = {'D', 'L', 'S', '3', 'C', 'K', 'P', 'T'};
constexpr uint32_t CKPT_VERSION = 4;  // v4 (3.1): 은닉 크기 hidden. v3 (3.1): 출력 버킷·수지상 가지. v2 (M9): 게이트 진행(gate_pairs). v1·v2 도 읽는다

// 이어하기에 필요한 진행 상태 (가중치·Adam 상태는 Trainer 쪽)
struct TrainState {
    uint32_t mode = 0;
    uint32_t cfg_hash = 0;
    int32_t gen = 0;
    Phase phase = Phase::SELFPLAY;
    int64_t games_done = 0;          // 이번 세대 확정 게임 수
    int64_t committed_samples = 0;  // 이번 세대 데이터 파일의 확정 샘플 수
    int32_t epoch = 0;              // 학습 단계: 현재 에폭
    int64_t batch = 0;              // 학습 단계: 에폭 안에서 다음 배치 번호
    double loss_sum = 0;            // 이번 세대 학습 손실 합 (로그용)
    int64_t loss_count = 0;
    int32_t w = 0, d = 0, l = 0;    // 이번 세대 자기대국 결과 (백 기준)
    int64_t plies = 0;
    double selfplay_ms = 0, train_ms = 0;  // 소요 시간 (재현성 비교 대상 아님)
    double gate_ms = 0;                    // (v2)
    std::string best_net;
    int32_t gate_w = 0, gate_d = 0, gate_l = 0;  // 게이트 단계: 확정된 결과 (새 망 기준)
    int32_t gate_pairs = 0;                      // 게이트 단계: 확정된 오프닝 쌍 수 (v2)
    int32_t gates_passed = 0, gates_total = 0;   // 누적 게이트 통과/전체 (v2)
    double val_loss = 0, val_mae = 0;            // 이번 세대 학습 결과 (게이트 뒤 로그용, v2)
    int64_t train_samples = 0;                   // (v2)
    util::Rng::State rng{};                      // 마스터 RNG (현재는 시드 파생만 쓰지만 보존)

    void write(util::BinWriter& b) const {
        b.u32(mode);
        b.u32(cfg_hash);
        b.i32(gen);
        b.u32(uint32_t(phase));
        b.u64(uint64_t(games_done));
        b.u64(uint64_t(committed_samples));
        b.i32(epoch);
        b.u64(uint64_t(batch));
        uint64_t u;
        std::memcpy(&u, &loss_sum, 8);
        b.u64(u);
        b.u64(uint64_t(loss_count));
        b.i32(w);
        b.i32(d);
        b.i32(l);
        b.u64(uint64_t(plies));
        std::memcpy(&u, &selfplay_ms, 8);
        b.u64(u);
        std::memcpy(&u, &train_ms, 8);
        b.u64(u);
        b.u32(uint32_t(best_net.size()));
        b.bytes(best_net.data(), best_net.size());
        b.i32(gate_w);
        b.i32(gate_d);
        b.i32(gate_l);
        for (uint64_t x : rng.s) b.u64(x);
        b.i32(gate_pairs);
        b.i32(gates_passed);
        b.i32(gates_total);
        std::memcpy(&u, &val_loss, 8);
        b.u64(u);
        std::memcpy(&u, &val_mae, 8);
        b.u64(u);
        b.u64(uint64_t(train_samples));
        std::memcpy(&u, &gate_ms, 8);
        b.u64(u);
    }
    void read(util::BinReader& b, uint32_t version = CKPT_VERSION) {
        mode = b.u32();
        cfg_hash = b.u32();
        gen = b.i32();
        phase = Phase(b.u32());
        games_done = int64_t(b.u64());
        committed_samples = int64_t(b.u64());
        epoch = b.i32();
        batch = int64_t(b.u64());
        uint64_t u = b.u64();
        std::memcpy(&loss_sum, &u, 8);
        loss_count = int64_t(b.u64());
        w = b.i32();
        d = b.i32();
        l = b.i32();
        plies = int64_t(b.u64());
        u = b.u64();
        std::memcpy(&selfplay_ms, &u, 8);
        u = b.u64();
        std::memcpy(&train_ms, &u, 8);
        const uint32_t n = b.u32();
        if (n > 4096) return;
        best_net.assign(n, '\0');
        if (n) b.bytes(&best_net[0], n);
        gate_w = b.i32();
        gate_d = b.i32();
        gate_l = b.i32();
        for (uint64_t& x : rng.s) x = b.u64();
        if (version >= 2) {
            gate_pairs = b.i32();
            gates_passed = b.i32();
            gates_total = b.i32();
            uint64_t v = b.u64();
            std::memcpy(&val_loss, &v, 8);
            v = b.u64();
            std::memcpy(&val_mae, &v, 8);
            train_samples = int64_t(b.u64());
            v = b.u64();
            std::memcpy(&gate_ms, &v, 8);
        }
    }
};

inline std::string checkpoint_path(const std::string& dir) { return dir + "/checkpoint.bin"; }
inline std::string checkpoint_prev_path(const std::string& dir) { return dir + "/checkpoint.prev.bin"; }

inline std::vector<uint8_t> serialize_checkpoint(const TrainState& st, const Trainer& tr) {
    util::BinWriter w;
    w.bytes(CKPT_MAGIC, 8);
    w.u32(CKPT_VERSION);
    w.u32(eval::arch_hash());
    st.write(w);
    w.u32(uint32_t(tr.net.hidden));
    tr.net.write(w);
    tr.opt.write(w);
    w.u32(util::crc32(w.data()));
    return std::move(w.data());
}

inline bool deserialize_checkpoint(const std::vector<uint8_t>& b, TrainState& st, Trainer& tr, std::string* err) {
    auto fail = [&](const char* m) {
        if (err) *err = m;
        return false;
    };
    if (b.size() < 20 || std::memcmp(b.data(), CKPT_MAGIC, 8) != 0) return fail("체크포인트 파일이 아님");
    const uint32_t stored = uint32_t(b[b.size() - 4]) | uint32_t(b[b.size() - 3]) << 8 | uint32_t(b[b.size() - 2]) << 16
                          | uint32_t(b[b.size() - 1]) << 24;
    if (util::crc32(b.data(), b.size() - 4) != stored) return fail("체크섬 불일치");
    util::BinReader r(b.data(), b.size() - 4);
    char magic[8];
    r.bytes(magic, 8);
    const uint32_t version = r.u32();
    if (version < 1 || version > CKPT_VERSION) return fail("체크포인트 버전 불일치");
    if (r.u32() != eval::arch_hash()) return fail("망 구조 불일치");
    TrainState s;
    s.read(r, version);
    if (version >= 3) {
        tr.net.hidden = version >= 4 ? int(r.u32()) : eval::HIDDEN;
        if (tr.net.hidden < eval::HIDDEN_MIN || tr.net.hidden > eval::HIDDEN || tr.net.hidden % 16) return fail("체크포인트 은닉 크기 오류");
        tr.net.read(r);
        if (tr.net.nb < 1 || tr.net.nb > OB_MAX || tr.net.nd < 0 || tr.net.nd > DN_MAX) return fail("체크포인트 망 형식 오류");
        tr.opt.read(r);
    } else {
        tr.net.hidden = eval::HIDDEN;
        tr.net.read_legacy(r);  // 3.0 이전: 출력 1개 → 버킷 0
        tr.opt.read_legacy(r);
    }
    if (!r.ok() || r.remaining() != 0) return fail("체크포인트 크기 불일치");
    st = s;
    return true;
}

// 원자적 저장: checkpoint.bin.tmp → fsync → 기존 파일을 checkpoint.prev.bin 으로 → 새 파일을 정식 이름으로
inline bool save_checkpoint(const std::string& dir, const TrainState& st, const Trainer& tr) {
    return util::atomic_save(checkpoint_path(dir), serialize_checkpoint(st, tr), true, checkpoint_prev_path(dir));
}

// 체크섬이 틀리면 .prev 를 쓴다. usedPrev: .prev 를 썼는지
inline bool load_checkpoint(const std::string& dir, TrainState& st, Trainer& tr, std::string* err = nullptr,
                            bool* usedPrev = nullptr) {
    if (usedPrev) *usedPrev = false;
    std::vector<uint8_t> b;
    std::string e1;
    if (util::read_file(checkpoint_path(dir), b) && deserialize_checkpoint(b, st, tr, &e1)) return true;
    std::string e2;
    if (util::read_file(checkpoint_prev_path(dir), b) && deserialize_checkpoint(b, st, tr, &e2)) {
        if (usedPrev) *usedPrev = true;
        return true;
    }
    if (err) *err = "체크포인트를 읽을 수 없음 (" + (e1.empty() ? std::string("파일 없음") : e1) + ")";
    return false;
}

}  // namespace dolus::train
