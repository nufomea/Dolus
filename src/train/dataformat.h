// ======================================================================
// Dolus 3.0 — src/train/dataformat.h
// ======================================================================
// 책임: 학습 샘플 포맷과 데이터 파일 입출력 (DESIGN §6.1).
//
// 포함할 내용:
//   - struct PackedSample (40B, static_assert): occupancy, pieces[16], flags(stm·castling·ep·HCE 기록 여부), ep_file, rule50, result·search_score·hce·hce_prev_own·trap 은 모두 그 포지션의 차례 기준, plies_to_end, ply
//   - pack(const Position&, ...) / unpack(PackedSample, Position&, StateInfo&)
//   - class DataWriter { open_append(path), append_game(samples), committed_count() }
//   - read_samples(path, out) (꼬리 부분 무시), sample_count, sample_features(학습용 특징 직접 추출)
//   - truncate_to(path, count) (재개 시 일관성 복구)
//
// 사용처: train/targets.h, train/trainer.h, train/selfplay.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::train, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../core/position.h"
#include "../eval/nnue_features.h"
#include "../util/fileio.h"

namespace dolus::train {


using namespace core;

// 40바이트 학습 샘플. 파일에는 아래 순서의 리틀엔디언으로 기록한다(구조체 메모리를 그대로 쓰지 않음).
// occupancy 8 | pieces 16 (니블×32, 점유 비트 순서) | flags 1 | ep_file 1 | rule50 1 | result 1 |
// plies_to_end 2 | search_score 2 | hce 2 | hce_prev_own 2 | ply 2 | trap 2
// 점수·결과는 모두 그 포지션의 차례 기준이다.
enum SampleFlags : uint8_t {
    SF_BLACK_TO_MOVE = 1,
    SF_CASTLING_SHIFT = 1,  // bits 1..4: castling (WHITE_OO=1 ...) << 1
    SF_HAS_EP = 1 << 5,
    SF_HAS_HCE = 1 << 6,
    SF_NOISY = 1 << 7,  // 3.1: 체크 중이거나 재료 QS 이득 > quiet_margin (없으면 조용함 → 3.0 데이터는 모두 조용한 것으로 본다)
};

struct PackedSample {
    uint64_t occupancy = 0;
    uint8_t pieces[16] = {};
    uint8_t flags = 0;
    uint8_t ep_file = 0;
    uint8_t rule50 = 0;
    int8_t result = 0;
    uint16_t plies_to_end = 0;
    int16_t search_score = 0;
    int16_t hce = 0;
    int16_t hce_prev_own = 0;
    uint16_t ply = 0;
    int16_t trap = 0;  // FAST: 같은 쪽 HCE 의 앞으로 두 번(s_{t+2}, s_{t+4}) 추세로 만든 함정 수 값 (targets.h trap_trend)

    static constexpr size_t BYTES = 40;

    Color stm() const { return (flags & SF_BLACK_TO_MOVE) ? BLACK : WHITE; }
    int castling() const { return (flags >> SF_CASTLING_SHIFT) & 15; }
    bool has_ep() const { return flags & SF_HAS_EP; }
    bool has_hce() const { return flags & SF_HAS_HCE; }
    bool noisy() const { return flags & SF_NOISY; }

    void write(uint8_t* out) const {
        util::BinWriter w;
        w.u64(occupancy);
        w.bytes(pieces, 16);
        w.u8(flags);
        w.u8(ep_file);
        w.u8(rule50);
        w.u8(uint8_t(result));
        w.u16(plies_to_end);
        w.i16(search_score);
        w.i16(hce);
        w.i16(hce_prev_own);
        w.u16(ply);
        w.i16(trap);
        std::memcpy(out, w.data().data(), BYTES);
    }
    void read(const uint8_t* in) {
        util::BinReader r(in, BYTES);
        occupancy = r.u64();
        r.bytes(pieces, 16);
        flags = r.u8();
        ep_file = r.u8();
        rule50 = r.u8();
        result = int8_t(r.u8());
        plies_to_end = r.u16();
        search_score = r.i16();
        hce = r.i16();
        hce_prev_own = r.i16();
        ply = r.u16();
        trap = r.i16();
    }
    bool operator==(const PackedSample& o) const {
        uint8_t a[BYTES], b[BYTES];
        write(a);
        o.write(b);
        return std::memcmp(a, b, BYTES) == 0;
    }

    // 점유 비트 순서대로 기물 (i 번째 점유 칸)
    Piece piece_at_index(int i) const { return Piece((pieces[i >> 1] >> ((i & 1) * 4)) & 15); }
};

inline int16_t clamp_i16(int v) { return int16_t(std::max(-32000, std::min(32000, v))); }

// 포지션의 보드 상태만 채운다 (점수·결과는 호출자가 채움)
inline PackedSample pack(const Position& pos) {
    PackedSample s;
    s.occupancy = pos.pieces();
    Bitboard b = s.occupancy;
    int i = 0;
    while (b) {
        const Square sq = pop_lsb(b);
        s.pieces[i >> 1] |= uint8_t(pos.piece_on(sq) << ((i & 1) * 4));
        ++i;
    }
    s.flags = uint8_t((pos.side_to_move() == BLACK ? SF_BLACK_TO_MOVE : 0) | (pos.castling_rights() << SF_CASTLING_SHIFT));
    if (pos.ep_square() != SQ_NONE) {
        s.flags |= SF_HAS_EP;
        s.ep_file = uint8_t(file_of(pos.ep_square()));
    }
    s.rule50 = uint8_t(std::min(255, pos.rule50_count()));
    return s;
}

// 샘플 → FEN (unpack 용)
inline std::string sample_fen(const PackedSample& s) {
    Piece board[64] = {};
    Bitboard b = s.occupancy;
    int i = 0;
    while (b) board[pop_lsb(b)] = s.piece_at_index(i++);
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            const Piece pc = board[make_square(f, r)];
            if (pc == NO_PIECE) { ++empty; continue; }
            if (empty) { fen += char('0' + empty); empty = 0; }
            fen += " PNBRQK  pnbrqk"[pc];
        }
        if (empty) fen += char('0' + empty);
        if (r) fen += '/';
    }
    fen += s.stm() == WHITE ? " w " : " b ";
    std::string c;
    if (s.castling() & WHITE_OO) c += 'K';
    if (s.castling() & WHITE_OOO) c += 'Q';
    if (s.castling() & BLACK_OO) c += 'k';
    if (s.castling() & BLACK_OOO) c += 'q';
    fen += c.empty() ? "-" : c;
    if (s.has_ep()) {
        fen += ' ';
        fen += char('a' + s.ep_file);
        fen += s.stm() == WHITE ? '6' : '3';
    } else fen += " -";
    fen += " " + std::to_string(s.rule50) + " " + std::to_string(1 + s.ply / 2);
    return fen;
}

inline bool unpack(const PackedSample& s, Position& pos, StateInfo& si, std::string* err = nullptr) {
    return pos.set(sample_fen(s), si, err);
}

// 샘플에서 바로 NNUE 특징을 만든다 (학습용, Position 불필요). mirror: 좌우 반전(캐슬링 없는 샘플만)
// 반환: 관점별 특징 수. us = 차례 쪽 관점, them = 상대 관점
inline void sample_features(const PackedSample& s, bool mirror, int* us, int& nu, int* them, int& nt) {
    const Color stm = s.stm();
    nu = nt = 0;
    Bitboard b = s.occupancy;
    int i = 0;
    while (b) {
        Square sq = pop_lsb(b);
        const Piece pc = s.piece_at_index(i++);
        if (mirror) sq = Square(sq ^ 7);
        us[nu++] = eval::psq_index(stm, pc, sq);
        them[nt++] = eval::psq_index(~stm, pc, sq);
    }
    const int cu = eval::castling_bits(stm, s.castling()), ct = eval::castling_bits(~stm, s.castling());
    for (int k = 0; k < eval::CASTLING_FEATURES; ++k) {
        if (cu & (1 << k)) us[nu++] = eval::castling_index(stm, k);
        if (ct & (1 << k)) them[nt++] = eval::castling_index(~stm, k);
    }
    if (s.has_ep()) {
        const int f = mirror ? 7 - s.ep_file : s.ep_file;
        us[nu++] = eval::ep_index(stm, f);
        them[nt++] = eval::ep_index(~stm, f);
    }
}

// ---- 데이터 파일 (헤더 없는 40바이트 레코드 연속) ---------------------------
inline int64_t sample_count(const std::string& path) {
    const int64_t sz = util::file_size(path);
    return sz < 0 ? 0 : sz / int64_t(PackedSample::BYTES);
}

// 재개 시 일관성 복구: 확정 샘플 수를 넘는 꼬리(덜 쓴 게임 포함)를 잘라낸다
inline bool truncate_to(const std::string& path, int64_t count) {
    if (!util::file_exists(path)) return count == 0;
    if (util::file_size(path) == count * int64_t(PackedSample::BYTES)) return true;
    return util::truncate_file(path, count * int64_t(PackedSample::BYTES));
}

class DataWriter {
public:
    ~DataWriter() { close(); }
    bool open_append(const std::string& path) {
        close();
        const std::string dir = util::parent_dir(path);
        if (!dir.empty() && !util::make_dirs(dir)) return false;
        f_ = std::fopen(path.c_str(), "ab");
        path_ = path;
        count_ = sample_count(path);
        return f_ != nullptr;
    }
    // 한 게임 전체를 덧붙인다 (게임 단위 기록)
    bool append_game(const std::vector<PackedSample>& game) {
        if (!f_) return false;
        std::vector<uint8_t> buf(game.size() * PackedSample::BYTES);
        for (size_t i = 0; i < game.size(); ++i) game[i].write(buf.data() + i * PackedSample::BYTES);
        if (!buf.empty() && std::fwrite(buf.data(), 1, buf.size(), f_) != buf.size()) return false;
        count_ += int64_t(game.size());
        return true;
    }
    // 체크포인트 직전: 디스크까지 내려 쓴다
    bool sync() {
        if (!f_) return true;
        return std::fflush(f_) == 0 && ::fsync(::fileno(f_)) == 0;
    }
    void close() {
        if (f_) {
            sync();
            std::fclose(f_);
            f_ = nullptr;
        }
    }
    int64_t committed_count() const { return count_; }
    const std::string& path() const { return path_; }

private:
    FILE* f_ = nullptr;
    std::string path_;
    int64_t count_ = 0;
};

// 파일 전체를 메모리로 읽는다 (덜 쓴 꼬리 레코드는 무시). limit >= 0 이면 앞의 limit 개만
// 샘플 i 가 속한 게임 번호 (파일 안에서 0부터). 게임 안에서는 plies_to_end 가 계속 줄어들므로
// 다음 샘플의 plies_to_end 가 같거나 커지면 새 게임이 시작된 것이다 (FAST·DEEP 모두, 필터로 빠진 수가 있어도 성립).
inline std::vector<int32_t> game_index(const std::vector<PackedSample>& v) {
    std::vector<int32_t> g(v.size());
    int32_t cur = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0 && v[i].plies_to_end >= v[i - 1].plies_to_end) ++cur;
        g[i] = cur;
    }
    return g;
}

inline bool read_samples(const std::string& path, std::vector<PackedSample>& out, int64_t limit = -1) {
    std::vector<uint8_t> bytes;
    if (!util::read_file(path, bytes)) return false;
    size_t n = bytes.size() / PackedSample::BYTES;
    if (limit >= 0) n = std::min(n, size_t(limit));
    const size_t base = out.size();
    out.resize(base + n);
    for (size_t i = 0; i < n; ++i) out[base + i].read(bytes.data() + i * PackedSample::BYTES);
    return true;
}

}  // namespace dolus::train
