// ======================================================================
// Dolus 4 — src/zero/pretrain_data.h
// ======================================================================
// 책임: 무작위 대국과 규칙 기반 퍼즐의 사전학습 자료를 독립 파일로 생성·검증·저장.
//   - PretrainData: train/validation 분리, 생성 통계, WDL 및 정확한 남은 반수
//   - generate_pretrain_data(): 동일 시드에서 쓰레드 수와 무관하게 재현되는 자료.
//   - save/load_pretrain_data(): 자체 헤더, CRC32, 정확한 레코드 크기, 원자적 저장.
//   - pretrain_start_position(): 자기대국과 공유하는 표준 시작/무작위 기물 시작.
// 추론 모델이나 HCE는 자료 생성에 쓰지 않는다. WDL 목표와 남은 반수의 출처가 다를
// 수 있으므로, WDL만 검증된 포지션의 거리에는 PRETRAIN_UNKNOWN_PLIES를 기록한다.
// ======================================================================
#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <thread>
#include <unordered_set>

#include "proofs.h"
#include "../game/random_pos.h"

namespace dolus::zero {

inline constexpr uint16_t PRETRAIN_UNKNOWN_PLIES = std::numeric_limits<uint16_t>::max();
enum class PretrainKind : uint32_t { RANDOM = 1, PUZZLE = 2 };

struct PretrainConfig {
    uint64_t seed = 1;
    int samples = 100000, validation = 1000;
    int max_plies = 500, random_plies_min = 2, random_plies_max = 10;
    int max_mate = 2, threads = 1;
    // 선택: 외부 테이블베이스로 검증한 TSV 또는 미검증 메이트 후보 TSV.
    std::string puzzle_import;
};

struct PretrainData {
    std::vector<train::PackedSample> train, validation;
    uint64_t seed = 0;
    uint64_t games = 0, capped = 0, random_starts = 0, opening_starts = 0;
    uint64_t imported = 0;
};

inline bool pretrain_start_position(util::Rng& rng, Position& pos, std::deque<StateInfo>& states,
                                    bool random_material, int opening_min, int opening_max) {
    if (opening_min < 0 || opening_max < opening_min || opening_max > 1000) return false;
    if (random_material) {
        states.clear();
        states.emplace_back();
        game::RandomPosConfig rc;
        rc.profile = game::MaterialProfile::UNIFORM;
        rc.castling_prob = 0;  // 이력이 없는 임의 배치에는 캐슬링 권리를 부여하지 않는다.
        return game::generate_random_position(rng, rc, pos, states[0]) && !proof_terminal(pos).known();
    }
    for (int attempt = 0; attempt < 128; ++attempt) {
        states.clear();
        states.emplace_back();
        if (!pos.set(StartFEN, states[0])) return false;
        const int n = opening_min + int(rng.uniform(uint64_t(opening_max - opening_min + 1)));
        int i = 0;
        for (; i < n; ++i) {
            if (proof_terminal(pos).known()) break;
            const MoveList<LEGAL> moves(pos);
            states.emplace_back();
            pos.do_move(moves.begin()[rng.uniform(moves.size())].move, states.back());
        }
        if (i == n && !proof_terminal(pos).known()) return true;
    }
    return false;
}

namespace pretrain_detail {

inline bool fail(std::string* err, const std::string& message) {
    if (err) *err = message;
    return false;
}

// 무작위 정책의 실제 결과. 제한에 도달한 대국은 아직 종국이 아니므로 통째로 폐기한다.
// 한 대국에서 뽑은 샘플의 관점은 매 반수 그 차례인 쪽이고, 거리에는 실제 종국까지 반수를 넣는다.
inline std::vector<train::PackedSample> random_game(uint64_t seed, bool random_material,
                                                 const PretrainConfig& c, bool& capped) {
    util::Rng rng(seed);
    Position pos;
    std::deque<StateInfo> states;
    std::vector<train::PackedSample> rows;
    capped = false;
    if (!pretrain_start_position(rng, pos, states, random_material, c.random_plies_min, c.random_plies_max)) return rows;
    rows.reserve(size_t(c.max_plies));
    int white_result = 0;
    for (int ply = 0;; ++ply) {
        const ProofResult p = proof_terminal(pos);
        if (p.known()) {
            white_result = pos.side_to_move() == WHITE ? p.result : -p.result;
            break;
        }
        if (ply >= c.max_plies) {
            capped = true;
            return {};
        }
        const MoveList<LEGAL> moves(pos);
        auto s = train::pack(pos);
        s.ply = uint16_t(pos.game_ply());
        s.trap = pos.state()->repetition != 0;
        rows.push_back(s);
        const Move m = moves.begin()[rng.uniform(moves.size())].move;
        states.emplace_back();
        pos.do_move(m, states.back());
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i].result = int8_t(rows[i].stm() == WHITE ? white_result : -white_result);
        rows[i].plies_to_end = uint16_t(rows.size() - i);
    }
    // 긴 대국이 자료 전체를 차지하지 않도록 최대 64 포지션을 무작위 비복원 추출.
    // 서로 다른 대국의 같은 보드는 정책의 통계적 승률 학습에 필요한 독립 관측이므로 유지한다.
    for (size_t i = rows.size(); i > 1; --i) std::swap(rows[i - 1], rows[size_t(rng.uniform(i))]);
    if (rows.size() > 64) rows.resize(64);
    return rows;
}

inline bool random_split(const PretrainConfig& c, uint64_t seed, size_t wanted,
                         const ProofKeys* exclude, PretrainData& data,
                         std::vector<train::PackedSample>& out, const std::function<bool()>& stop) {
    constexpr size_t CH = 64;  // 쓰레드 수에 무관한 고정 청크, 합치는 순서는 항상 게임 번호순.
    const size_t attempts = std::max<size_t>(4096, wanted * 20);
    const size_t quota[2] = {(wanted + 1) / 2, wanted / 2};
    size_t got[2] = {};
    for (size_t lo = 0; lo < attempts && out.size() < wanted; lo += CH) {
        if (stop && stop()) return false;
        std::array<std::vector<train::PackedSample>, CH> games;
        std::array<bool, CH> capped{};
        const size_t n = std::min(CH, attempts - lo);
        auto work = [&](int id) {
            for (size_t i = size_t(id); i < n; i += size_t(std::min<int>(c.threads, int(n)))) {
                const size_t idx = lo + i;
                const bool material = (idx & 1) != 0;
                if (got[material] >= quota[material]) continue;
                if (stop && stop()) break;
                games[i] = random_game(seed + uint64_t(idx) * 0x9E3779B97F4A7C15ULL, material, c, capped[i]);
            }
        };
        const int nt = std::min<int>(c.threads, int(n));
        std::vector<std::thread> workers;
        for (int i = 1; i < nt; ++i) workers.emplace_back(work, i);
        work(0);
        for (auto& t : workers) t.join();
        if (stop && stop()) return false;
        for (size_t i = 0; i < n && out.size() < wanted; ++i) {
            const bool material = ((lo + i) & 1) != 0;
            if (got[material] >= quota[material]) continue;
            if (capped[i]) { ++data.capped; continue; }
            if (games[i].empty()) continue;
            size_t before = out.size();
            ProofKeys seen;
            for (const auto& s : games[i]) {
                auto key = proof_board_key(s);
                if ((exclude && exclude->count(key)) || !seen.insert(std::move(key)).second) continue;
                out.push_back(s);
                if (++got[material] == quota[material]) break;
            }
            if (out.size() != before) {
                ++data.games;
                if (material) ++data.random_starts;
                else ++data.opening_starts;
            }
        }
    }
    return out.size() == wanted;
}

// import 형식:
//   tablebase<TAB>FEN<TAB>WDL(-1/0/1)<TAB>반수 또는 ?
//      별도 테이블베이스 스크립트에서 WDL/DTM을 검증한 자료의 신뢰 경계. FEN/수치 다시 검증.
//   mate<TAB>FEN<TAB>최대 메이트 수(1..8)
//      후보만 받는다. 양쪽 모든 합법 응수를 증명한 것만 저장하며 미확정은 건너뛴다.
// 외부 자료에서 평가값·PV·DTZ를 실제 DTM으로 변환하지 않는다.
inline bool read_import(const std::string& path, std::vector<train::PackedSample>& out,
                        const std::function<bool()>& stop, std::string* err) {
    if (path.empty()) return true;
    std::ifstream f(path);
    if (!f) return fail(err, "퍼즐 TSV 열기 실패: " + path);
    std::string line;
    ProofKeys seen;
    size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        if (stop && stop()) return fail(err, "사전학습 자료 생성 중단");
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        std::istringstream in(line);
        std::string type, fen, label, distance, extra;
        if (!std::getline(in, type, '\t') || !std::getline(in, fen, '\t') || !std::getline(in, label, '\t'))
            return fail(err, "퍼즐 TSV 형식 오류: " + std::to_string(lineno));
        Position pos;
        StateInfo si;
        if (!pos.set(fen, si)) return fail(err, "퍼즐 FEN 오류: " + std::to_string(lineno));
        if (proof_terminal(pos).known()) continue;
        auto s = train::pack(pos);
        auto number = [&](const std::string& str, int& n) {
            try { size_t p = 0; n = std::stoi(str, &p); return p == str.size(); }
            catch (...) { return false; }
        };
        int r = 0, d = PRETRAIN_UNKNOWN_PLIES;
        if (type == "tablebase") {
            if (!std::getline(in, distance, '\t') || std::getline(in, extra, '\t')
                || !number(label, r) || r < -1 || r > 1
                || (distance != "?" && (!number(distance, d) || d < 1 || d > 100))
                || (r == 0 && d != PRETRAIN_UNKNOWN_PLIES)
                || (d != PRETRAIN_UNKNOWN_PLIES && (d % 2 != (r == 1 ? 1 : 0))))
                return fail(err, "테이블베이스 레이블 오류: " + std::to_string(lineno));
            if (pos.castling_rights() || pos.rule50_count() != 0 || popcount(pos.pieces()) > 7)
                return fail(err, "테이블베이스 범위 밖: " + std::to_string(lineno));
        } else if (type == "mate") {
            int mate;
            if (std::getline(in, extra, '\t') || !number(label, mate) || mate < 1 || mate > 8)
                return fail(err, "메이트 후보 형식 오류: " + std::to_string(lineno));
            const ProofResult p = prove_position(pos, 2 * mate, 2000000);
            if (!p.known() || p.result == 0) continue;
            r = p.result;
            d = p.plies;
        } else return fail(err, "알 수 없는 퍼즐 자료 원천: " + std::to_string(lineno));
        s.result = int8_t(r);
        s.plies_to_end = uint16_t(d);
        if (seen.insert(proof_board_key(s)).second) out.push_back(s);
        if (out.size() > 2000000) return fail(err, "퍼즐 TSV가 너무 큽니다");
    }
    if (!f.eof()) return fail(err, "퍼즐 TSV 읽기 오류");
    return true;
}

inline bool puzzle_split(const PretrainConfig& c, uint64_t seed, int wanted,
                         const std::vector<train::PackedSample>& imported,
                         const ProofKeys* exclude, PretrainData& data,
                         std::vector<train::PackedSample>& out,
                         const std::function<bool()>& stop) {
    // 외부 자료가 충분해도 최소 1/4은 자체 규칙 증명 자료. 각 결과별로 가져온 뒤 나머지를 증명 자료로 채운다.
    const int importTarget = wanted * 3 / 4;
    const std::array<int, 3> goal = {(importTarget + 2) / 3, importTarget / 3, (importTarget + 1) / 3};
    std::array<int, 3> got{};
    for (const auto& s : imported) {
        const int cl = 1 - s.result;
        if (got[size_t(cl)] >= goal[size_t(cl)] || (exclude && exclude->count(proof_board_key(s)))) continue;
        out.push_back(s);
        ++got[size_t(cl)];
        ++data.imported;
    }
    const int remaining = wanted - int(out.size());
    if (remaining && !generate_proof_batch(seed, remaining, c.max_mate, 1.0, out, nullptr, exclude, stop)) return false;
    for (auto& s : out) {
        s.search_score = 0;  // 예전 할인 스칼라 목표는 더 이상 사용하지 않는다.
        if (s.result == 0) s.plies_to_end = PRETRAIN_UNKNOWN_PLIES;  // 비종국의 무승부 거리는 불명.
    }
    util::Rng rng(seed);
    for (size_t i = out.size(); i > 1; --i) std::swap(out[i - 1], out[size_t(rng.uniform(i))]);
    return true;
}

inline bool valid_sample(const train::PackedSample& s, PretrainKind kind) {
    const int count = popcount(s.occupancy);
    if (count < 2 || count > 32 || s.result < -1 || s.result > 1 || s.rule50 >= 100 || s.has_hce()
        || s.plies_to_end == 0 || (kind == PretrainKind::RANDOM && s.plies_to_end == PRETRAIN_UNKNOWN_PLIES)
        || s.ep_file > 7 || s.trap < 0 || s.trap > 1) return false;
    int kings[2] = {};
    for (int i = 0; i < count; ++i) {
        const Piece pc = s.piece_at_index(i);
        if ((int(pc) & 7) < int(PAWN) || (int(pc) & 7) > int(KING)) return false;
        if (type_of(pc) == KING) ++kings[color_of(pc)];
    }
    return kings[0] == 1 && kings[1] == 1;
}

}  // namespace pretrain_detail

inline bool generate_pretrain_data(PretrainKind kind, const PretrainConfig& c, PretrainData& out,
                                   std::string* err = nullptr, const std::function<bool()>& stop = {}) {
    using namespace pretrain_detail;
    if (kind != PretrainKind::RANDOM && kind != PretrainKind::PUZZLE) return fail(err, "사전학습 자료 유형 오류");
    if (c.samples < 1 || c.samples > (kind == PretrainKind::PUZZLE ? 100000 : 2000000)
        || c.validation < 1 || c.validation > 100000 || c.max_plies < 10 || c.max_plies > 60000
        || c.random_plies_min < 0 || c.random_plies_max < c.random_plies_min || c.random_plies_max > 1000
        || c.max_mate < 1 || c.max_mate > 3 || c.threads < 1 || c.threads > 256)
        return fail(err, "사전학습 자료 설정 범위 오류");
    PretrainData result;
    result.seed = c.seed;
    if (stop && stop()) return fail(err, "사전학습 자료 생성 중단");
    std::vector<train::PackedSample> imported;
    if (kind == PretrainKind::PUZZLE) {
        if (!read_import(c.puzzle_import, imported, stop, err)) return false;
        util::Rng shuffle(c.seed ^ 0x140014ULL);
        for (size_t i = imported.size(); i > 1; --i) std::swap(imported[i - 1], imported[size_t(shuffle.uniform(i))]);
    }
    auto generate = [&](bool validation, const ProofKeys* exclude) {
        auto& rows = validation ? result.validation : result.train;
        const int wanted = validation ? c.validation : c.samples;
        const uint64_t seed = c.seed ^ (validation ? 0x70E5A17D39284AB1ULL : 0xC924129E56AF03B5ULL);
        return kind == PretrainKind::RANDOM
            ? random_split(c, seed, size_t(wanted), exclude, result, rows, stop)
            : puzzle_split(c, seed, wanted, imported, exclude, result, rows, stop);
    };
    if (!generate(true, nullptr)) return fail(err, stop && stop() ? "사전학습 자료 생성 중단" : "검증 자료 생성 한도 초과");
    ProofKeys exclude;
    for (const auto& s : result.validation) exclude.insert(proof_board_key(s));
    if (!generate(false, &exclude)) return fail(err, stop && stop() ? "사전학습 자료 생성 중단" : "학습 자료 생성 한도 초과");
    out = std::move(result);
    return true;
}

// 파일: D4PD, ver=1, kind, seed, 통계 5개, train/val count, 40바이트 레코드, CRC32.
// 게임 분할 및 시드가 파일에 고정되므로 시간 기반 학습의 중단·재개에서 다시 생성하지 않는다.
inline bool save_pretrain_data(const std::string& path, PretrainKind kind, const PretrainData& data,
                               std::string* err = nullptr) {
    using namespace pretrain_detail;
    if (data.train.empty() || data.validation.empty()) return fail(err, "빈 사전학습 자료 저장 불가");
    util::BinWriter b;
    b.bytes("D4PD", 4);
    b.u32(1);
    b.u32(uint32_t(kind));
    b.u64(data.seed);
    b.u64(data.games); b.u64(data.capped); b.u64(data.random_starts); b.u64(data.opening_starts); b.u64(data.imported);
    b.u64(data.train.size()); b.u64(data.validation.size());
    for (const auto* rows : {&data.train, &data.validation}) {
        for (const auto& s : *rows) {
            if (!valid_sample(s, kind)) return fail(err, "사전학습 자료 레이블 오류");
            uint8_t raw[train::PackedSample::BYTES];
            s.write(raw);
            b.bytes(raw, sizeof(raw));
        }
    }
    b.u32(util::crc32(b.data()));
    return util::atomic_save(path, b.data(), false) || fail(err, "사전학습 자료 저장 실패: " + path);
}

inline bool load_pretrain_data(const std::string& path, PretrainKind kind, PretrainData& out,
                               std::string* err = nullptr) {
    using namespace pretrain_detail;
    const int64_t size = util::file_size(path);
    constexpr int64_t header = 4 + 4 + 4 + 8 + 5 * 8 + 2 * 8 + 4;
    if (size < header || size > header + int64_t(2100000) * int64_t(train::PackedSample::BYTES))
        return fail(err, "사전학습 파일 크기 오류: " + path);
    std::vector<uint8_t> bytes;
    if (!util::read_file(path, bytes) || int64_t(bytes.size()) != size)
        return fail(err, "사전학습 파일 읽기 실패: " + path);
    util::BinReader tail(bytes.data() + bytes.size() - 4, 4);
    if (tail.u32() != util::crc32(bytes.data(), bytes.size() - 4))
        return fail(err, "사전학습 파일 CRC 불일치: " + path);
    util::BinReader r(bytes.data(), bytes.size() - 4);
    char magic[4];
    r.bytes(magic, 4);
    if (std::memcmp(magic, "D4PD", 4) || r.u32() != 1 || r.u32() != uint32_t(kind))
        return fail(err, "사전학습 파일 버전/유형 불일치: " + path);
    PretrainData data;
    data.seed = r.u64();
    data.games = r.u64(); data.capped = r.u64(); data.random_starts = r.u64(); data.opening_starts = r.u64(); data.imported = r.u64();
    const uint64_t counts[2] = {r.u64(), r.u64()};
    if (!r.ok() || !counts[0] || counts[0] > 2000000 || !counts[1] || counts[1] > 100000
        || (counts[0] + counts[1]) * train::PackedSample::BYTES != r.remaining())
        return fail(err, "사전학습 파일 레코드 수 오류: " + path);
    int i = 0;
    for (auto* rows : {&data.train, &data.validation}) {
        rows->resize(size_t(counts[i++]));
        for (auto& s : *rows) {
            uint8_t raw[train::PackedSample::BYTES];
            r.bytes(raw, sizeof(raw));
            s.read(raw);
            if (!valid_sample(s, kind)) return fail(err, "사전학습 파일 레이블 오류: " + path);
        }
    }
    if (!r.ok()) return fail(err, "사전학습 파일 잘림: " + path);
    out = std::move(data);
    return true;
}

// test unit zero에서 호출. 쓰레드 독립성, 실제 종국 거리, 분할 격리, 파일 CRC/유형 등을 검증한다.
inline bool pretrain_data_tests(std::ostream& out) {
    bool ok = true;
    auto require = [&](bool c, const char* message) {
        if (!c) { out << "  FAIL pretrain: " << message << '\n'; ok = false; }
    };
    PretrainConfig cfg;
    cfg.samples = 256; cfg.validation = 32; cfg.max_mate = 1;
    PretrainData a, b, puzzle;
    std::string err;
    require(generate_pretrain_data(PretrainKind::RANDOM, cfg, a, &err), "random generation");
    cfg.threads = 3;
    require(generate_pretrain_data(PretrainKind::RANDOM, cfg, b, &err), "parallel random generation");
    require(a.train == b.train && a.validation == b.validation && a.games == b.games, "deterministic threads");
    require(a.random_starts != 0 && a.opening_starts != 0, "both start types");
    require(generate_pretrain_data(PretrainKind::PUZZLE, cfg, puzzle, &err), "puzzle generation");
    for (const auto* data : {&a, &puzzle}) {
        ProofKeys keys;
        for (const auto& row : data->validation) keys.insert(proof_board_key(row));
        for (const auto& row : data->train) {
            require(keys.count(proof_board_key(row)) == 0, "disjoint split");
            Position p;
            StateInfo si;
            require(train::unpack(row, p, si), "unpack");
            require(!proof_terminal(p).known(), "no terminal leakage");
            require(row.result >= -1 && row.result <= 1, "WDL range");
            if (data == &a) require(row.plies_to_end > 0 && row.plies_to_end < PRETRAIN_UNKNOWN_PLIES, "random actual distance");
            else if (row.result == 0) require(row.plies_to_end == PRETRAIN_UNKNOWN_PLIES, "puzzle draw distance unknown");
        }
    }
    // TSV에서 메이트 후보는 다시 증명, 테이블베이스 WDL-only는 거리를 추측하지 않는다.
    const std::string tsv = "runs/.zero_pretrain_import_test.tsv";
    const std::string rows = "tablebase\t7k/6Q1/8/8/8/8/8/K7 b - - 0 1\t0\t?\n"
                             "mate\t2r5/K7/8/1k6/8/8/8/8 b - - 1 1\t2\n"
                             "mate\t" + std::string(StartFEN) + "\t1\n";
    require(util::atomic_save(tsv, std::vector<uint8_t>(rows.begin(), rows.end()), false), "TSV fixture");
    std::vector<train::PackedSample> import_rows;
    require(pretrain_detail::read_import(tsv, import_rows, {}, &err) && import_rows.size() == 2, "import exact proof and WDL");
    if (import_rows.size() == 2) {
        require(import_rows[0].result == 0 && import_rows[0].plies_to_end == PRETRAIN_UNKNOWN_PLIES, "WDL-only import");
        require(import_rows[1].result == 1 && import_rows[1].plies_to_end == 3, "exact imported mate");
    }
    std::remove(tsv.c_str());
    PretrainData aborted = a;
    require(!generate_pretrain_data(PretrainKind::RANDOM, cfg, aborted, &err, [] { return true; })
        && aborted.train == a.train, "cancel preserves output");
    const std::string file = "runs/.zero_pretrain_data_test.bin";
    require(save_pretrain_data(file, PretrainKind::RANDOM, a, &err), "save");
    b = {};
    require(load_pretrain_data(file, PretrainKind::RANDOM, b, &err) && a.train == b.train && a.validation == b.validation
        && a.seed == b.seed && a.games == b.games, "load roundtrip");
    require(!load_pretrain_data(file, PretrainKind::PUZZLE, b, &err), "kind mismatch");
    std::vector<uint8_t> bytes;
    if (util::read_file(file, bytes) && bytes.size() > 10) {
        bytes[10] ^= 1;
        require(util::atomic_save(file, bytes, false), "corrupt fixture");
        require(!load_pretrain_data(file, PretrainKind::RANDOM, b, &err), "CRC rejects");
    }
    std::remove(file.c_str());
    if (ok) out << "  pretrain datasets OK\n";
    return ok;
}

}  // namespace dolus::zero
