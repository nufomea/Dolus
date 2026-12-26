// ======================================================================
// Dolus 4 — src/zero/proofs.h
// ======================================================================
// 책임: 엔진 평가 없이 규칙만으로 승·무·패가 증명된 지도학습 자료 생성.
//   - prove_position(): 제한 깊이의 삼값(승·무·패) + 미증명 완전합법수 탐색.
//   - generate_proof_batch(): 소량 기물 배치에서 시작해 모든 증명된 자식과
//     부모의 차례 기준 WDL 및 최단 승리/최장 저항 수를 기록한다.
// 깊이·노드 제한에 걸린 미증명 상태는 무승부가 아니며 학습에서 제외한다.
// 정확한 증명 탐색은 지도학습 자료 생성에 사용한다. 실제 대국은 별도 MCTS로 진행한다.
// ======================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <functional>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "../core/movegen.h"
#include "../train/dataformat.h"
#include "../util/rng.h"

namespace dolus::zero {

using namespace core;

struct ProofResult {
    static constexpr int UNKNOWN = 2;
    int result = UNKNOWN;  // 차례 기준: 승 +1, 무 0, 패 -1, 미증명 2
    int plies = 0;        // 승자는 최소, 패자는 최대의 종국까지 남은 반수. 무승부는 0
    bool known() const { return result != UNKNOWN; }
};

// 깊이 제한에서 망 평가로 보충하지 않는다. 체크메이트 우선, 그 뒤 실제 대국과 같은 무승부 규칙.
inline ProofResult proof_terminal(const Position& pos) {
    if (!has_legal_move(pos)) return {pos.checkers() ? -1 : 0, 0};
    if (pos.rule50_reached() || pos.has_insufficient_material() || pos.is_threefold()) return {0, 0};
    return {};
}

namespace proof_detail {

// 노드 제한은 미증명 깊이 제한과 다르다. 탐색 도중 예산 고갈 시 더 빠른 메이트를 놓쳤을 수도
// 있으므로 그 호출 전체의 결과를 버린다. 해시를 쓰지 않아 반복·50수 이력을 보존한다.
inline ProofResult solve(Position& pos, int depth, int& budget, bool& exhausted) {
    if (budget <= 0) {
        exhausted = true;
        return {};
    }
    --budget;
    if (depth <= 0) return proof_terminal(pos);
    const MoveList<LEGAL> moves(pos);
    if (!moves.size()) return {pos.checkers() ? -1 : 0, 0};
    if (pos.rule50_reached() || pos.has_insufficient_material() || pos.is_threefold()) return {0, 0};

    const bool bareKing = pos.pieces(pos.side_to_move()) == pos.pieces(pos.side_to_move(), KING);
    int win = std::numeric_limits<int>::max(), loss = 0;
    bool draw = false, allKnown = true;
    // 체크 수를 먼저 검증한다. 승리 수를 찾으면 이미 증명된 메이트보다 빠른 수만 필요하다.
    // 깊이 1에서조차 스테일메이트와 기물 불충분 가능성이 있으므로 나머지 수를 전부 검사한다.
    for (bool checks : {true, false}) {
        for (const ExtMove& e : moves) {
            if (pos.gives_check(e.move) != checks) continue;
            int childDepth = depth - 1;
            if (win != std::numeric_limits<int>::max())
                childDepth = std::min(childDepth, win - 2);
            StateInfo si;
            pos.do_move(e.move, si);
            const ProofResult p = solve(pos, childDepth, budget, exhausted);
            pos.undo_move(e.move);
            if (exhausted) return {};
            if (!p.known()) allKnown = false;
            else if (p.result == -1) {
                win = std::min(win, p.plies + 1);
                if (win == 1) return {1, win};  // 이보다 빠른 승리는 불가능
            } else if (p.result == 0) {
                draw = true;
                // 맨 킹은 상대 킹을 체크할 수 없다. 무승부 보장 수가 있으면
                // 다른 수가 미증명이어도 이 포지션은 정확히 무승부다.
                if (bareKing) return {0, 0};
            } else loss = std::max(loss, p.plies + 1);
        }
    }
    if (win != std::numeric_limits<int>::max()) return {1, win};
    if (!allKnown) return {};
    return draw ? ProofResult{0, 0} : ProofResult{-1, loss};
}


// 생성하는 위치의 최소 조건: 비차례 킹 체크 금지, 인접 킹 금지, 폰 마지막 랭크 금지.
// 불가능한 배치를 proof 대상으로 삼지 않도록 Position::set() 검증도 다시 거친다.
inline bool make_position(util::Rng& rng, bool draw, Position& pos, StateInfo& si) {
    Piece board[64] = {};
    const Color strong = Color(rng.uniform(2)), weak = ~strong;
    // 메이트 자료는 적은 기물로 시작하되 가장자리/가까운 킹을 자주 뽑아 계산 낭비를 줄인다.
    // 평가 점수나 특정 수순 정답은 사용하지 않는다.
    Square wk = Square(rng.uniform(64)), sk = Square(rng.uniform(64));
    if (!draw && rng.uniform(4)) {
        const int edge = int(rng.uniform(4)), along = int(rng.uniform(8));
        wk = edge == 0 ? make_square(along, 0) : edge == 1 ? make_square(along, 7)
           : edge == 2 ? make_square(0, along) : make_square(7, along);
    }
    if (!draw && rng.uniform(4)) {
        const int f = file_of(wk) + int(rng.uniform(9)) - 4;
        const int r = rank_of(wk) + int(rng.uniform(9)) - 4;
        if (f >= 0 && f < 8 && r >= 0 && r < 8) sk = make_square(f, r);
    }
    if (distance(wk, sk) < 2 || (draw && distance(wk, sk) < 3)) return false;
    board[wk] = make_piece(weak, KING);
    board[sk] = make_piece(strong, KING);
    if (draw) {
        // 맨 킹이 인접한 상대 장거리 기물을 잡아 무승부를 만들 수 있는 후보.
        // 실제 캡처의 합법성과 잔여 기물 불충분 여부는 탐색으로만 확인한다.
        Bitboard n = attacks_bb<KING>(wk, 0);
        for (int i = int(rng.uniform(popcount(n))); i > 0; --i) pop_lsb(n);
        const Square sq = lsb(n);
        if (!board[sq]) board[sq] = make_piece(strong, rng.uniform(2) ? QUEEN : ROOK);
    } else {
        const Square sq = Square(rng.uniform(64));
        if (board[sq]) return false;
        board[sq] = make_piece(strong, rng.uniform(2) ? ROOK : QUEEN);
    }
    // 서로 다른 전술과 방어 기물을 포함한다. 무승부 후보에서는 장거리 기물을 잡고
    // 기물 불충분이 되는 상황을 위해 상대 비숍/나이트 한 개를 추가할 수 있다.
    const int extra = draw ? int(rng.uniform(2)) : (rng.uniform(4) ? int(rng.uniform(3)) : 3 + int(rng.uniform(3)));
    for (int i = 0; i < extra; ++i) {
        const Square sq = Square(rng.uniform(64));
        if (board[sq]) continue;
        const PieceType pt = draw ? PieceType(KNIGHT + rng.uniform(2)) : PieceType(PAWN + rng.uniform(5));
        if (pt == PAWN && (rank_of(sq) == 0 || rank_of(sq) == 7)) continue;
        board[sq] = make_piece(draw || rng.uniform(4) ? strong : weak, pt);
    }
    const Color stm = draw ? weak : Color(rng.uniform(2));
    std::string fen;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            const Piece pc = board[make_square(f, r)];
            if (!pc) { ++empty; continue; }
            if (empty) { fen += char('0' + empty); empty = 0; }
            fen += " PNBRQK  pnbrqk"[pc];
        }
        if (empty) fen += char('0' + empty);
        if (r) fen += '/';
    }
    fen += stm == WHITE ? " w - - 0 1" : " b - - 0 1";
    if (!pos.set(fen, si) || popcount(pos.checkers()) > 1) return false;
    return !proof_terminal(pos).known();
}

}  // namespace proof_detail

// 외부 테스트/검증에서도 사용할 수 있는 제한된 정확 증명. 노드 예산 소진은 미증명으로 반환된다.
inline ProofResult prove_position(Position& pos, int max_plies, int max_nodes = 20000) {
    bool exhausted = false;
    if (max_plies < 0 || max_plies > 16 || max_nodes <= 0) return {};
    return proof_detail::solve(pos, max_plies, max_nodes, exhausted);
}

using ProofKeys = std::unordered_set<std::string>;

// 좌우 반전은 학습 증강으로 사용한다. 색 교환+상하 반전도 상대 관점에서 같은
// 문제이므로 한 키로 묶는다. 50수 차이만 나는 위치도 학습/검증 겹침을 막는다.
// 생성기는 캐슬링 없는 판만 만들지만 캐슬링 권리가 있다면 반전은 하지 않는다.
inline std::string proof_board_key(const train::PackedSample& s) {
    std::array<std::string, 4> keys;
    for (std::string& k : keys) k.resize(67, '\0');
    Bitboard b = s.occupancy;
    for (int i = 0; b; ++i) {
        const Square sq = pop_lsb(b);
        const Piece pc = s.piece_at_index(i);
        const char flipped = char(make_piece(~color_of(pc), type_of(pc)));
        keys[0][size_t(sq)] = keys[1][size_t(int(sq) ^ 7)] = char(pc);
        keys[2][size_t(int(sq) ^ 56)] = keys[3][size_t(int(sq) ^ 63)] = flipped;
    }
    keys[0][64] = keys[1][64] = char(s.stm());
    keys[2][64] = keys[3][64] = char(~s.stm());
    for (std::string& k : keys) k[65] = char(s.castling());
    keys[0][66] = keys[2][66] = s.has_ep() ? char(s.ep_file + 1) : 0;
    keys[1][66] = keys[3][66] = s.has_ep() ? char(8 - s.ep_file) : 0;
    return s.castling() ? keys[0] : *std::min_element(keys.begin(), keys.end());
}

struct ProofStats {
    int attempts = 0, roots = 0, unknown = 0;
    uint64_t nodes = 0;
    int child_samples = 0;
    std::array<int, 9> material{};  // 판의 전체 기물 수(킹 포함), 마지막은 8개 이상
    std::array<int, 3> wdl{};  // 승, 무, 패
    std::array<int, 7> mate_plies{};  // 0 은 무승부
};

// 개수 목표는 승·무·패가 가능한 한 같게 배분한다. 자식 중 증명된 것만 학습 후보로
// 모으며, 모델이 사용하지 않는 종국 위치는 빼고 중복과 지도/검증 겹침도 제거한다.
// max_mate 는 이기는 쪽의 수(반수 아님): n=2이면 최대 4반수(패자 차례 포함)를 검사한다.
// 실패 시 원래 out 은 그대로 남는다.
inline bool generate_proof_batch(uint64_t seed, int count, int max_mate, double gamma,
                                 std::vector<train::PackedSample>& out, ProofStats* stats = nullptr,
                                 const ProofKeys* exclude = nullptr, const std::function<bool()>& stop = {}) {
    if (count < 1 || count > 100000 || max_mate < 1 || max_mate > 3 || !std::isfinite(gamma) || gamma <= 0 || gamma > 1)
        return false;
    util::Rng rng(seed);
    ProofStats local;
    ProofKeys seen;
    for (const train::PackedSample& s : out) seen.insert(proof_board_key(s));
    std::vector<train::PackedSample> got;
    got.reserve(size_t(count));
    const std::array<int, 3> goal = {(count + 2) / 3, count / 3, (count + 1) / 3};
    const int depth = 2 * max_mate;
    auto add = [&](Position& pos, const ProofResult& p, bool fromChild = false) {
        if (!p.known()) { ++local.unknown; return; }
        const int cl = 1 - p.result;
        if (local.wdl[size_t(cl)] >= goal[size_t(cl)] || proof_terminal(pos).known()) return;
        train::PackedSample s = train::pack(pos);
        std::string key = proof_board_key(s);
        if ((exclude && exclude->count(key)) || !seen.insert(std::move(key)).second) return;
        s.trap = pos.state()->repetition != 0;
        s.result = int8_t(p.result);
        s.plies_to_end = uint16_t(p.plies);
        s.search_score = int16_t(std::lround(p.result * std::pow(gamma, p.plies) * 32000.0));
        got.push_back(s);
        local.child_samples += fromChild;
        ++local.material[size_t(std::min(8, popcount(pos.pieces())))];
        ++local.wdl[size_t(cl)];
        ++local.mate_plies[size_t(p.plies)];
    };
    const int maxAttempts = std::max(2048, count * 32);
    // 한 후보 수당 독립 예산: 어려운 정답 한 개 때문에 전체 사전학습이 멈추지 않게 한다.
    constexpr int childBudget = 8000;
    while (int(got.size()) < count && local.attempts < maxAttempts) {
        if (stop && stop()) return false;
        ++local.attempts;
        const bool wantDraw = local.wdl[1] < goal[1]
            && ((local.wdl[0] >= goal[0] && local.wdl[2] >= goal[2]) || rng.uniform(3) == 0);
        Position pos;
        StateInfo root;
        if (!proof_detail::make_position(rng, wantDraw, pos, root)) continue;
        ++local.roots;
        const MoveList<LEGAL> moves(pos);
        int win = std::numeric_limits<int>::max(), loss = 0;
        bool draw = false, allKnown = true, exhaustedAny = false;
        for (const ExtMove& e : moves) {
            StateInfo child;
            pos.do_move(e.move, child);
            int budget = childBudget;
            bool exhausted = false;
            const ProofResult p = proof_detail::solve(pos, depth - 1, budget, exhausted);
            local.nodes += childBudget - budget;
            add(pos, p, true);
            pos.undo_move(e.move);
            exhaustedAny |= exhausted;
            if (!p.known()) allKnown = false;
            else if (p.result == -1) win = std::min(win, p.plies + 1);
            else if (p.result == 0) draw = true;
            else loss = std::max(loss, p.plies + 1);
        }
        if (win != std::numeric_limits<int>::max() && (!exhaustedAny || win == 1)) add(pos, {1, win});
        else if (allKnown) add(pos, draw ? ProofResult{0, 0} : ProofResult{-1, loss});
        else if (draw && pos.pieces(pos.side_to_move()) == pos.pieces(pos.side_to_move(), KING))
            add(pos, {0, 0});
    }
    if (stats) *stats = local;
    if (int(got.size()) != count) return false;
    // 계급별 순서를 섞어 고정 시드로도 편향된 배치 순서가 생기지 않도록 한다.
    for (size_t i = got.size(); i > 1; --i) std::swap(got[i - 1], got[size_t(rng.uniform(i))]);
    out.insert(out.end(), got.begin(), got.end());
    return true;
}

// test unit zero 에서 호출할 규칙 증명·자료 일관성 테스트.
inline bool proof_tests(std::ostream& out) {
    bool ok = true;
    auto require = [&](bool condition, const char* what) {
        if (!condition) { out << "  FAIL proof: " << what << '\n'; ok = false; }
    };
    Position pos;
    StateInfo si;
    require(pos.set("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", si), "mate FEN");
    require(!prove_position(pos, 0).known(), "horizon is not draw");
    ProofResult p = prove_position(pos, 1);
    require(p.result == 1 && p.plies == 1, "mate in one");
    require(pos.set("2r5/K7/8/1k6/8/8/8/8 b - - 1 1", si), "mate two FEN");
    require(!prove_position(pos, 1).known(), "no faster mate");
    p = prove_position(pos, 3);
    require(p.result == 1 && p.plies == 3, "mate in two exactly");
    const std::string key = proof_board_key(train::pack(pos));
    require(pos.set(Position::flip_fen(pos.fen()), si), "flip color FEN");
    require(proof_board_key(train::pack(pos)) == key, "color symmetry key");
    require(pos.set("5r2/7K/8/6k1/8/8/8/8 b - - 1 1", si), "mirror FEN");
    require(proof_board_key(train::pack(pos)) == key, "file symmetry key");
    require(pos.set("8/8/1R5k/8/6K1/8/R7/8 b - - 0 1", si), "forced loss FEN");
    require(!prove_position(pos, 2).known(), "defender can delay");
    p = prove_position(pos, 4);
    require(p.result == -1 && p.plies == 4, "longest resistance");
    require(pos.set("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", si), "stalemate FEN");
    p = prove_position(pos, 0);
    require(p.result == 0, "stalemate");
    require(pos.set("7k/6Q1/6K1/8/8/8/8/8 b - - 100 1", si), "checkmate FEN");
    p = prove_position(pos, 0);
    require(p.result == -1 && p.plies == 0, "mate precedes 50-move rule");
    require(pos.set("7k/6Q1/8/8/8/8/8/K7 b - - 0 1", si), "bare king draw FEN");
    require(!proof_terminal(pos).known(), "draw is nonterminal");
    p = prove_position(pos, 1);
    require(p.result == 0, "bare king can capture and cannot win");
    require(pos.set(StartFEN, si), "start FEN");
    require(!prove_position(pos, 4, 1).known(), "node budget exhaustion is unknown");
    std::vector<train::PackedSample> samples, again, heldout;
    ProofStats stats;
    require(generate_proof_batch(23, 96, 2, 0.995, samples, &stats), "balanced generation");
    require(stats.wdl == std::array<int, 3>{32, 32, 32}, "balanced exact quotas");
    require(generate_proof_batch(23, 96, 2, 0.995, again), "deterministic generation");
    require(samples == again, "identical seed");
    ProofKeys keys;
    for (const auto& s : samples) {
        require(keys.insert(proof_board_key(s)).second, "unique boards");
        require(pos.set(train::sample_fen(s), si), "sample FEN");
        require(!proof_terminal(pos).known(), "nonterminal sample");
        p = prove_position(pos, 4, 500000);
        require(p.result == s.result && p.plies == s.plies_to_end, "sample proof reproducible");
        require(s.search_score == std::lround(s.result * std::pow(.995, s.plies_to_end) * 32000), "discounted exact outcome");
    }
    require(generate_proof_batch(23, 24, 2, 0.995, heldout, nullptr, &keys), "disjoint generation");
    for (const auto& s : heldout) require(!keys.count(proof_board_key(s)), "heldout overlap");
    if (ok) out << "  exact proof curriculum OK\n";
    return ok;
}

}  // namespace dolus::zero
