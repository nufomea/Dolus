// ======================================================================
// Dolus 4 — src/test/zero_feature_tests.h
// ======================================================================
// 책임: 절대 색 좌표의 합법 특징, 핀 제외, 특수 수와 증분 캐시 검증.
// 구현 규칙: 헤더 구현, namespace dolus::test, 상대 경로 include.
// ======================================================================
#pragma once

#include <deque>
#include <string>

#include "../zero/features.h"
#include "../core/movegen.h"
#include "../game/random_pos.h"
#include "../util/rng.h"

namespace dolus::test {

inline bool zero_feature_tests(std::string& msg) {
    using namespace core;
    using namespace zero;
    auto equal = [](const Features& a, const Features& b) {
        if (a.slots != b.slots || a.n != b.n || a.rule50 != b.rule50) return false;
        for (int i = 0; i < a.slots; ++i)
            if (a.start[i] != b.start[i] || a.bias[i] != b.bias[i] || a.piece[i] != b.piece[i] || a.square[i] != b.square[i]) return false;
        for (int i = 0; i < a.n; ++i)
            if (a.info[i] != b.info[i] || a.idx[i] != b.idx[i]) return false;
        return true;
    };
    FeatureCache cache;
    int hits = 0, misses = 0;
    auto check_pos = [&](Position& p) {
        const Board b = board_of(p);
        refresh_features(b, cache);
        hits += cache.hits; misses += cache.misses;
        for (int k : {TK_PIECE, TK_SQUARE}) {
            Features a, f;
            extract(b, a, k, FEATURE_MASK, false, &cache);
            extract(b, f, k, FEATURE_MASK);
            if (!equal(a, f)) { msg = "증분 특징: " + p.fen(); return false; }
            Features pack;
            // 종국의 3회 동형 표시에는 trap=2를 사용한다.
            auto row = train::pack(p);
            row.trap = b.threefold ? 2 : b.repeated ? 1 : 0;
            extract(board_of(row), pack, k, FEATURE_MASK);
            if (!equal(f, pack)) { msg = "압축 특징: " + p.fen(); return false; }
            Features ma, mb;
            extract(b, ma, k, FEATURE_MASK, true, &cache);
            extract(b, mb, k, FEATURE_MASK, true);
            if (!equal(ma, mb)) { msg = "반전·증분 특징: " + p.fen(); return false; }
            for (int j = 0; j < f.n; ++j)
                if (!(FEATURE_MASK >> f.info[j] & 1u)) { msg = "비활성 정보"; return false; }
        }
        Bitboard move[64] = {}, cap[64] = {};
        for (const ExtMove& e : MoveList<LEGAL>(p)) {
            const Move m = e.move;
            if (cache.pinned[p.side_to_move()] & square_bb(from_sq(m))) continue;
            (is_capture(m) ? cap[from_sq(m)] : move[from_sq(m)]) |= square_bb(to_sq(m));
        }
        Bitboard us = p.pieces(p.side_to_move());
        while (us) {
            const Square sq = pop_lsb(us);
            const auto& pc = cache.pieces[sq];
            Bitboard targets = p.pieces(~p.side_to_move());
            if (type_of(pc.pc) == PAWN && p.ep_square() != SQ_NONE) targets |= square_bb(p.ep_square());
            if (pc.move != move[sq] || (pc.attack & targets) != cap[sq]) {
                msg = "합법 수 특징: " + p.fen() + " (" + sq_name(sq) + ")";
                return false;
            }
        }
        return true;
    };
    for (const char* fen : {
        StartFEN,
        "4k3/4r3/8/8/8/8/4R3/4K3 w - - 0 1", // 핀된 룩: 핀 방향도 모델 특징에 기록하지 않는다.
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/r4pPK/8/8/8/8 w - f6 0 1", // 앙파상으로 룩의 체크가 열리는 경우
        "4k3/8/8/8/8/8/1n2r3/4K3 w - - 0 1",
        "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1"
    }) {
        StateInfo si;
        Position p;
        if (!p.set(fen, si) || !check_pos(p)) return false;
        if (p.piece_on(SQ_E2) == W_ROOK && (cache.pieces[SQ_E2].move || cache.pieces[SQ_E2].attack)) {
            msg = "핀된 룩 특징"; return false;
        }
    }
    util::Rng rng(91);
    for (int game = 0; game < 20; ++game) {
        Position p;
        std::deque<StateInfo> st(1);
        if (game % 2) p.set(StartFEN, st[0]);
        else if (!game::generate_random_position(rng, game::RandomPosConfig{}, p, st[0])) continue;
        for (int ply = 0; ply < 64; ++ply) {
            if (!check_pos(p)) return false;
            if (ply % 16 == 0 && !p.checkers()) {
                StateInfo ns;
                p.do_null_move(ns);
                if (!check_pos(p)) return false;
                p.undo_null_move();
                if (!check_pos(p)) return false;
            }
            if (ply == 25) {
                cache.clear();
                if (!check_pos(p)) return false;
            }
            const MoveList<LEGAL> list(p);
            if (!list.size()) break;
            const Move m = list.begin()[rng.uniform(list.size())].move;
            st.emplace_back();
            p.do_move(m, st.back());
            // 가지를 되돌려도 기존 캐시에서 정확히 복원되어야 한다.
            if (ply % 8 == 0) {
                if (!check_pos(p)) return false;
                p.undo_move(m);
                if (!check_pos(p)) return false;
                p.do_move(m, st.back());
            }
        }
    }
    if (hits == 0 || misses == 0) { msg = "캐시 재사용 없음"; return false; }
    msg = "증분 특징 재사용=" + std::to_string(hits) + ", 재계산=" + std::to_string(misses);
    return true;
}

}  // namespace dolus::test
