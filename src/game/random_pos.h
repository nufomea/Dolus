// ======================================================================
// Dolus 3.0 — src/game/random_pos.h
// ======================================================================
// 책임: 무작위 합법 포지션 생성기 (DESIGN §6.2).
//
// 포함할 내용:
//   - struct RandomPosConfig { material_profile (UNIFORM/GAME_LIKE/BALANCED), max_material_diff, castling_prob, strict_double_check, double start_mix(기본 0.3) }
//   - chess960_fen(n) (Scharnagl 번호, 518 = 표준), chess960_opening_fen(rng, plies, out) (960 배치 + 무작위 수),
//     random_start_fen (start_mix: 960 시작 + 무작위 8수)
//   - bool generate_random_position(Rng&, const RandomPosConfig&, Position&, StateInfo&)
//   - 거부 조건: 비차례 킹 체크, checkers ≥ 3, 합법수 없음, 기물 불충분, (balanced 프로필) 재료 차 초과. HCE는 사용하지 않음
//   - bool validate_position(const Position&, std::string* why) (테스트용)
//
// 사용처: game/match.h, train/selfplay.h, test/unit_tests.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::game, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

#include "../core/movegen.h"
#include "../util/rng.h"

namespace dolus::game {

using namespace core;


enum class MaterialProfile { UNIFORM, GAME_LIKE, BALANCED };

inline const char* material_profile_name(MaterialProfile m) {
    return m == MaterialProfile::UNIFORM ? "uniform" : m == MaterialProfile::GAME_LIKE ? "game_like" : "balanced";
}
inline bool parse_material_profile(const std::string& s, MaterialProfile& out) {
    if (s == "uniform") out = MaterialProfile::UNIFORM;
    else if (s == "game_like") out = MaterialProfile::GAME_LIKE;
    else if (s == "balanced") out = MaterialProfile::BALANCED;
    else return false;
    return true;
}

struct RandomPosConfig {
    MaterialProfile profile = MaterialProfile::GAME_LIKE;
    int max_material_diff = 300;     // balanced: 쪽별 재료 차 상한 (cp, PieceValue 기준)
    double castling_prob = 0.5;      // 킹·룩이 원래 자리일 때 권리를 줄 확률
    bool strict_double_check = true;  // 불가능한 더블 체크 거부
    double start_mix = 0.3;          // Chess960 시작 배치 + 짧은 무작위 오프닝 비율 (나머지는 무작위 포지션)
    double promo_prob = 0.05;        // 추가(프로모션) 기물을 붙일 확률
};

// 쪽별 기물 수 [PAWN..QUEEN]
struct SideMaterial {
    int n[PIECE_TYPE_NB] = {};
    int value() const {
        int v = 0;
        for (int pt = PAWN; pt <= QUEEN; ++pt) v += n[pt] * PieceValue[pt];
        return v;
    }
};

namespace detail {

inline void pick_material(util::Rng& rng, const RandomPosConfig& cfg, SideMaterial side[2]) {
    static const int standard[PIECE_TYPE_NB] = {0, 8, 2, 2, 2, 1, 0};
    if (cfg.profile == MaterialProfile::UNIFORM) {
        for (int c = 0; c < 2; ++c) {
            side[c].n[PAWN] = int(rng.uniform(9));
            for (int pt = KNIGHT; pt <= QUEEN; ++pt) side[c].n[pt] = int(rng.uniform(uint64_t(standard[pt] + 1)));
        }
    } else {
        // 진행도 t: 0 = 시작에 가까움, 1 = 거의 빈 판. 두 쪽이 같은 t 를 공유해 실제 게임처럼 비슷하게 줄어든다
        const double t = rng.real01();
        for (int c = 0; c < 2; ++c) {
            for (int pt = PAWN; pt <= QUEEN; ++pt) {
                const double keep = pt == PAWN ? 1.0 - 0.7 * t : 1.0 - 0.9 * t;
                int k = 0;
                for (int i = 0; i < standard[pt]; ++i) k += rng.real01() < keep;
                side[c].n[pt] = k;
            }
        }
    }
    // 프로모션 기물: 쪽별 추가 Q/R/B/N 수 ≤ 8 − 폰 수, 전체 ≤ 16
    for (int c = 0; c < 2; ++c) {
        int extra = 0;
        while (rng.real01() < cfg.promo_prob && extra < 8 - side[c].n[PAWN]) {
            const int pt = KNIGHT + int(rng.uniform(4));
            ++side[c].n[pt];
            ++extra;
        }
        int total = 1;
        for (int pt = PAWN; pt <= QUEEN; ++pt) total += side[c].n[pt];
        while (total > 16) {  // 넘치면 폰부터 줄인다
            for (int pt = PAWN; pt <= QUEEN && total > 16; ++pt)
                if (side[c].n[pt] > 0) { --side[c].n[pt]; --total; }
        }
    }
}

// 더블 체크가 실제 게임에서 나올 수 있는가 (엄격 모드).
// 더블 체크는 항상 "움직인 기물 + 그 기물이 비켜 열린 슬라이더" 이므로 최소 하나는 슬라이더여야 하고,
// 두 슬라이더가 같은 종류의 직선(둘 다 대각선이거나 둘 다 직선)으로 동시에 걸 수는 없다(프로모션 제외 무시).
inline bool possible_double_check(const Position& pos) {
    Bitboard b = pos.checkers();
    const Square s1 = pop_lsb(b), s2 = lsb(b);
    const PieceType a = type_of(pos.piece_on(s1)), c = type_of(pos.piece_on(s2));
    auto slider = [](PieceType p) { return p == BISHOP || p == ROOK || p == QUEEN; };
    if (!slider(a) && !slider(c)) return false;
    if (a == PAWN && c == PAWN) return false;
    if ((a == BISHOP && c == BISHOP) || (a == ROOK && c == ROOK)) return false;
    return true;
}

}  // namespace detail

// 무작위 합법 포지션 하나를 만들어 pos 에 설정한다 (DESIGN §6.2). 반환: 성공 여부(시도 상한 초과 시 false)
inline bool generate_random_position(util::Rng& rng, const RandomPosConfig& cfg, Position& pos, StateInfo& si,
                                     int maxAttempts = 10000) {
    for (int attempt = 0; attempt < maxAttempts; ++attempt) {
        SideMaterial side[2];
        detail::pick_material(rng, cfg, side);
        if (cfg.profile == MaterialProfile::BALANCED && std::abs(side[0].value() - side[1].value()) > cfg.max_material_diff)
            continue;

        Piece board[64] = {};
        // 킹 (인접 금지)
        const Square wk = Square(rng.uniform(64));
        Square bk;
        do bk = Square(rng.uniform(64));
        while (bk == wk || (std::abs(file_of(bk) - file_of(wk)) <= 1 && std::abs(rank_of(bk) - rank_of(wk)) <= 1));
        board[wk] = W_KING;
        board[bk] = B_KING;
        bool ok = true;
        for (int c = 0; c < 2 && ok; ++c)
            for (int pt = PAWN; pt <= QUEEN && ok; ++pt)
                for (int i = 0; i < side[c].n[pt]; ++i) {
                    int tries = 0;
                    Square s;
                    do {
                        s = Square(rng.uniform(64));
                        ++tries;
                    } while ((board[s] != NO_PIECE || (pt == PAWN && (rank_of(s) == 0 || rank_of(s) == 7))) && tries < 200);
                    if (tries >= 200) { ok = false; break; }
                    board[s] = make_piece(Color(c), PieceType(pt));
                }
        if (!ok) continue;

        const Color stm = Color(rng.uniform(2));
        // 캐슬링: 킹과 해당 룩이 원래 자리에 있을 때만 확률 p
        std::string castle;
        auto maybe = [&](Square k, Piece kp, Square r, Piece rp, char ch) {
            if (board[k] == kp && board[r] == rp && rng.real01() < cfg.castling_prob) castle += ch;
        };
        maybe(SQ_E1, W_KING, SQ_H1, W_ROOK, 'K');
        maybe(SQ_E1, W_KING, SQ_A1, W_ROOK, 'Q');
        maybe(SQ_E8, B_KING, SQ_H8, B_ROOK, 'k');
        maybe(SQ_E8, B_KING, SQ_A8, B_ROOK, 'q');
        if (castle.empty()) castle = "-";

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
        fen += stm == WHITE ? " w " : " b ";
        fen += castle + " - 0 1";
        if (!pos.set(fen, si)) continue;  // 비차례 킹 체크 등은 set 이 거부한다
        if (popcount(pos.checkers()) >= 3) continue;
        if (popcount(pos.checkers()) == 2 && cfg.strict_double_check && !detail::possible_double_check(pos)) continue;
        if (pos.has_insufficient_material()) continue;
        if (!has_legal_move(pos)) continue;
        return true;
    }
    return false;
}

// 생성된 포지션이 규칙을 만족하는가 (test random-pos)
inline bool validate_position(const Position& pos, const RandomPosConfig& cfg, std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m + " : " + pos.fen();
        return false;
    };
    std::string err;
    if (!pos.pos_is_ok(&err)) return fail("내부 상태 " + err);
    if (popcount(pos.checkers()) >= 3) return fail("checkers ≥ 3");
    if (!has_legal_move(pos)) return fail("합법수 없음");
    if (pos.has_insufficient_material()) return fail("기물 불충분");
    if (pos.pieces(PAWN) & (Rank1BB | Rank8BB)) return fail("1·8랭크 폰");
    for (Color c : {WHITE, BLACK}) {
        int extra = std::max(0, pos.count(c, KNIGHT) - 2) + std::max(0, pos.count(c, BISHOP) - 2)
                  + std::max(0, pos.count(c, ROOK) - 2) + std::max(0, pos.count(c, QUEEN) - 1);
        if (extra > 8 - pos.count(c, PAWN)) return fail("프로모션 기물 수 초과");
        if (popcount(pos.pieces(c)) > 16) return fail("기물 16개 초과");
    }
    const Square wk = pos.king_square(WHITE), bk = pos.king_square(BLACK);
    if (std::abs(file_of(wk) - file_of(bk)) <= 1 && std::abs(rank_of(wk) - rank_of(bk)) <= 1) return fail("킹 인접");
    if (pos.ep_square() != SQ_NONE) return fail("앙파상 칸");
    (void)cfg;
    return true;
}

// Chess960 시작 배치 번호 n (0~959, Scharnagl 번호; 518 = 표준 배치) → FEN.
// 비숍은 서로 다른 색 칸, 킹은 두 룩 사이. 캐슬링 권리는 X-FEN KQkq (룩이 2개뿐이라 바깥 룩 = 캐슬링 룩)
inline std::string chess960_fen(int n) {
    char rank[8] = {};
    auto place_nth_empty = [&](int k, char pc) {
        for (int f = 0; f < 8; ++f)
            if (!rank[f] && k-- == 0) {
                rank[f] = pc;
                return;
            }
    };
    n = ((n % 960) + 960) % 960;
    rank[2 * (n % 4) + 1] = 'B';  // 밝은 칸 비숍 (b, d, f, h)
    n /= 4;
    rank[2 * (n % 4)] = 'B';      // 어두운 칸 비숍 (a, c, e, g)
    n /= 4;
    place_nth_empty(n % 6, 'Q');
    n /= 6;
    static const int knights[10][2] = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {1, 3}, {1, 4}, {2, 3}, {2, 4}, {3, 4}};
    place_nth_empty(knights[n][1], 'N');  // 뒤쪽 먼저 놓아야 앞쪽 번호가 바뀌지 않는다
    place_nth_empty(knights[n][0], 'N');
    place_nth_empty(0, 'R');
    place_nth_empty(0, 'K');
    place_nth_empty(0, 'R');
    std::string white(rank, 8), black = white;
    for (char& c : black) c = char(std::tolower(static_cast<unsigned char>(c)));
    return black + "/pppppppp/8/8/8/8/PPPPPPPP/" + white + " w KQkq - 0 1";
}

// 학습 시작 포지션: start_mix 확률로 Chess960 시작 배치(960개 중 무작위, 표준 포함) + 무작위 오프닝(plies 수),
// 아니면 무작위 합법 포지션. FEN 반환
// Chess960 시작 배치(960개 중 무작위) + 무작위 합법수 plies 개. 도중에 게임이 끝나면 같은 배치로 다시 시도.
// 실패(극히 드묾)하면 false.
inline bool chess960_opening_fen(util::Rng& rng, int plies, std::string& out) {
    std::vector<StateInfo> st(size_t(std::max(0, plies)) + 1);
    Position pos;
    const std::string start = chess960_fen(int(rng.uniform(960)));
    for (int attempt = 0; attempt < 100; ++attempt) {
        pos.set(start, st[0]);
        bool ok = true;
        for (int i = 0; i < plies; ++i) {
            MoveList<LEGAL> ml(pos);
            if (ml.size() == 0) { ok = false; break; }
            pos.do_move(ml.begin()[rng.uniform(ml.size())].move, st[size_t(i) + 1]);
        }
        if (ok && has_legal_move(pos)) {
            out = pos.fen();
            return true;
        }
    }
    return false;
}

// 학습 게임의 시작 포지션: 확률 start_mix 로 "Chess960 배치 + 무작위 openingPlies 수", 나머지는 무작위 합법 포지션
inline std::string random_start_fen(util::Rng& rng, const RandomPosConfig& cfg, int openingPlies = 8) {
    if (cfg.start_mix > 0 && rng.real01() < cfg.start_mix) {
        std::string fen;
        if (chess960_opening_fen(rng, openingPlies, fen)) return fen;
    }
    StateInfo si;
    Position pos;
    if (!generate_random_position(rng, cfg, pos, si)) return StartFEN;
    return pos.fen();
}

}  // namespace dolus::game
