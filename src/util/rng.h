// ======================================================================
// Dolus 3.0 — src/util/rng.h
// ======================================================================
// 책임: 결정적 PRNG(xoshiro256**). 상태를 직렬화할 수 있어 학습 이어하기 시 난수열을 그대로 복원.
//
// 포함할 내용:
//   - struct Rng { uint64_t s[4]; next(), uniform(n), real01(), seed(x), jump() }
//   - Rng::State save/load (checkpoint용)
//
// 사용처: core/bitboard.h(매직 탐색), core/zobrist.h, search/root_select.h, game/random_pos.h, train/*
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

namespace dolus::util {

// xoshiro256** (Blackman & Vigna). 시드는 splitmix64로 확장한다.
class Rng {
public:
    struct State {
        uint64_t s[4];
    };

    explicit Rng(uint64_t seedValue = 0x9E3779B97F4A7C15ULL) { seed(seedValue); }

    void seed(uint64_t x) {
        for (uint64_t& v : st_.s) {
            x += 0x9E3779B97F4A7C15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            v = z ^ (z >> 31);
        }
    }

    uint64_t next() {
        uint64_t* s = st_.s;
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // 비트가 드문 난수 (매직 넘버 탐색용)
    uint64_t sparse() { return next() & next() & next(); }

    // [0, n) 균등 정수 (n == 0 이면 0)
    uint64_t uniform(uint64_t n) {
        if (n == 0)
            return 0;
#if defined(__SIZEOF_INT128__)
        __extension__ typedef unsigned __int128 u128;  // 64비트 플랫폼: 곱셈 상위 64비트 (편향 없음에 가까움)
        return static_cast<uint64_t>((static_cast<u128>(next()) * n) >> 64);
#else
        return next() % n;  // 32비트 ARM 등 __int128 미지원 환경
#endif
    }

    // [0, 1) 실수
    double real01() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

    State save() const { return st_; }
    void load(const State& s) { st_ = s; }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    State st_{};
};

}  // namespace dolus::util
