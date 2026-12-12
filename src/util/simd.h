// ======================================================================
// Dolus 3.0 — src/util/simd.h
// ======================================================================
// 책임: NNUE용 int16/int32 벡터 연산 래퍼. __ARM_NEON → NEON, __AVX2__ → AVX2, 그 외 스칼라.
//
// 포함할 내용:
//   - #if defined(__ARM_NEON) #include <arm_neon.h> ...
//   - vec_add_i16 / vec_sub_i16 (accumulator 갱신)
//   - screlu_dot(acc, weights) → int32 (출력층)
//   - SIMD_WIDTH 상수
//
// 사용처: eval/nnue_accumulator.h, eval/nnue.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace dolus::util {


// 사용 중인 경로 이름 (진단 출력용)
#if defined(__AVX2__)
#define DOLUS_SIMD_AVX2 1
inline constexpr const char* SIMD_NAME = "avx2";
inline constexpr int SIMD_WIDTH = 16;  // int16 lane 수
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#define DOLUS_SIMD_NEON 1
inline constexpr const char* SIMD_NAME = "neon";
inline constexpr int SIMD_WIDTH = 8;
#else
inline constexpr const char* SIMD_NAME = "scalar";
inline constexpr int SIMD_WIDTH = 1;
#endif

// ---- accumulator 갱신 ------------------------------------------------------
// 단순 루프로 두면 -O3 에서 컴파일러가 목표 ISA 로 자동 벡터화한다(int16 덧셈은 확실히 잡힌다).
inline void vec_copy_i16(int16_t* __restrict dst, const int16_t* __restrict src, int n) {
    for (int i = 0; i < n; ++i) dst[i] = src[i];
}
inline void vec_add_i16(int16_t* __restrict dst, const int16_t* __restrict w, int n) {
    for (int i = 0; i < n; ++i) dst[i] = int16_t(dst[i] + w[i]);
}
inline void vec_sub_i16(int16_t* __restrict dst, const int16_t* __restrict w, int n) {
    for (int i = 0; i < n; ++i) dst[i] = int16_t(dst[i] - w[i]);
}
// dst = src + a - s  (부모 accumulator 에서 기물 1개 이동을 한 번에 반영)
inline void vec_add_sub_i16(int16_t* __restrict dst, const int16_t* __restrict src, const int16_t* __restrict a,
                            const int16_t* __restrict s, int n) {
    for (int i = 0; i < n; ++i) dst[i] = int16_t(src[i] + a[i] - s[i]);
}

// ---- 출력층: Σ clamp(acc,0,qa)² · w ----------------------------------------
// int64 기준 구현 (항상 정확). 망 로드 시 최댓값이 int32 를 넘을 수 있으면 이것을 쓴다.
inline int64_t screlu_dot_i64(const int16_t* acc, const int16_t* w, int n, int qa) {
    int64_t sum = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t c = acc[i] < 0 ? 0 : acc[i] > qa ? qa : acc[i];
        sum += int64_t(c * c) * w[i];
    }
    return sum;
}

// int32 누적 (SIMD). 전제: Σ qa²·|w_i| ≤ INT32_MAX (망 로드 시 검사). n 은 SIMD_WIDTH 의 배수.
inline int32_t screlu_dot_i32(const int16_t* acc, const int16_t* w, int n, int qa) {
#if defined(DOLUS_SIMD_AVX2)
    const __m256i zero = _mm256_setzero_si256(), q = _mm256_set1_epi16(int16_t(qa));
    __m256i s = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 16) {
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
        c = _mm256_min_epi16(_mm256_max_epi16(c, zero), q);
        const __m256i ww = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i clo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c));
        const __m256i chi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c, 1));
        const __m256i wlo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ww));
        const __m256i whi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(ww, 1));
        s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_mullo_epi32(clo, clo), wlo));
        s = _mm256_add_epi32(s, _mm256_mullo_epi32(_mm256_mullo_epi32(chi, chi), whi));
    }
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    return _mm_cvtsi128_si32(r);
#elif defined(DOLUS_SIMD_NEON)
    const int16x8_t zero = vdupq_n_s16(0), q = vdupq_n_s16(int16_t(qa));
    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
    for (int i = 0; i < n; i += 8) {
        const int16x8_t c = vminq_s16(vmaxq_s16(vld1q_s16(acc + i), zero), q);
        const int16x8_t ww = vld1q_s16(w + i);
        const int16x4_t clo = vget_low_s16(c), chi = vget_high_s16(c);
        // c·w (int32) 에 c 를 한 번 더 곱해 c²·w
        s0 = vmlaq_s32(s0, vmull_s16(clo, vget_low_s16(ww)), vmovl_s16(clo));
        s1 = vmlaq_s32(s1, vmull_s16(chi, vget_high_s16(ww)), vmovl_s16(chi));
    }
    const int32x4_t s = vaddq_s32(s0, s1);
#if defined(__aarch64__)
    return vaddvq_s32(s);
#else
    const int32x2_t p = vadd_s32(vget_low_s32(s), vget_high_s32(s));
    return vget_lane_s32(vpadd_s32(p, p), 0);
#endif
#else
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t c = acc[i] < 0 ? 0 : acc[i] > qa ? qa : acc[i];
        sum += c * c * w[i];
    }
    return sum;
#endif
}

}  // namespace dolus::util
