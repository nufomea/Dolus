// ======================================================================
// Dolus 3.1 — src/eval/nnue_arch.h
// ======================================================================
// 책임: NNUE 구조 상수와 파일 헤더 정의.
//
// 포함할 내용:
//   - constexpr int PSQ_FEATURES = 768, EXTRA_FEATURES = 12 (castling 4 + ep 8), INPUTS = 780
//   - constexpr int HIDDEN = 256, HIDDEN_SMALL = 128 (망 타입 H256·H128), QA = 255, QB = 64, SCALE = 400
//   - NNUE_MAGIC "DLS3NNUE", NNUE_VERSION, arch_hash()
//   - 학습 단위: 망 출력 1.0 = 100cp
//
// 사용처: eval/nnue_features.h, train/float_net.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cstdint>

#include "../core/types.h"

namespace dolus::eval {


constexpr int PSQ_FEATURES = 768;    // 12 기물 × 64 칸
constexpr int CASTLING_FEATURES = 4;  // 우리 K, 우리 Q, 상대 K, 상대 Q
constexpr int EP_FEATURES = 8;        // 앙파상 파일
constexpr int EXTRA_FEATURES = CASTLING_FEATURES + EP_FEATURES;
constexpr int INPUTS = PSQ_FEATURES + EXTRA_FEATURES;  // 780
constexpr int HIDDEN = 256;        // 은닉 크기의 최대값 (H256 타입). 배열은 이 크기로 잡는다
constexpr int HIDDEN_SMALL = 128;  // H128 타입
// 지원하는 은닉 크기는 두 타입뿐이다. 계산 커널은 H 를 컴파일 타임 상수로 받아 루프 길이가 고정된다 (nnue_accumulator.h)
constexpr bool valid_hidden(int h) { return h == HIDDEN || h == HIDDEN_SMALL; }
constexpr int QA = 255;    // Feature Transformer 양자화 배율
constexpr int QB = 64;     // 출력 가중치 양자화 배율
constexpr int SCALE = 400;  // 기본 출력 배율 (파일 헤더 값이 실제로 쓰인다)

// 한 관점에서 동시에 활성화될 수 있는 특징 수의 상한 (기물 32 + 캐슬링 4 + 앙파상 1)
constexpr int MAX_ACTIVE = 32 + CASTLING_FEATURES + 1;

constexpr char NNUE_MAGIC[8] = {'D', 'L', 'S', '3', 'N', 'N', 'U', 'E'};
constexpr uint32_t NNUE_VERSION = 3;  // v3 (3.1): H128·H256 두 타입, 출력 1개. 이전 형식은 읽지 않는다

// 구조 식별값: 입력 크기, 활성화, 출력 결합 방식을 FNV-1a 로 섞는다 (은닉 크기는 헤더의 H).
// 구조가 바뀌면 값이 달라져 맞지 않는 망 파일을 거부한다.
constexpr uint32_t fnv1a(const char* s, uint32_t h = 2166136261u) {
    return *s ? fnv1a(s + 1, (h ^ uint32_t(uint8_t(*s))) * 16777619u) : h;
}
constexpr uint32_t arch_hash() {
    return fnv1a("dolus3:psq768+castle4+ep8:ft-shared:screlu:concat-stm-them:out1") ^ (uint32_t(INPUTS) << 16);
}

static_assert(HIDDEN % 16 == 0 && HIDDEN_SMALL % 16 == 0, "은닉 크기는 SIMD 폭(16)의 배수여야 한다");

}  // namespace dolus::eval
