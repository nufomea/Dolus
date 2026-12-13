// ======================================================================
// Dolus 3.0 — src/eval/nnue_arch.h
// ======================================================================
// 책임: NNUE 구조 상수와 파일 헤더 정의.
//
// 포함할 내용:
//   - constexpr int PSQ_FEATURES = 768, EXTRA_FEATURES = 12 (castling 4 + ep 8), INPUTS = 780
//   - constexpr int HIDDEN = 256 (최대, 망별 hidden), QA = 255, QB = 64, SCALE = 400
//   - constexpr char NNUE_MAGIC[8] = "DLS3NNUE"; NNUE_VERSION; arch_hash()
//   - 출력층 확장 (파일 v2): 출력 버킷 OUT_BUCKETS_MAX(남은 기물 수 기준), 수지상 가지 DENDRITES_MAX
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
constexpr int HIDDEN = 256;      // 은닉 크기의 최대값 = 배열 행 간격. 망마다 실제 크기 hidden(16의 배수, ≤ HIDDEN)을 쓴다
constexpr int HIDDEN_MIN = 16;
constexpr int QA = 255;    // Feature Transformer 양자화 배율
constexpr int QB = 64;     // 출력 가중치 양자화 배율
constexpr int SCALE = 400;  // 기본 출력 배율 (파일 헤더 값이 실제로 쓰인다)

// 한 관점에서 동시에 활성화될 수 있는 특징 수의 상한 (기물 32 + 캐슬링 4 + 앙파상 1)
constexpr int MAX_ACTIVE = 32 + CASTLING_FEATURES + 1;

constexpr char NNUE_MAGIC[8] = {'D', 'L', 'S', '3', 'N', 'N', 'U', 'E'};
constexpr uint32_t NNUE_VERSION = 2;     // v2: 출력 버킷·수지상 가지 개수를 헤더에 둔다. v1(버킷 1, 가지 0)도 읽고 쓴다
constexpr uint32_t NNUE_VERSION_V1 = 1;

// 출력층 확장 (DESIGN §5.2.1)
//  - 출력 버킷: 남은 기물 수(킹 포함 2~32)로 나눠 버킷마다 출력 가중치를 따로 둔다. 1 = 버킷 없음
//  - 수지상 가지: 출력 뉴런에 비선형 가지 B개를 붙인다. 가지 k: z = d_k·h + e_k, 기여 = a_k·clamp(z,0,1)². 0 = 없음
constexpr int OUT_BUCKETS_MAX = 8;
constexpr int DENDRITES_MAX = 8;

// 버킷 번호: pieces = 보드의 전체 기물 수 (킹 포함)
constexpr int out_bucket(int pieces, int nb) {
    return nb <= 1 ? 0 : (pieces <= 2 ? 0 : ((pieces - 2) * nb / 32 < nb ? (pieces - 2) * nb / 32 : nb - 1));
}

// 구조 식별값: 입력/은닉 크기, 활성화, 출력 결합 방식을 FNV-1a 로 섞는다.
// 구조가 바뀌면 값이 달라져 맞지 않는 망 파일을 거부한다.
constexpr uint32_t fnv1a(const char* s, uint32_t h = 2166136261u) {
    return *s ? fnv1a(s + 1, (h ^ uint32_t(uint8_t(*s))) * 16777619u) : h;
}
constexpr uint32_t arch_hash() {
    return fnv1a("dolus3:psq768+castle4+ep8:ft-shared:screlu:concat-stm-them:out1")
         ^ (uint32_t(INPUTS) << 16) ^ uint32_t(HIDDEN);
}

static_assert(HIDDEN % 16 == 0, "HIDDEN 은 SIMD 폭(16)의 배수여야 한다");

}  // namespace dolus::eval
