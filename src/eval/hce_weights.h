// ======================================================================
// Dolus 3 — src/eval/hce_weights.h
// ======================================================================
// 책임: HCE 카테고리 배수와 세부 가중치. 파일(nets/hce.cfg)로 저장/로드, 추후 Texel 튜닝 대상.
//
// 포함할 내용:
//   - struct Score { int16_t mg, eg; } (tapered 쌍)
//   - enum HceCategory { KING_SAFETY, INITIATIVE, MOBILITY, HARMONY, INFILTRATION, CENTER, WEAKNESS, MATERIAL, PAWN_STRUCTURE, CAT_NB }
//   - struct HceWeights { double catMul[CAT_NB] (1.50,1.40,1.30,1.20,1.15,1.10,1.05,1.00,0.90); 세부 항목 Score 필드들 (DESIGN §5.1.3 초기값) }
//   - load(KvConfig&), save(KvConfig&)
//   - inline HceWeights g_hceWeights (기본값)
//
// 사용처: eval/hce.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::eval, 상대 경로 include.
// 설계 근거: docs/DESIGN.md
// ======================================================================
#pragma once

#include <cmath>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../core/types.h"
#include "../util/kvconfig.h"
#include "../util/version.h"

namespace dolus::eval {

using namespace core;

// tapered 점수 쌍 (중반 mg / 엔드게임 eg)
struct Score {
    int mg = 0, eg = 0;
    constexpr Score() = default;
    constexpr Score(int m, int e) : mg(m), eg(e) {}
    constexpr Score operator+(Score o) const { return {mg + o.mg, eg + o.eg}; }
    constexpr Score operator-(Score o) const { return {mg - o.mg, eg - o.eg}; }
    constexpr Score operator-() const { return {-mg, -eg}; }
    constexpr Score operator*(int k) const { return {mg * k, eg * k}; }
    Score& operator+=(Score o) { mg += o.mg; eg += o.eg; return *this; }
    Score& operator-=(Score o) { mg -= o.mg; eg -= o.eg; return *this; }
};

// 순위 순서 (DESIGN §5.1.2). 전술(10위)은 제거됨
enum HceCategory {
    CAT_KING_SAFETY,     // 1
    CAT_INITIATIVE,      // 2
    CAT_MOBILITY,        // 3
    CAT_HARMONY,         // 4
    CAT_INFILTRATION,    // 5
    CAT_CENTER,          // 6
    CAT_WEAKNESS,        // 7
    CAT_MATERIAL,        // 8
    CAT_PAWN_STRUCTURE,  // 9
    CAT_NB
};

inline const char* category_name(int c) {
    static const char* names[CAT_NB] = {"킹 안전", "주도권", "기동성", "기물 조화", "기물 침투",
                                        "중앙 제어", "약점", "기물 점수", "폰 구조"};
    return names[c];
}

// 모든 값은 centipawn. "벌점" 항목은 양수로 저장하고 계산에서 뺀다.
struct HceWeights {
    // M4 가중치 (체크 가능성 고정 벌점 방식) — test match 의 hce_m4 프리셋
    static HceWeights m4() {
        HceWeights w;
        w.checkUnitN = w.checkUnitB = w.checkUnitR = w.checkUnitQ = 0;
        w.safeCheckN = {80, 40}; w.safeCheckB = {50, 25}; w.safeCheckR = {90, 45}; w.safeCheckQ = {70, 35};
        w.safeCheckAvail = {8, 4};
        return w;
    }

    double catMul[CAT_NB] = {1.50, 1.40, 1.30, 1.20, 1.15, 1.10, 1.05, 1.00, 0.90};

    // 8. 기물 점수 (동적)
    Score pawn{100, 100}, knight{310, 290}, bishop{330, 320}, rook{480, 530}, queen{950, 1000};
    Score knightClosedPerPawn{6, 6};   // 아군 폰 5개 초과분 1개당
    Score knightBlockedPair{4, 4};     // 서로 막힌 폰 쌍 1개당
    Score bishopOpenPerPawn{5, 5};     // 중앙(c~f) 폰이 8개보다 적은 수 1개당
    Score bishopBlockedPair{-3, -3};
    Score rookOpenPerPawn{3, 3};
    Score rookPawnAdj{-3, -3};         // 아군 폰 5개 초과분 1개당

    // 1. 킹 안전
    int attackUnitN = 2, attackUnitB = 2, attackUnitR = 3, attackUnitQ = 5;
    int kingAttackScale = 2, kingAttackMax = 500;  // 벌점 = min(max, scale·units²), eg 는 1/4
    // 안전한 체크 칸은 고정 벌점이 아니라 킹 공격 단위에 더한다 (공격자 2개 이상일 때만 비선형 벌점에 반영).
    // 후속 공격이 없는 '의미 없는 체크' 가능성은 0점이 된다.
    int checkUnitN = 3, checkUnitB = 2, checkUnitR = 3, checkUnitQ = 3;
    // M4 방식(체크 가능성 자체에 고정 벌점) 재현·비교용. 기본 0 = 사용 안 함. M4 값: N{80,40} B{50,25} R{90,45} Q{70,35}
    Score safeCheckN{0, 0}, safeCheckB{0, 0}, safeCheckR{0, 0}, safeCheckQ{0, 0};
    Score escape0{60, 30}, escape1{30, 15}, escape2{10, 5};
    Score kingOpenFile{25, 0}, kingSemiOpenFile{12, 0};
    Score weakDiagonal{20, 0};
    Score shieldPawn{12, 0};
    Score storm1{20, 0}, storm2{12, 0}, storm3{5, 0};
    Score mopCenter{0, 10}, mopKings{0, 4};
    int mopThreshold = 200;

    // 2. 주도권
    Score tempo{15, 5};
    Score safeCheckAvail{0, 0};  // M4 비교용 (M4 값 {8,4}). 킹 안전과 중복 계산이라 기본 0
    int safeCheckCap = 4;
    Score threatPawnOnPiece{45, 40}, threatMinorOnMajor{35, 30}, threatRookOnQueen{30, 25};
    Score pawnPushThreat{10, 8};

    // 3. 기동성: 값 = span·(√(n/max) − 0.5)
    Score mobSpanN{70, 60}, mobSpanB{70, 80}, mobSpanR{50, 100}, mobSpanQ{45, 80};
    int pinAbsPct = 10, pinRelPct = 5;
    Score trappedEnemy{25, 35};

    // 4. 기물 조화
    Score outpostKnight{30, 20}, outpostBishop{15, 10};
    Score bishopPair{40, 60};
    Score rookOpenFile{25, 15}, rookSemiOpenFile{12, 8}, rookBattery{15, 10};
    Score queenBattery{12, 12};
    Score overload{20, 15};
    Score coordinatedAttack{8, 8};
    int coordinatedCap = 5;

    // 5. 기물 침투
    Score infilDeep{10, 10}, infilRank5{5, 5}, infilProtected{10, 10}, infilRetreat{5, 5};
    Score infilAttacksWeak{10, 10}, infilNearKing{12, 6}, infilRestrict{2, 2};
    int infilRestrictCap = 8;  // 칸 수 상한 (×2cp = 16cp)
    Score infilSustainable{15, 10}, infilThreatened{20, 16};

    // 6. 중앙 제어
    Score centerOccPawn{20, 10}, centerOccPiece{10, 5};
    Score centerAttackPawn{6, 3}, centerAttackMinor{4, 2}, centerAttackRook{2, 1}, centerAttackQueen{1, 0};
    Score centerUnsafe{15, 8};
    Score space{3, 1}, spaceBehind{2, 0};

    // 7. 약점
    int hangingPct = 15;
    Score unprotected{5, 5}, protectedBonus{3, 3}, isolatedPiece{10, 10};
    Score weakColor{20, 15}, hole{8, 4};

    // 9. 폰 구조
    Score doubled{12, 25}, isolated{12, 18}, backward{10, 12}, chain{8, 6};
    int passedMg[8] = {0, 5, 10, 20, 35, 60, 100, 0};
    int passedEg[8] = {0, 10, 20, 35, 60, 110, 180, 0};
    int passedConnectedPct = 30, passedFreePct = 20, passedProtectedPct = 15;
    int passedKingOwn = 2, passedKingTheir = 5;  // eg, 칸 거리 1당
    Score unstoppable{0, 300};

    // 교환 성향 (카테고리 밖, 배수 없음): 재료 차 D(폰 포함, ±exchangeCap 으로 자름) × 교환 진행도 p × exchangePct%.
    // p = (24 − phase) / 24. 앞선 쪽은 기물이 줄수록 가점 → 교환을 유도·수락, 뒤진 쪽은 교환을 피한다.
    // 켜고 끄는 스위치는 엔진 옵션 hce_exchange (EvalContext::exchange).
    int exchangePct = 10, exchangeCap = 600;

    // ---------------------------------------------------- 저장/로드
    // 키 형식: Score 는 "mg eg", 정수는 "n", 배열은 공백 구분
    void save(util::KvConfig& kv) const { const_cast<HceWeights*>(this)->visit(kv, true); }
    void load(const util::KvConfig& kv) { visit(const_cast<util::KvConfig&>(kv), false); }

private:
    void visit(util::KvConfig& kv, bool saving) {
        auto sc = [&](const char* name, Score& s) {
            if (saving) kv.set(name, std::to_string(s.mg) + " " + std::to_string(s.eg));
            else if (kv.has(name)) {
                std::istringstream ss(kv.get(name));
                ss >> s.mg >> s.eg;
            }
        };
        auto in = [&](const char* name, int& v) {
            if (saving) kv.set(name, v);
            else v = int(kv.get_int(name, v));
        };
        auto arr = [&](const char* name, int* a, int n) {
            if (saving) {
                std::string s;
                for (int i = 0; i < n; ++i) s += (i ? " " : "") + std::to_string(a[i]);
                kv.set(name, s);
            } else if (kv.has(name)) {
                std::istringstream ss(kv.get(name));
                for (int i = 0; i < n; ++i) ss >> a[i];
            }
        };
        for (int c = 0; c < CAT_NB; ++c) {
            const std::string key = "catMul." + std::to_string(c + 1);
            if (saving) kv.set(key, catMul[c]);
            else catMul[c] = kv.get_double(key, catMul[c]);
        }
#define DOLUS_S(x) sc(#x, x)
#define DOLUS_I(x) in(#x, x)
        DOLUS_S(pawn); DOLUS_S(knight); DOLUS_S(bishop); DOLUS_S(rook); DOLUS_S(queen);
        DOLUS_S(knightClosedPerPawn); DOLUS_S(knightBlockedPair); DOLUS_S(bishopOpenPerPawn);
        DOLUS_S(bishopBlockedPair); DOLUS_S(rookOpenPerPawn); DOLUS_S(rookPawnAdj);
        DOLUS_I(attackUnitN); DOLUS_I(attackUnitB); DOLUS_I(attackUnitR); DOLUS_I(attackUnitQ);
        DOLUS_I(kingAttackScale); DOLUS_I(kingAttackMax);
        DOLUS_I(checkUnitN); DOLUS_I(checkUnitB); DOLUS_I(checkUnitR); DOLUS_I(checkUnitQ);
        DOLUS_S(safeCheckN); DOLUS_S(safeCheckB); DOLUS_S(safeCheckR); DOLUS_S(safeCheckQ);
        DOLUS_S(escape0); DOLUS_S(escape1); DOLUS_S(escape2); DOLUS_S(kingOpenFile); DOLUS_S(kingSemiOpenFile);
        DOLUS_S(weakDiagonal); DOLUS_S(shieldPawn); DOLUS_S(storm1); DOLUS_S(storm2); DOLUS_S(storm3);
        DOLUS_S(mopCenter); DOLUS_S(mopKings); DOLUS_I(mopThreshold);
        DOLUS_S(tempo); DOLUS_S(safeCheckAvail); DOLUS_I(safeCheckCap); DOLUS_S(threatPawnOnPiece);
        DOLUS_S(threatMinorOnMajor); DOLUS_S(threatRookOnQueen); DOLUS_S(pawnPushThreat);
        DOLUS_S(mobSpanN); DOLUS_S(mobSpanB); DOLUS_S(mobSpanR); DOLUS_S(mobSpanQ);
        DOLUS_I(pinAbsPct); DOLUS_I(pinRelPct); DOLUS_S(trappedEnemy);
        DOLUS_S(outpostKnight); DOLUS_S(outpostBishop); DOLUS_S(bishopPair); DOLUS_S(rookOpenFile);
        DOLUS_S(rookSemiOpenFile); DOLUS_S(rookBattery); DOLUS_S(queenBattery); DOLUS_S(overload);
        DOLUS_S(coordinatedAttack); DOLUS_I(coordinatedCap);
        DOLUS_S(infilDeep); DOLUS_S(infilRank5); DOLUS_S(infilProtected); DOLUS_S(infilRetreat);
        DOLUS_S(infilAttacksWeak); DOLUS_S(infilNearKing); DOLUS_S(infilRestrict); DOLUS_I(infilRestrictCap);
        DOLUS_S(infilSustainable); DOLUS_S(infilThreatened);
        DOLUS_S(centerOccPawn); DOLUS_S(centerOccPiece); DOLUS_S(centerAttackPawn); DOLUS_S(centerAttackMinor);
        DOLUS_S(centerAttackRook); DOLUS_S(centerAttackQueen); DOLUS_S(centerUnsafe); DOLUS_S(space);
        DOLUS_S(spaceBehind);
        DOLUS_I(hangingPct); DOLUS_S(unprotected); DOLUS_S(protectedBonus); DOLUS_S(isolatedPiece);
        DOLUS_S(weakColor); DOLUS_S(hole);
        DOLUS_S(doubled); DOLUS_S(isolated); DOLUS_S(backward); DOLUS_S(chain);
        arr("passedMg", passedMg, 8); arr("passedEg", passedEg, 8);
        DOLUS_I(passedConnectedPct); DOLUS_I(passedFreePct); DOLUS_I(passedProtectedPct);
        DOLUS_I(passedKingOwn); DOLUS_I(passedKingTheir); DOLUS_S(unstoppable);
        DOLUS_I(exchangePct); DOLUS_I(exchangeCap);
#undef DOLUS_S
#undef DOLUS_I
    }
};

inline HceWeights g_hceWeights;

// 가중치 파일 (없으면 기본값 유지)
inline bool load_hce_weights(const std::string& path) {
    util::KvConfig kv;
    if (!kv.load(path)) return false;
    g_hceWeights.load(kv);
    return true;
}
inline bool save_hce_weights(const std::string& path) {
    util::KvConfig kv;
    g_hceWeights.save(kv);
    return kv.save(path, std::string(util::ENGINE_NAME) + " HCE 가중치 (Score = mg eg)");
}

}  // namespace dolus::eval
