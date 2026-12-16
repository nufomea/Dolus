// ======================================================================
// Dolus 3 — src/util/version.h
// ======================================================================
// 책임: 프로그램 버전 (유일한 정의). 화면·UCI·PGN·설정 파일 머리말은 모두 여기서 가져온다.
//
// 버전 규칙: 메이저.일반.마이너 (예: 3.2.0)
//   - 메이저: 아주 큰 업데이트 (구조 전면 변경 등). 주석의 "Dolus 3" 는 메이저만 적는다
//   - 일반: 일반적인 업데이트 (기능 추가·변경). docs/CHANGELOG.md 에 기록한다
//   - 마이너: 작은 버그 수정·사소한 수정. CHANGELOG 에 기록하지 않는다
//
// 사용처: cli/*, train/train_config.h, eval/hce_weights.h
// 구현 규칙: 헤더 구현(inline 함수/변수), namespace dolus::util.
// ======================================================================
#pragma once

namespace dolus::util {

inline constexpr int VERSION_MAJOR = 3;
inline constexpr int VERSION_FEATURE = 2;  // 일반
inline constexpr int VERSION_MINOR = 0;    // 마이너
inline constexpr const char* VERSION = "3.2.0";  // 위 세 숫자와 같게 (unit 테스트가 확인)
inline constexpr const char* ENGINE_NAME = "Dolus 3.2.0";

}  // namespace dolus::util
