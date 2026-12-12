// ======================================================================
// Dolus 3.0 — src/main.cpp
// ======================================================================
// 유일한 번역 단위(TU). 모든 기능은 헤더(.h)에 구현되어 있고,
// 여기서 cli/cli.h 를 통해 전체 기능을 가져와 사용한다.
//
// 빌드:
//   Cxxdroid : 이 파일을 열고 컴파일러 플래그 "-O3 -std=c++17 -pthread" 지정 후 실행
//   Linux    : make  (Makefile 참조)
//
// 실행 흐름 (구현 후):
//   1. core::init()          매직 비트보드, Zobrist, LMR 테이블 등 초기화
//   2. Settings 로드          dolus.cfg
//   3. cli::run_cli()        메인 메뉴 REPL (첫 입력이 "uci"면 UCI 모드)
// ======================================================================
#include "cli/cli.h"

int main(int argc, char** argv) {
    dolus::core::init();
    return dolus::cli::run_cli(argc, argv);
}
