# Dolus 3.0

모바일(Cxxdroid)에서 빌드·대국·학습이 가능한 UCI 체스 엔진입니다.
NNUE와 수작업 평가(HCE)를 함께 쓰고, 탐색은 Lazy SMP를 사용합니다.

- 기획서: [docs/DESIGN.md](docs/DESIGN.md)
- 현재 단계: **M4 완료** (보드·수 생성·perft, 표기법·대국 규칙·PGN, 탐색 v1, HCE 전체 카테고리, 대국·분석 CLI). NNUE(M7) 전까지는 `set eval_mode hce` 로 HCE 모드를 써야 엔진이 둡니다. 나머지 헤더에는 아직 책임, 포함할 내용, 의존(include)만 정의되어 있습니다.

## 실행 (M4)
```
./dolus3                          # 대화형. NNUE 망이 생길 때까지 먼저 `set eval_mode hce`, `save`
                                  #   → play / analyze / analyze fen <FEN>
                                  #   세션 안: help, e4/Nf3/e2e4, go, hint, undo, flip, resign,
                                  #            limit time 3000, eval, stats, pgn, stop(분석 중단)
./dolus3 test all                 # perft 스위트 + 단위 테스트
./dolus3 test perft 5             # 시작 포지션 perft
./dolus3 test divide 3 <FEN>      # 수별 perft
./dolus3                          # 대화형: help, test ..., quit
```

## 빌드
- Cxxdroid: `src/main.cpp`를 열고 플래그 `-O3 -std=c++17 -pthread`로 실행합니다.
- Linux/Colab: `make`(빌드), `make check`(문법/의존성 검사), `make debug`(새니타이저 빌드)

## 구조
```
src/util   타이머, 난수, SIMD, 파일 I/O, 비동기 입력, 설정
src/core   타입, 비트보드, Zobrist, Position, 수 생성
src/eval   HCE, NNUE, 평가 디스패처
src/search TT, 수 정렬, 탐색, Lazy SMP, 엔진 퍼사드
src/game   표기법, 대국, 무작위 포지션, 엔진 대국(SPRT)
src/train  데이터, 타깃, float 망, 옵티마이저, 자기대국, 체크포인트, 학습 루프
src/test   perft, 단위 테스트, 벤치
src/cli    설정, 보드 출력, 대국 세션, 학습/UCI 명령, 메인 메뉴
```
