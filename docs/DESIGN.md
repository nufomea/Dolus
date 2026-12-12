# Dolus 3.0 기획서

> 버전 1.1 (2026-12-12, M10 UCI·Phase 2 가지치기·종료 시 수순 출력) · 상태: 구현 전 설계 확정 단계
> 이 문서는 구현의 기준입니다. 구현 중 설계를 바꾸면 이 문서를 먼저 고칩니다.

---

## 0. 개요

### 0.1 목표
- 모바일(Cxxdroid)에서 빌드·실행·학습이 모두 가능한 UCI 체스 엔진.
- 탐색: Negamax + Alpha-Beta(PVS) 기반, IDS, TT, Quiescence, Null Move(검증 탐색), LMR, Lazy SMP.
- 평가: 엔진 평가 모드는 `nnue`(기본), `hce`, `hybrid` 3가지 중 하나를 고릅니다. `hybrid`는 사용자가 정한 HCE 비중 w로 `(1-w)·NNUE + w·HCE`를 계산합니다(§5.3).
- HCE의 학습 내 역할: 신경망 학습용 **정답값(타깃)을 계산할 때만** 씁니다. 학습 중 평가치는 항상 NNUE만으로 구합니다.
- 학습: 2개 모드(FAST: 깊이 1, HCE가 섞인 정답으로 학습 / DEEP: 얕은 탐색, HCE 비중은 선택), 이어하기 지원.
- CLI로 대국·분석·학습·테스트를 모두 수행. 입출력은 `iostream`만 사용.

### 0.2 엔진 컨셉
**공간 장악 → 압박 → 상대가 할 수 있는 것이 없는 상태(최종적으로 체크메이트)**.
HCE의 가중치와 세부 항목, 학습 보상은 이 컨셉을 우선합니다.
- 상대의 안전한 수를 줄이는 것(기동성 제한)에 큰 가치를 둡니다.
- 상대 진영 칸을 지배하는 것(공간)에도 큰 가치를 둡니다.
- 상대 킹의 도주로를 줄이는 것(킹 안전의 공격 측면)에 큰 가치를 둡니다.

### 0.3 실행·학습 환경
| 구분 | 환경 | 비고 |
|---|---|---|
| 1차 | Android + Cxxdroid (clang, aarch64) | 단일 TU 빌드, NEON SIMD |
| 2차 | Colab / VPS (Linux x86-64) | 같은 소스, `Makefile`, AVX2(선택) |

학습 데이터와 체크포인트는 리틀엔디언 고정 크기 바이너리입니다. 그래서 모바일에서 진행하던 학습을 그대로 Colab이나 VPS로 옮겨 이어갈 수 있습니다.

---

## 1. 결정 사항 요약 (원안 대비)

| 항목 | 원안 | 확정 |
|---|---|---|
| 멀티 쓰레드 | 깊이 1에서 분기 분배 | **Lazy SMP** (공유 TT, 모든 쓰레드가 루트부터 탐색) |
| TT 색 반전 공유 | 사용 | **제거** (학습 데이터 증강에만 색 반전 사용) |
| TT 교체 | 오래된 것부터 | 3-엔트리 클러스터, `depth - 8·age` 최소값 교체 (세대 기반 → 대국 간 유지 자연 지원) |
| HCE 순환 항목 | 기동성의 "전략적 의미 있는 수", 주도권의 "평가치를 내리지 않는 수" | **제거** |
| HCE 전술 항목 | 핀·포크·스큐어 등 | **제거** (탐색이 담당) |
| HCE 가중치 | 1~10 순서 | 순위가 높을수록 큰 배수, 컨셉에 맞춰 조정(§5.1.2) |
| 평가 모드 | — | **nnue(기본) / hce / hybrid(HCE 비중 w 선택)** 중 하나를 사용자가 선택. 상황에 따른 자동 전환 없음 |
| 학습 | 깊이 1 강화학습형 보상 | **FAST(깊이 1, 원안 보상식 유지) + DEEP(얕은 탐색, HCE 비중 선택)** 2모드. 두 모드 모두 평가는 NNUE만, HCE는 정답값 계산에만 사용 |
| 시작 포지션 | (미정) | **무작위 합법 포지션** (§6.2) |
| NNUE 출력 | 1개 | 1개, **엔진 내부·API·학습 데이터 모두 차례 기준**(사람에게 보여 줄 때만 백 기준), 학습 단위 cp/100 |
| NNUE 재활용 | 이전 정보 재사용 | 증분 갱신(accumulator stack) + 루트 accumulator 캐시 + 평가 캐시 |
| 추가 | — | UCI, CLI, 통계, 근사 최선수 랜덤 선택, 테스트 체계, 이어하기 |

---

## 2. 아키텍처

### 2.1 빌드 방식: 헤더 구현 + 단일 `main.cpp`
- 요구사항은 "기능별 `.h`에 구현하고 `.cpp`에서 가져와 사용"입니다.
  - 그래서 모든 기능은 `.h`에 `inline` 함수와 `inline` 변수(C++17)로 구현합니다.
  - `src/main.cpp` 하나만 컴파일하면 전체가 빌드됩니다.
  - Cxxdroid에서 단일 파일을 열고 실행하는 흐름에 가장 잘 맞습니다.
- include는 모두 **상대 경로**(`"../core/types.h"`)를 씁니다. `-I` 옵션 없이 어디서든 빌드됩니다.
- 모든 코드는 `namespace dolus`(하위: `dolus::core`, `dolus::eval`, …) 안에 둡니다.
- 테이블 초기화는 `main`에서 `core::init()`(매직 비트보드, Zobrist 등)을 한 번 호출합니다.
- 컴파일 시간이 문제가 되면 나중에 무거운 모듈만 `.cpp`로 분리할 수 있게 선언과 구현을 헤더 안에서 위아래로 나눠 둡니다.

### 2.2 디렉터리
```
Dolus3/
├─ Makefile              Linux/Colab 빌드 (Cxxdroid는 main.cpp 직접 빌드)
├─ README.md
├─ docs/DESIGN.md        이 문서
├─ data/                 perft_suite.epd, bench.epd
├─ nets/                 NNUE 가중치(.nnue)
├─ runs/<run-name>/      학습 실행 단위 (config, checkpoint, data, nets, log)
└─ src/
   ├─ main.cpp
   ├─ util/   timer.h rng.h simd.h fileio.h input.h kvconfig.h
   ├─ core/   types.h bitboard.h zobrist.h position.h movegen.h
   ├─ eval/   hce_weights.h pawn_cache.h hce.h
   │          nnue_arch.h nnue_features.h nnue_accumulator.h nnue.h evaluate.h
   ├─ search/ limits.h timeman.h tt.h history.h movepick.h stats.h
   │          search.h root_select.h threads.h engine.h
   ├─ game/   notation.h game.h random_pos.h match.h
   ├─ train/  train_config.h dataformat.h targets.h float_net.h optimizer.h
   │          trainer.h selfplay.h checkpoint.h train_loop.h
   ├─ test/   perft.h unit_tests.h bench.h test_runner.h
   └─ cli/    settings.h board_view.h play_session.h train_cli.h uci.h cli.h
```

### 2.3 의존성 계층
위 계층은 아래 계층만 include할 수 있습니다. 같은 계층 안에서는 표에 적힌 순서대로만 include합니다. **순환 의존은 금지합니다.**

```
L7 cli      settings → board_view → play_session → train_cli → uci → cli
L6 test     perft → unit_tests → bench → test_runner
L5 train    train_config → dataformat → targets → float_net → optimizer → trainer
            → selfplay → checkpoint → train_loop
L4 game     notation → game → random_pos → match
L3 search   limits → timeman → tt → history → movepick → stats → search
            → root_select → threads → engine
L2 eval     hce_weights → pawn_cache → hce ; nnue_arch → nnue_features
            → nnue_accumulator → nnue ; evaluate
L1 core     types → bitboard → zobrist → position → movegen
L0 util     timer, rng, simd, fileio, input, kvconfig (상호 독립)
```

### 2.4 헤더별 책임과 직접 의존

| 헤더 | 책임 | 직접 include |
|---|---|---|
| util/timer.h | 단조 시계 ms/µs, 스톱워치 | `<chrono>` |
| util/rng.h | xoshiro256** PRNG, 상태 직렬화(이어하기용) | `<cstdint>` |
| util/simd.h | NEON/AVX2/스칼라 int16 벡터 래퍼 | `<cstdint>`, `<arm_neon.h>`(조건부) |
| util/fileio.h | LE 바이너리 R/W, 원자적 저장(tmp→rename), 디렉터리 생성 | `<cstdio>` `<string>` `<vector>` |
| util/input.h | 비동기 stdin 줄 읽기 쓰레드(분석/학습 중 `stop` 입력) | `<thread>` `<mutex>` `<deque>` `<iostream>` |
| util/kvconfig.h | `key = value` 텍스트 설정 파싱/저장 | `<map>` `<string>` `<fstream>` |
| core/types.h | Color, Piece, Square, Move(16bit), Value(cp), 상수 | `<cstdint>` |
| core/bitboard.h | 비트 연산, 마스크, 리퍼/매직 공격 테이블 | types, util/rng |
| core/zobrist.h | Zobrist 키(고정 시드) | types, util/rng |
| core/position.h | 보드, StateInfo, FEN, do/undo/null, gives_check, SEE, 무승부 | types, bitboard, zobrist |
| core/movegen.h | 템플릿 특수 생성기(§3.4), MoveList | position |
| eval/hce_weights.h | HCE 카테고리 배수와 세부 가중치, 파일 로드/저장 | core/types, util/kvconfig |
| eval/pawn_cache.h | 폰 구조 해시 캐시 | core/types |
| eval/hce.h | HCE 평가(차례 기준 cp), 카테고리별 분해(표시용 백/흑) | core/position, hce_weights, pawn_cache |
| eval/nnue_arch.h | 망 크기, 양자화 상수, 파일 매직/버전 | core/types |
| eval/nnue_features.h | 특징 인덱스(관점별), 부가 특징 | core/types, nnue_arch |
| eval/nnue_accumulator.h | Accumulator, 쓰레드별 스택, 증분/지연 갱신, 루트 캐시 | nnue_arch, nnue_features, core/position, util/simd |
| eval/nnue.h | 양자화 망 로드/저장, 순전파(차례 기준 cp) | nnue_accumulator, util/fileio |
| eval/evaluate.h | 평가 모드 선택(NNUE 또는 HCE 단일), 평가 캐시, 탐색용 stm 변환 | hce, nnue |
| search/limits.h | SearchLimits, SelectionPolicy(랜덤 선택) | core/types |
| search/timeman.h | soft/hard 시간 계산 | limits, util/timer |
| search/tt.h | 트랜스포지션 테이블 | core/types |
| search/history.h | 킬러, 버터플라이/캡처 히스토리, 카운터무브 | core/types |
| search/movepick.h | 단계식 MovePicker(주탐색/QS/회피) | core/movegen, history |
| search/stats.h | 반복별 정보, 탐색 통계, 문자열 포맷 | core/types |
| search/search.h | Worker: IDS, PVS, QS, NMP, LMR, 루트 무브 | core/position, eval/evaluate, tt, movepick, timeman, stats |
| search/root_select.h | 근사 최선수 후보 검증, 랜덤 선택 | search, util/rng |
| search/threads.h | Lazy SMP 쓰레드 풀, 중단 플래그, 결과 선택 | search, root_select |
| search/engine.h | 엔진 퍼사드(TT+망+옵션+풀), 모든 상위 계층의 진입점 | threads |
| game/notation.h | UCI/SAN 변환, PGN 쓰기 | core/movegen |
| game/game.h | 대국 기록, 종료 판정, 무르기/다시두기 | core/movegen, notation |
| game/random_pos.h | 무작위 합법 포지션 생성 | core/movegen, util/rng |
| game/match.h | 엔진 vs 엔진 대국, SPRT | game, random_pos, search/engine |
| train/train_config.h | 학습 설정(모드 공통/FAST/DEEP) | util/kvconfig |
| train/dataformat.h | 40바이트 PackedSample, 데이터 파일 R/W | core/position, util/fileio |
| train/targets.h | 모드별 타깃 계산 | train_config, dataformat |
| train/float_net.h | float 망, 순/역전파, 양자화 내보내기 | eval/nnue, util/rng |
| train/optimizer.h | AdamW(희소 행 지연 갱신), LR 스케줄 | float_net |
| train/trainer.h | 배치, 손실, 증강, 데이터 병렬 학습 | float_net, optimizer, dataformat, targets |
| train/selfplay.h | 자기대국 워커(게임 단위 병렬, 평가는 NNUE 고정), 샘플 기록(HCE는 정답 구성요소 계산에만) | game/game, game/random_pos, search/engine, eval/hce, dataformat, train_config |
| train/checkpoint.h | 학습 상태 전체 저장/복원 | trainer, train_config, util/fileio, util/rng |
| train/train_loop.h | 세대 루프, 게이트, 중단/재개 | selfplay, trainer, checkpoint, game/match, util/input |
| test/perft.h | perft, divide, 스위트 | core/movegen, util/timer |
| test/unit_tests.h | 단위 테스트 모음 | (각 모듈) |
| test/bench.h | 고정 포지션 벤치(노드 서명, NPS) | search/engine |
| test/test_runner.h | 테스트 명령 진입점 | perft, unit_tests, bench, game/match |
| cli/settings.h | 사용자 설정(엔진 옵션+제한), `dolus.cfg` 저장 | search/limits, util/kvconfig |
| cli/board_view.h | ASCII 보드(3글자 칸, 네 변 좌표, 마지막 수 출발·도착 칸을 `[ ]`·`[P]`로 표시, 뒤집기), 평가 막대 | core/position |
| cli/play_session.h | 대국/분석 세션 | settings, board_view, game/game, search/engine, util/input |
| cli/train_cli.h | 학습 명령 | train/train_loop, util/input |
| cli/uci.h | UCI 프로토콜 루프 | settings, search/engine, game/notation |
| cli/cli.h | 메인 메뉴 REPL | settings, play_session, train_cli, uci, test/test_runner |

---

## 3. 코어 (보드, 수 생성)

### 3.1 기본 타입 (`core/types.h`)
- `Value`: `int32_t` 기반 centipawn. 폰은 항상 100입니다.
  - `VALUE_MATE = 32000`, `VALUE_INF = 32001`, `MATE_IN_MAX_PLY = VALUE_MATE - MAX_PLY`.
  - 일반 평가값은 `±(MATE_IN_MAX_PLY-1)`로 자릅니다.
- `MAX_PLY = 128`.
- **Move (16bit)**: `from(6) | to(6) | flags(4)`

| flag | 의미 | flag | 의미 |
|---|---|---|---|
| 0 | 조용한 수 | 8–11 | 프로모션 N/B/R/Q |
| 1 | 폰 2칸 전진 | 12–15 | 캡처+프로모션 N/B/R/Q |
| 2 | 킹사이드 캐슬 | 4 | 캡처 |
| 3 | 퀸사이드 캐슬 | 5 | 앙파상 |

  - `is_capture`, `is_promotion`, `is_castle`, `is_ep`는 플래그 비트 검사 한 번으로 판정합니다.
  - 움직인 기물은 `board[from]`으로 O(1)에 구하므로 별도로 저장하지 않습니다.
  - 정렬용으로는 `ExtMove { Move move; int32_t score; }`를 씁니다.
- `MOVE_NONE = 0`, `MOVE_NULL = 65`(from=1,to=1, 생성 불가 값).

### 3.2 보드 (`core/position.h`)
- 표현:
  - `byType[7]`(0 = 전체 기물, 1~6 = 폰~킹), `byColor[2]` 비트보드
  - `board[64]` 메일박스
  - 쪽별 non-pawn 재료 합(게임 진행도 phase와 null move 조건용)
- **StateInfo** (do_move 때 스택에 push하는 상태):
  - 복사 갱신: `castling`, `epSquare`, `rule50`, `pliesFromNull`, `key`, `pawnKey`, `materialKey`
  - 재계산: `captured`, `checkers`, `blockersForKing[2]`, `pinners[2]`, `checkSquares[6]`
  - NNUE 증분용 `DirtyPieces`(최대 3개: 이동·잡힘·프로모션 또는 캐슬 룩)
- 앙파상 칸은 실제로 잡을 수 있을 때만 설정합니다. 그래야 해시와 반복 판정이 정확합니다.
- **gives_check(m)**: 포지션마다 한 번 계산한 `checkSquares[pt]`와 디스커버드 후보(`blockersForKing[them] & ours`)로 판정합니다.
  - 수 생성 시점에 모든 수의 체크 여부를 계산하지 않습니다. 대부분의 수는 컷오프 때문에 탐색되지 않기 때문입니다.
  - 필요할 때(체크 연장, LMR 조건, QS 체크 생성)만 거의 O(1)로 확인합니다.
- **is_legal(m)**: pseudo-legal 수 중 킹 이동, 핀된 기물, 앙파상만 정밀 검사하고 나머지는 즉시 합법으로 처리합니다.
- **is_pseudo_legal(m)**: TT 수와 킬러 수를 생성 없이 검증합니다.
- **see_ge(m, threshold)**: Static Exchange Evaluation입니다. 수 정렬, QS 가지치기, 체크 연장 조건에 씁니다.
- **무승부 판정**: `is_draw(ply)`.
  - 50수 규칙: `rule50 >= 100`이고 체크메이트가 아니면 무승부.
  - 기물 불충분: KvK, KNvK, KBvK, 같은 색 칸 비숍들만 남은 경우.
  - 반복: 탐색 트리 안에서는 2회 반복을 무승부로 보고, 실제 대국(`game.h`)에서는 3회 동형을 씁니다. 키 비교는 `min(rule50, pliesFromNull)` 범위에서 2수 간격으로만 합니다.
  - 스테일메이트는 탐색 중 합법수가 0이고 체크가 아닐 때 판정합니다.
  - 무승부 점수는 0입니다(contempt 없음).
- `flip()`: 색 반전 포지션을 만듭니다. 테스트와 데이터 증강에 씁니다.
- FEN 입출력, `key_after(m)`(선택).
- **Chess960 (v0.9)**: 캐슬링 권리마다 룩 원위치·통과 칸(`castling_path`)을 저장합니다. 표준 체스는 이 일반 규칙의 특수한 경우라 동작·벤치 서명이 그대로입니다.
  - 캐슬 수 인코딩은 표준과 같이 `from = 킹, to = 킹 도착 칸(g/c 파일)`, 플래그 캐슬입니다. 960에서는 킹이 이미 도착 칸에 있으면 `from == to`가 될 수 있습니다.
  - 비어 있어야 하는 칸: 킹 경로와 룩 경로(양 끝 도착 칸 포함)에서 킹·캐슬 룩의 원래 칸을 뺀 것. 공격 검사는 킹 경로 전체를 킹·캐슬 룩을 뺀 점유로 봅니다(룩이 비키면서 열리는 공격 포함).
  - FEN: 입력은 `KQkq`(X-FEN, 해당 쪽 가장 바깥 룩)와 Shredder 파일 문자(`A-H/a-h`)를 모두 받습니다. 출력은 룩이 가장 바깥이면 `KQkq`, 아니면 파일 문자입니다. 비표준 권리가 하나라도 있으면 `is_chess960()`가 참입니다.
  - 수 입력: SAN `O-O`/`O-O-O`, UCI `킹→도착 칸`, Chess960 UCI 표기 `킹→자기 룩 칸`을 모두 받습니다. 출력(`to_uci`)은 `킹→도착 칸`입니다(UCI_Chess960 변환은 M10).

### 3.3 공격 생성
- 슬라이더(룩, 비숍)는 **매직 비트보드**를 씁니다. ARM에는 PEXT 명령이 없기 때문입니다.
  - 매직 숫자는 처음 실행할 때 고정 시드로 찾습니다(수십 ms).
  - 찾은 값은 상수 테이블로 박아 넣을 수 있게 출력 기능을 둡니다.
- 리퍼(나이트, 킹, 폰)는 테이블을 씁니다.
- `between[64][64]`, `line[64][64]` 테이블(핀과 체크 차단 계산용).

### 3.4 특수 상황별 생성 함수 (최적화 검토)
`template<GenType T> ExtMove* generate(const Position&, ExtMove*)`

| GenType | 생성 대상 | 사용처 | 최적화 포인트 |
|---|---|---|---|
| `CAPTURES` | 캡처 + 퀸 프로모션 | QS, 주탐색 캡처 단계 | 목표 칸을 `them` 비트보드로 한정해 조용한 수를 아예 만들지 않음 |
| `QUIETS` | 조용한 수 + 언더프로모션 | 주탐색 후반 단계 | 캡처 단계에서 컷오프되면 호출 자체가 없음 |
| `QUIET_CHECKS` | 체크를 주는 조용한 수 | QS 첫 깊이(선택) | `checkSquares` 교집합 + 디스커버드 후보만 |
| `EVASIONS` | 체크 회피 수 | 체크 중 모든 노드 | 더블 체크면 킹 수만. 싱글 체크면 `between ∪ checker`만 목표로 |
| `NON_EVASIONS` | CAPTURES ∪ QUIETS | perft, 루트 | — |
| `LEGAL` | 합법수 전체 | 루트, CLI, 게임 종료 판정 | pseudo + `is_legal` 필터 |

추가 함수:
- `has_legal_move(pos)`: 첫 합법수를 찾는 즉시 종료합니다. 게임 종료와 랜덤 포지션 검증에 씁니다.
- `count_legal(pos)`: 리스트 없이 popcount로 셉니다. 원하면 perft 리프(bulk counting)에 씁니다.
- 기동성 평가(HCE)는 수 리스트를 만들지 않고 공격 비트보드 popcount로 계산합니다.
- 폰 수는 비트보드 시프트로 한꺼번에 생성합니다.

**단계식 생성 (MovePicker)**:
1. TT 수: 생성 없이 `is_pseudo_legal` 검증 후 시도합니다.
2. 좋은 캡처: `CAPTURES` 생성 후 MVV-LVA와 캡처 히스토리로 정렬합니다. 정렬은 최선 하나씩 꺼내는 부분 선택 정렬입니다. SEE가 0 이상인 것만 이 단계에서 냅니다.
3. 킬러 2개와 카운터무브: 생성 없이 검증 후 시도합니다.
4. 조용한 수: `QUIETS` 생성 후 히스토리 점수로 정렬합니다(깊이가 얕으면 정렬 생략 가능).
5. 나쁜 캡처: SEE가 음수인 캡처를 마지막에 시도합니다.

- 체크 중일 때는 `EVASIONS` 단일 단계입니다.
- QS에서는 `CAPTURES` 단계만 씁니다(+첫 깊이에서 `QUIET_CHECKS`는 선택).

---

## 4. 탐색

### 4.1 제한과 시간 관리 (`limits.h`, `timeman.h`)
| 제한 | 의미 | 동작 |
|---|---|---|
| `time` (ms) | 수당 시간 | 도달하면 탐색을 즉시 중단 |
| `nodes` | 전체 노드 수(모든 쓰레드 합) | 도달하면 탐색을 즉시 중단 |
| `depth` | 반복 깊이 상한 | 이 깊이를 초과하는 반복은 시작하지 않음 |
| 대국 시계 (`wtime/btime/inc/movestogo`) | UCI·CLI 시계 대국 | soft와 hard 계산 |

**시간과 노드 체크 방식**
- 노드 카운터는 쓰레드마다 따로 둡니다(`relaxed` 원자 변수).
- 메인 쓰레드는 `(nodes & 1023) == 0`일 때만 다음을 확인합니다.
  - 경과 시간
  - 전체 노드 합(모든 쓰레드 카운터를 더함)
- 제한에 도달하면 `stop`(atomic) 플래그를 세웁니다. 헬퍼 쓰레드는 매 노드에서 이 플래그만 읽습니다.

**soft와 hard 제한**
- **soft limit**: 다음 IDS 반복을 시작할지 판단하는 기준입니다.
  - 기본 공식: `soft = remaining/30 + inc·3/4`, `hard = min(remaining/4, soft·4)`.
  - 수당 시간만 지정했다면 soft와 hard 모두 그 값입니다.
  - 직전 반복 시간 × 2가 남은 soft 시간을 넘으면 다음 반복을 시작하지 않습니다.
- **hard limit**: 도달하면 즉시 중단합니다.

**중단되었을 때 결과 처리**
- 끝까지 완료된 마지막 반복의 최선수를 씁니다.
- 예외: 중단된 반복에서 첫 수의 탐색이 끝났고 그 점수가 기존보다 좋으면 그 수를 채택합니다.

**깊이 제한의 정확한 의미**
- 반복 깊이 d는 `depth` 제한을 넘지 않습니다.
- 체크 연장은 `ply < 2·d` 범위에서만 허용합니다.
- QS는 깊이 제한과 별개로 진행합니다. QS까지 포함한 최대 도달 깊이는 `seldepth` 통계로 보고합니다.

### 4.2 노드 탐색 흐름 (Negamax + PVS)
```
search<NodeType>(pos, α, β, depth, ply, cutNode):
  if depth <= 0: return qsearch(...)
  노드 수 증가 / 메인 쓰레드: 1024 배수에서 시간·노드 검사
  if stop: return 0
  if ply>0: 무승부 → 0, mate distance pruning
  TT probe:
     tte.depth >= depth && bound가 β/α와 맞음 && !PV → 컷(mate 보정 후 값 반환)
  staticEval: TT의 eval 또는 evaluate() (stm 기준)
  if 체크 중: 가지치기 생략 → 회피 수 탐색
  [Phase 2] Reverse futility: !PV, depth<=6, eval - 80·depth >= β → eval 반환
  Null Move:
     조건: !PV, eval >= β, 이전 수가 null이 아님, 우리 쪽 non-pawn 재료 > 0, depth >= 3
     R = 3 + depth/4 + min(3, (eval-β)/200)
     v = -search(null 이동 후, -β, -β+1, depth-1-R)
     if v >= β:
        검증 탐색: v2 = search(pos, β-1, β, depth-R, ply, NMP 금지)  ← 추크츠방 방지
        if v2 >= β: return v (mate 점수면 β)
  [Phase 2] IIR: TT 수가 없고 depth>=4 → depth -= 1
  MovePicker 루프:
     합법성 검사(is_legal), moveCount++
     [Phase 2] LMP / futility / SEE pruning (조용한 수, 낮은 깊이)
     연장: gives_check && see_ge(m,0) → +1 (ply < 2·rootDepth)
     do_move
     if moveCount == 1: v = -search<PV>(..., -β, -α, d-1)
     else:
        LMR: depth>=3, moveCount > 1+PV, 조용한 수이거나 나쁜 캡처,
             r = lmr[depth][moveCount] (- PV, - 체크 주는 수, + cutNode, - 히스토리/8192)
        v = -search(..., -α-1, -α, d-1-r)
        if v > α && r>0: v = -search(..., -α-1, -α, d-1)
        if v > α && v < β: v = -search<PV>(..., -β, -α, d-1)
     undo_move
     α/최선 갱신, β 컷 → 킬러·히스토리·카운터무브 갱신 후 break
  합법수 0 → 체크면 -MATE+ply, 아니면 0
  TT store(bound, depth, value(mate 보정), staticEval, bestMove)
```
- `lmr[d][m] = 0.75 + ln(d)·ln(m)/2.25` 테이블은 init 때 계산합니다.
- [Phase 2]로 표시한 기법은 원안에는 없던 추가 기법입니다. M5 이후 벤치와 SPRT로 효과가 확인될 때만 켭니다(설정 스위치 `prune_rfp|iir|lmp|futility|see` 제공).
- **M10 결과 (v1.1)**: 기법마다 현재 탐색(v2) 대비 SPRT(0, 10)를 돌렸습니다. 조건은 HCE, 수당 20ms, 동시 4판, 조기 판정 켬, 최대 800판입니다.

  | 기법 | 결과 | 판정 | 기본값 |
  |---|---|---|---|
  | RFP (`eval − 80·depth ≥ β`, depth ≤ 6) | +162 =66 −83 (311판), +90 Elo | H1 | **켬** |
  | IIR (TT 수 없음, depth ≥ 4 → −1) | +333 =161 −306 (800판), +12 Elo | 미판정 | 끔 |
  | LMP (!PV, depth ≤ 8, 조용한 수 moveCount ≥ 3 + depth²) | +182 =70 −100 (352판), +83 Elo | H1 | **켬** |
  | Futility (depth ≤ 6, `eval + 100 + 100·depth ≤ α`, 조용한·체크 아닌 수) | +184 =66 −101 (351판), +84 Elo | H1 | **켬** |
  | SEE 가지치기 (조용한 수 SEE < −50·d, 캡처 SEE < −100·d, depth ≤ 6) | 단독 +351 =126 −257 (734판), +45 Elo / 위 셋에 더하면 +342 =165 −293 (800판), +21 Elo 미판정 | 조합에서 미판정 | 끔 |

  - 네 기법을 모두 켠 탐색은 v2 대비 +52 =7 −7(66판, 약 +289 Elo, H1)이었습니다.
  - 미판정은 게이트 규칙과 같이 불합격으로 처리했습니다. 그래서 기본값은 RFP·LMP·Futility입니다(`test match` 프리셋 `v3`, 이전 탐색은 `v2`).
  - 측정은 HCE로 했습니다. 학습 망(NNUE)에서는 평가 분포가 달라 효과가 다를 수 있으니, 좋은 망이 생기면 `test match nnue:…` 대신 `v3`/`v2` 비교를 다시 해 보길 권합니다.
  - 벤치(깊이 9) 노드 수: HCE 1,851,304 → **367,460**, NNUE 1,546,688 → **315,488**.

**Quiescence Search**
- 체크가 아니면 stand-pat을 합니다: `eval >= β → 반환`, `α = max(α, eval)`.
- 탐색 수는 `CAPTURES` 단계만 씁니다.
  - SEE가 음수인 캡처는 제외합니다.
  - delta pruning: `eval + 잡히는 기물 가치 + 200 < α`이면 건너뜁니다.
- 체크 중이면 `EVASIONS` 전체를 탐색합니다.
- TT는 depth 0으로 조회하고 저장합니다.

### 4.3 IDS와 루트
- 반복 깊이 d = 1, 2, …
- d ≥ 4부터 aspiration window를 씁니다.
  - 창은 `prevScore ± 25`로 시작합니다.
  - 실패하면 실패한 쪽 창을 2배씩 넓힙니다.
- **루트 수 정렬**: 원안의 "IDS 이전 평가치로 정렬"을 루트에 적용합니다.
  - 기준은 직전 반복의 점수이고, 같으면 직전 반복에서 그 수의 서브트리 노드 수입니다.
- 루트 수마다 `RootMove { move, score, prevScore, pv, nodes }`를 저장합니다.

### 4.4 TT (`tt.h`)
- 엔트리 10바이트:
  - `key16`, `move16`, `value16`, `eval16`, `depth8`, `genBound8`(gen 5bit + PV 1bit + bound 2bit)
- 클러스터: 엔트리 3개 + 패딩 = 32바이트입니다. 인덱스는 `mulhi64(key, clusterCount)`로 구합니다.
- **사용 규칙**: `tte.depth >= depth`이고 bound 조건이 맞을 때만 점수 컷에 씁니다.
  - EXACT: 항상
  - LOWER: `≥ β`일 때
  - UPPER: `≤ α`일 때
  - 깊이가 모자란 엔트리도 TT 수와 staticEval은 항상 씁니다.
- **교체**: 같은 키면 다음 중 하나일 때 갱신합니다.
  - 새 결과가 더 깊음
  - EXACT 결과
  - 다른 세대 엔트리
  
  같은 키가 없으면 클러스터에서 `depth - 8·age`가 최소인 엔트리를 교체합니다.
- **대국 간 유지**: `new_search()`는 세대만 증가시킵니다.
  - `tt_keep_between_games = true`(기본)이면 새 대국에서도 TT를 지우지 않습니다.
  - 명령 `clearhash`로 명시적으로 비울 수 있습니다.
- mate 점수는 저장할 때 `+ply`, 꺼낼 때 `-ply`로 보정합니다.
- `hashfull()`: 앞 1000개 클러스터 중 현재 세대 엔트리의 비율(‰)입니다.
- **색 반전 공유는 사용하지 않습니다.**

### 4.5 Lazy SMP (`threads.h`)
- N개 쓰레드가 같은 루트에서 IDS를 수행합니다.
- 공유하는 것: TT, `stop` 플래그, 노드 카운터.
- 쓰레드마다 따로 두는 것: Position 사본, 히스토리, 킬러, accumulator 스택, 평가 캐시.
- **깊이 분산**: 헬퍼 쓰레드 i는 skip 테이블에 따라 일부 깊이를 건너뜁니다.
  - 예: 홀수 번째 헬퍼는 d+1부터 시작합니다.
  - 목적은 탐색 다양성 확보입니다.
- 시간, 노드 제한과 출력은 **메인 쓰레드만** 담당합니다.
- **결과 선택**: 완료 깊이와 점수를 기준으로 투표해 최선 쓰레드를 고릅니다. 기본은 메인 쓰레드 결과이고, 헬퍼가 더 깊게 완료했고 점수가 높으면 헬퍼 결과를 씁니다.
- **모바일 고려**: 기본 쓰레드 수 = `hardware_concurrency / 2`(빅코어 추정), 최대 설정 가능.
- **학습 시 병렬화**: Lazy SMP 대신 **게임 단위 병렬**을 씁니다. 워커마다 쓰레드 1개 엔진과 작은 TT를 둡니다. 더 효율적이기 때문입니다.

### 4.6 근사 최선수 랜덤 선택 (`root_select.h`)
- 설정(`SelectionPolicy`):

| 키 | 의미 |
|---|---|
| `random_margin` (cp) | 0이면 끔 |
| `random_until_ply` | 0이면 항상 |
| `random_max_candidates` | K, 기본 4 |
| `random_mode` | `uniform` 또는 `weighted`(점수 차 기반 softmax, 온도 `random_temp`) |

- 알파베타에서는 최선수 외의 수에 정확한 점수가 없습니다. 그래서 탐색이 끝난 뒤 **null-window 검증**을 합니다.
  1. 후보 = 루트 정렬 상위 K개 중 최선수를 뺀 수들입니다.
  2. 각 후보에 대해 깊이 `d-1`로 `search(m, best-margin-1, best-margin)`를 실행합니다.
  3. 결과가 `≥ best - margin`이면 후보로 채택합니다.
  4. 검증 비용은 원래 탐색 시간의 약 20% 상한을 따르고, 초과하면 남은 후보 검증을 생략합니다.
- 깊이 1(학습 FAST 모드)에서는 루트의 모든 수를 full window로 탐색해 정확한 점수를 얻으므로 검증이 필요 없습니다.
- 랜덤 선택은 메인 쓰레드의 결과에만 적용합니다. 통계에는 "선택된 수 / 원래 최선수 / 후보 수"를 표시합니다.

### 4.7 통계 (`stats.h`)

**반복마다 표시하는 정보 (IterationInfo)**

| 항목 | 내용 |
|---|---|
| 깊이 | depth, seldepth |
| 점수 | 내부는 차례 기준. CLI는 백 기준으로 변환해 표시(UCI는 규약대로 차례 기준), bound(정확/하한/상한) |
| 노드와 속도 | nodes, nps |
| 시간 | 경과 ms |
| 해시 | hashfull(‰) |
| 최선 수순 | PV |

**탐색이 끝난 뒤 요약 (SearchStats)**

| 범주 | 항목 |
|---|---|
| TT | probe 횟수, hit 비율, 컷 수 |
| 컷오프 품질 | 첫 수 컷오프 비율(수 정렬 품질 지표) |
| Null move | 시도, 성공, 검증 실패 횟수 |
| LMR | 적용 횟수, 재탐색 비율 |
| QS | QS 노드 비율 |
| 분기율 | 유효 분기율(EBF) |
| 쓰레드 | 쓰레드별 노드 수 |
| 랜덤 선택 | 선택 결과 |

**대국 통계 (GameStats)**
- 수별 평가치 이력(텍스트 그래프)
- 수별 깊이, 노드, 시간
- 엔진 평균 NPS

CLI 표시 예시:
```
d 12/19  +0.45 (백)  nodes 3,452,100  nps 412k  2.37s  hash 23.4%  tt 41%
pv: e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7
```

---

## 5. 평가

### 5.1 수작업 평가 (HCE, `hce.h`)

#### 5.1.1 공통 원칙
- 평가값의 단위는 centipawn이고, `evaluate_hce()`는 **차례 기준** 값을 반환합니다. 내부 합산은 백−흑으로 하고 마지막에 한 번만 부호를 맞춥니다. 카테고리 분해표(`eval` 명령)는 표시용이라 백/흑/백−흑으로 보여 줍니다.
- **Tapered eval**: 모든 세부 항목은 `(mg, eg)` 쌍으로 정의합니다.
  - `phase = N·1 + B·1 + R·2 + Q·4` (최대 24)
  - `score = (mg·phase + eg·(24-phase)) / 24`
- **항목 소유권**: 하나의 요소는 하나의 카테고리에서만 점수를 받습니다. 이중 계산을 막기 위해서입니다. 아래 표의 "소유" 열이 기준입니다.
- **계산 순서와 재사용**: 공격 맵을 먼저 계산하고 이후 항목들이 재사용합니다.
  - 쪽별, 기물종별 공격 비트보드
  - 2중 공격 맵
  - 폰 공격
  - 킹 존
- 폰 구조 전용 항목은 `pawn_cache`(pawnKey 기준)로 캐싱합니다.
- `evaluate_breakdown()`은 카테고리별 (백, 흑, 합계)를 반환하고, CLI `eval` 명령에서 표시합니다.
- **대칭 요구**: `hce(pos) == -hce(flip(pos))`. 단위 테스트로 검증합니다.

#### 5.1.2 카테고리와 배수
순위가 높을수록 배수가 큽니다.
- 기물 점수(배수 1.00)는 cp 단위를 정의하는 기준점입니다. 그래서 순위 8위이면서도 원래 값의 크기가 커서 재료 손실을 가볍게 보지 않습니다.
- 각 카테고리 값 = Σ(세부 항목 원점수) × 카테고리 배수.

| 순위 | 카테고리 | 배수(초기) | 컨셉 반영 |
|---|---|---|---|
| 1 | 킹 안전 | 1.50 | 상대 킹의 도주로 제한과 킹 존 압박 강조, 엔드게임 몰아붙이기(mop-up) 포함 |
| 2 | 주도권 | 1.40 | 정적으로 계산 가능한 강제수와 위협만 사용 |
| 3 | 기동성 | 1.30 | **상대 안전 수 감소(제한)** 항목에 큰 가중치 |
| 4 | 기물 조화 | 1.20 | |
| 5 | 기물 침투 | 1.15 | |
| 6 | 중앙 제어 | 1.10 | **공간(space)** 세부 항목 추가 |
| 7 | 약점 | 1.05 | |
| 8 | 기물 점수 | 1.00 | cp 기준점 |
| 9 | 폰 구조 | 0.90 | |
| (10) | 전술 | — | 제거 |

배수와 세부 가중치는 모두 `hce_weights.h`의 구조체에 있고 `nets/hce.cfg`로 저장하고 불러올 수 있습니다. 나중에 Texel 튜닝(선택 기능)으로 자동 조정할 수 있습니다.

#### 5.1.3 세부 항목 (초기값 mg/eg, cp)

**8. 기물 점수 (동적)**

| 항목 | 값 |
|---|---|
| 폰 | 100 / 100 (고정) |
| 나이트 | 310 / 290, 아군 폰이 5개를 넘을 때 폰 1개당 +6 (닫힌 포지션 보너스) |
| 비숍 | 330 / 320, 중앙 4파일의 폰 수가 적을수록(열린 포지션) 폰 1개당 +5 |
| 룩 | 480 / 530, 열린 포지션일수록 +, 폰이 많을수록 폰 1개당 -3 |
| 퀸 | 950 / 1000 |

- **열린/닫힌 판정**: 중앙 파일(c~f)의 폰 수와 서로 막힌 폰 쌍의 수로 판정합니다.

**1. 킹 안전 (소유: 킹 존 공격, 도주로, 킹 근처 파일과 대각선, 폰 방패와 폰 폭풍, mop-up)**
- **킹 존 공격**: 기물종별 공격 단위를 둡니다(N 2, B 2, R 3, Q 5). 공격자가 2개 이상일 때만 `table[단위합]`의 비선형(대략 제곱) 벌점을 적용하며, 최대 500입니다.
- **안전한 체크 칸**: 상대가 체크를 걸 수 있고 우리가 방어하지 못하는 칸입니다. (v0.6) 고정 벌점이 아니라 **킹 존 공격 단위에 더합니다**(종류별 N 3, B 2, R 3, Q 3). 따라서 공격자가 2개 이상일 때만 비선형 벌점으로 반영되고, 후속 공격이 없는 '의미 없는 체크' 가능성은 점수가 되지 않습니다. (M4의 고정 벌점 N 80, B 50, R 90, Q 70은 체크를 둘 수 있다는 것만으로 0.5~0.9점을 주어 평가를 왜곡했습니다. 비교용으로 `HceWeights::m4()`에 남겨 두었습니다.)
- **도주로**: 킹이 이동할 수 있는 안전한 칸 수입니다. 0칸 -60, 1칸 -30, 2칸 -10입니다. **상대 킹에 대해 대칭으로 적용되므로 상대 도주로를 막는 것이 곧 가점입니다.**
- **킹 근처 파일**: 킹 파일과 인접 파일이 열린 파일이면 -25, 반열린 파일이면 -12. 상대 룩이나 퀸이 그 파일에 있으면 배가합니다.
- **약한 대각선**: 킹 대각선을 폰이 막지 않고, 상대 비숍이나 퀸이 그 대각선 색 칸을 통제하면 -20.
- **폰 방패**: 킹 앞 2랭크 이내의 아군 폰 하나당 +12 / +0. 폰 폭풍(상대 폰 접근)은 거리별 -5~-20.
- **mop-up (eg)**: 재료에서 +200 이상 앞설 때만 적용합니다.
  - 상대 킹이 가장자리나 코너에 가까울수록 +, 두 킹이 가까울수록 +.
  - 목적은 체크메이트로 마무리하는 것입니다.

**2. 주도권 (소유: 강제수, 위협, 템포)**
- 템포(둘 차례인 쪽): +15 / +5
- ~~안전한 체크 가능 수 1개당 +8~~ (v0.6 제거: 킹 안전의 같은 특징을 두 번 세는 중복이었음. 가중치 기본 0)
- 위협(threat): 기물 가치 이상의 기물을 공격하는 경우
  - 폰이 기물을 공격: +45
  - 마이너 기물이 룩이나 퀸을 공격: +35
  - 룩이 퀸을 공격: +30
- 다음 수에 안전하게 폰 전진으로 위협을 만들 수 있으면 +10
- **(제거된 항목: "평가치를 내리지 않는 수의 개수")**

**3. 기동성 (소유: 안전 이동 칸, 핀으로 인한 제한, 상대 제한, 갇힌 기물)**
- 기물종별 안전 이동 칸 수를 테이블로 점수화합니다(N 0..8, B 0..13, R 0..14, Q 0..27).
  - 안전 칸 = 아군 기물이 없고 상대 폰이 공격하지 않는 칸입니다.
- **핀 제한**: 킹으로 핀된 기물은 그 기물 가치의 10%를 벌점으로 받습니다. 가치가 더 높은 기물로 핀된 경우(상대적 핀)는 5%입니다.
- **상대 제한(컨셉 핵심)**: 상대 전체 안전 이동 칸 합이 줄어들수록 가점입니다. 기동성 테이블이 대칭으로 계산되므로 이 효과가 이미 들어 있습니다. 여기에 더해 안전 칸이 1개 이하인 상대 기물(갇힘)마다 +25 / +35를 줍니다.
- **(제거된 항목: "전략적 의미 있는 수의 개수")**

**4. 기물 조화 (소유: 아웃포스트, 비숍 쌍, 배터리, 파일 위 룩, 과부하, 협공)**
- 나이트 아웃포스트(상대 폰이 공격할 수 없고 아군 폰이 보호하는 칸): +30 / +20. 비숍 아웃포스트: +15 / +10.
- 비숍 쌍: +40 / +60
- 룩: 열린 파일 +25 / +15, 반열린 파일 +12 / +8, 더블 룩(배터리) +15
- 퀸과 룩, 퀸과 비숍 배터리(같은 선에서 같은 목표를 향함): +12
- **과부하**: 혼자서 공격받는 아군 기물 2개 이상을 지키는 기물 1개당 -20. 정적 계산만 합니다.
- **협공**: 상대 기물이나 칸 하나를 아군 기물 2개 이상이 공격하고 상대 방어 수보다 많으면 +8씩(상한 5개)
- (보호된 기물 수는 "약점"이 소유하므로 여기서는 세지 않습니다.)

**5. 기물 침투 (소유: 상대 진영 기물)**
- 대상: 상대 진영(백 기준 5~8랭크)에 있는 폰 이외 기물. 기본점은 6~8랭크가 +10, 5랭크가 +5입니다.
- 가점 조건:

| 조건 | 가점 |
|---|---|
| 보호받고 있음 | +10 |
| 퇴로 있음 (뒤쪽 안전 칸 ≥ 1) | +5 |
| 상대 약점(고립 폰, 구멍 칸)을 공격 | +10 |
| 상대 킹 존에 닿음 | +12 |
| 그 기물이 막는 상대 이동 칸 1개당 | +2 (상한 +16) |
| 상대 폰이 영원히 공격할 수 없는 칸 (지속 가능) | +15 |

- 감점 조건: 더 싼 상대 기물에 공격받으면서 보호가 부족하면 -20입니다.

**6. 중앙 제어 (소유: 중앙 점유, 중앙 공격, 중앙 기물 안전, 공간)**
- 점유: d4/e4/d5/e5에 있는 기물. 폰 +20, 기물 +10.
- 확장 중앙(c3–f6)은 절반 점수입니다.
- 중앙 공격: 칸당 공격 기물의 가치에 반비례해 점수를 줍니다.
  - 폰 +6, 마이너 기물 +4, 룩 +2, 퀸 +1
  - 가치가 낮은 기물로 통제할수록 가점이 큽니다.
- 중앙 기물 안전: 중앙에 있는 기물이 상대에게 공격받고 보호가 없으면 -15.
- **공간(컨셉)**: 상대 진영의 칸 중 우리 공격 수가 상대보다 많은 칸 1개당 +3 / +1입니다.
  - 아군 폰 체인 뒤의 안전한 칸(전통적인 space 항목)도 +2씩 줍니다.
  - non-pawn 기물 수가 많을수록 가중합니다(중반 위주).

**7. 약점 (소유: 방어/보호 상태, 고립 기물, 약한 색 칸, 구멍)**
- 공격받고 보호가 없는 기물(hanging): 기물 가치의 15%를 벌점으로 받습니다. 공격받지 않고 보호만 없으면 -5입니다.
- 보호받는 기물: +3 (이 항목 하나로 "보호/비보호"를 모두 처리합니다).
- 고립된 기물: 반경 2칸 안에 아군 기물이 없고 보호도 없으면 -10.
- 약한 색 칸: 한 색의 비숍을 잃었고, 그 색 칸에 있는 아군 폰이 적으며, 상대가 그 색 비숍을 갖고 있으면 -20.
- 구멍(hole): 아군 진영에서 아군 폰이 영원히 공격할 수 없고 상대 기물이 점유할 수 있는 칸입니다. 중앙 근처면 -8씩.

**9. 폰 구조 (소유: 폰 고유 구조, 캐시 대상)**

| 항목 | 점수 (mg / eg) |
|---|---|
| 더블 폰 | -12 / -25 |
| 고립 폰 | -12 / -18 |
| 뒤쳐진 폰 | -10 / -12 |
| 폰 체인(보호받는 폰) | +8 / +6 |
| 통과 폰 | 랭크별 테이블 (예: 7랭크 +100 / +180) |

통과 폰 보너스:
- 연결된 통과 폰: +30% 추가
- 프로모션 경로가 비어 있음: +20%
- 보호받는 통과 폰: +15%
- 엔드게임에서 아군 킹 거리 - 상대 킹 거리로 가감
- "규칙의 사각형"(폰과 프로모션 칸이 이루는 정사각형)을 상대 킹이 벗어났고 폰 엔드게임이면 큰 가점

(킹 보호 폰은 "킹 안전"이 소유합니다.)

### 5.2 NNUE (`nnue_*.h`)

#### 5.2.1 구조
```
입력(관점별): 768 piece-square + 12 부가 특징
  - 캐슬링 4 (우리 K, 우리 Q, 상대 K, 상대 Q)
  - 앙파상 파일 8
Feature Transformer: 780 → H (H=256, 컴파일 상수)   ×2 관점 (가중치 공유)
활성화: SCReLU (clamp(x,0,QA)^2)
출력: concat[us, them] (2H) → 1
```
- **차례(side-to-move)**: 별도 입력으로 넣지 않습니다. concat 순서 `[둘 차례인 쪽 관점, 상대 관점]`에 담깁니다.
  - 이 방식은 색 대칭이 구조적으로 보장되어 학습 효율이 높습니다.
- **출력 규약**:
  - 망은 관점 순서로 이미 차례를 구분하므로, **출력(차례 기준 cp)을 변환 없이 그대로** 씁니다.
  - `nnue::evaluate()`, `eval::evaluate()`, 탐색, TT, 학습 데이터와 타깃이 모두 차례 기준입니다. 불필요한 백 기준 왕복 변환이 없습니다.
  - 백 기준 변환(`search::white_view`)은 CLI에서 사람에게 보여 줄 때만 합니다. UCI `score`는 규약상 원래 차례 기준입니다.
- **양자화**:
  - Feature Transformer: int16, QA=255
  - 출력 가중치: int16, QB=64
  - 최종값 = `out / (QA·QB) · SCALE`, SCALE=400 → cp
  - 정수 계산 순서(M7): `sum = Σ clamp(acc,0,QA)²·w` (단위 QA²·QB) → `out = sum / QA + outB` (outB 단위 QA·QB) → `cp = out · SCALE / (QA·QB)`. 결과는 메이트 범위 밖(±MATE_IN_MAX_PLY−1)으로 자른다.
  - SCALE은 파일 헤더 값을 쓴다(망마다 다를 수 있음). QA·QB·H는 엔진 상수와 같아야 불러온다.
- 학습 단위: 망 출력 1.0 = **100cp**. 즉 cp/100로 학습하고, **내보낼 때 SCALE=100으로 저장합니다(v0.8 확정)**. 가중치는 그대로 양자화(FT ×QA, 출력 ×QB, 편향 ×QA·QB)하므로 정밀도 손실이 없습니다.
- 이후 확장 후보(아키텍처 버전 필드로 구분): 킹 버킷(HalfKA), 출력 버킷(재료 수 기준).

#### 5.2.2 증분 갱신과 캐시 ("이전 정보 재활용")
- **Accumulator 스택**: 탐색 쓰레드마다 `acc[MAX_PLY+1]`을 둡니다.
  - `do_move`는 DirtyPieces만 기록하고(계산 비용 0) "미계산" 표시만 합니다.
  - `evaluate()`가 호출될 때 마지막으로 계산된 조상 노드부터 차례로 갱신합니다(지연 갱신).
  - 그래서 평가하지 않고 컷오프된 노드는 비용이 0입니다.
- **부가 특징(캐슬링/앙파상)**: 캐슬링 권리나 앙파상 칸이 바뀔 때 해당 특징을 ±로 갱신합니다.
- **루트 캐시**: 쓰레드마다 "마지막으로 계산한 전체 포지션의 accumulator + 비트보드"를 보관합니다.
  - 새 탐색(다음 수, 같은 대국, 무르기)의 루트 accumulator는 처음부터 계산하지 않고 비트보드 차이만 반영해 만듭니다.
- **평가 캐시**: 쓰레드마다 `key → eval` 캐시를 둡니다(기본 16K 엔트리). TT에 저장된 staticEval과 함께 쓰면 같은 포지션을 다시 평가하지 않습니다.
- 대국이 끝나도 루트 캐시와 TT는 유지합니다(설정으로 끌 수 있음).

#### 5.2.3 파일 포맷 (`.nnue`)
```
magic "DLS3NNUE" | version u32 | arch_hash u32 | H u32 | QA u32 | QB u32 | SCALE u32
ft_weights int16[780·H] | ft_bias int16[H] | out_weights int16[2H] | out_bias int32
checksum u32
```
- 모든 값은 리틀엔디언, checksum은 앞의 모든 바이트의 CRC-32(IEEE). H=256이면 파일 크기 400,936바이트.
- 불러올 때 magic, 버전, arch_hash(구조 식별값), H/QA/QB, 파일 크기, 체크섬을 차례로 검사하고 하나라도 어긋나면 거부한다(기존 망 유지).
- 저장은 `atomic_save`(임시 파일 → fsync → rename)로 해서 중단돼도 반쯤 쓴 파일이 남지 않는다.

### 5.3 평가 디스패처 (`evaluate.h`)

엔진의 평가치는 사용자가 고른 모드 하나로 계산합니다. 상황(재료, 망 유무 등)에 따라 모드를 자동으로 바꾸지 않습니다.

| 모드 | 동작 |
|---|---|
| `nnue` (기본) | NNUE만으로 평가 |
| `hce` | 수작업 평가만으로 평가 |
| `hybrid` | `eval = (1-w)·NNUE + w·HCE` (둘 다 차례 기준 cp). w = `hce_weight`, 0.0~1.0, 기본 0.3 |

- `hybrid`는 매 노드에서 두 평가를 모두 계산하므로 `nnue`보다 느립니다. 평가 캐시는 섞은 최종값을 저장합니다.
- `hce_weight`를 바꾸면 TT를 비웁니다(모드 변경과 같은 이유).
- `hybrid`도 망이 필요합니다. 망이 없으면 `nnue`와 마찬가지로 탐색을 거부합니다.

- `nnue` 모드인데 망 파일을 불러오지 못하면 HCE로 자동 전환하지 않습니다. 오류를 출력하고 탐색을 시작하지 않습니다(`hybrid`도 같음). 안내 문구: "`net <file>`로 망을 지정하거나 `evalmode hce`로 모드를 바꾸세요".
- 모드를 바꾸면 TT를 비웁니다. TT에 저장된 staticEval과 점수가 이전 모드의 값이기 때문입니다.
- 학습(자기대국, 게이트 대국)의 엔진은 항상 `nnue` 모드로 고정합니다. 설정으로도 바꿀 수 없습니다.
- 학습 코드에서 HCE를 호출하는 곳은 `selfplay.h`의 샘플 기록 단계 하나뿐입니다(정답 구성요소 `hce`, `hce_prev_own` 계산). 탐색, 수 선택, 조기 판정, 시작 포지션 선택에는 HCE를 쓰지 않습니다.

---

## 6. 학습

### 6.1 공통
- 실행 단위: `runs/<name>/`
```
config.cfg         학습 설정 (kvconfig)
checkpoint.bin     현재 상태 / checkpoint.prev.bin 직전 상태
data/gen_00012.bin 세대별 샘플
nets/gen_00012.nnue  세대별 양자화 망 / nets/best.nnue 게이트 통과 망
log.csv            세대, 게임 수, 샘플 수, train/val loss, 게이트 결과, 소요 시간
```
- **샘플 포맷 (PackedSample, 40바이트, LE)**

| 필드 | 크기 | 내용 |
|---|---|---|
| occupancy | 8 | 점유 비트보드 |
| pieces | 16 | 니블×32 (기물 코드) |
| flags | 1 | stm(1) · castling(4) · ep 유무(1) · HCE 기록 여부(1) |
| ep_file | 1 | |
| rule50 | 1 | |
| result | 1 | int8, 그 포지션의 차례 기준 +1/0/-1 |
| plies_to_end | 2 | u16, 게임 끝까지 남은 수 |
| search_score | 2 | int16 cp, 차례 기준 (FAST는 깊이 1 점수) |
| hce | 2 | int16 cp, 차례 기준 (정답 계산용, 미사용 시 0) |
| hce_prev_own | 2 | int16 cp, 차례 기준: 같은 쪽이 직전에 둔 수 직후의 HCE (s_t와 차례가 같음) |
| ply | 2 | u16 |
| pad | 2 | |

- `hce`와 `hce_prev_own`은 정답 계산에만 쓰는 값입니다. FAST는 항상 기록하고, DEEP는 `h > 0`이거나 `record_hce = true`일 때만 계산해 기록합니다. 그 외에는 0과 "HCE 없음" 플래그를 기록해 자기대국 속도를 아낍니다.
- 타깃은 저장하지 않고 **구성 요소**를 저장합니다. 학습할 때 설정에 맞춰 타깃을 계산하므로 가중치를 바꿔도 데이터를 다시 만들 필요가 없습니다.
- **손실**: 망 출력과 타깃 모두 cp/100 단위의 MSE를 기본으로 씁니다. 선택으로 Huber(δ=1.0)나 시그모이드 공간 손실(`sigmoid(x/4)`)을 쓸 수 있습니다.
- **클리핑**: 타깃은 ±20(=2000cp)으로 자릅니다. 메이트 점수는 ±20으로 대체합니다.
- **증강**: 색 반전은 하지 않습니다(v0.8). 망 입력이 `[차례 관점, 상대 관점]`이라 색 반전한 포지션의 입력이 원래와 완전히 같아 효과가 없기 때문입니다. 좌우 미러(`mirror_aug`, 기본 끔)는 캐슬링 권리가 없는 샘플에만 확률 0.5로 적용합니다.
- **옵티마이저**: AdamW (lr 1e-3, β 0.9/0.999, wd 1e-5), **세대 단위 스텝 감쇠** `lr · lr_decay^⌊gen / lr_decay_gens⌋` (기본 0.5, 20세대).
  - Feature Transformer는 그 배치에서 활성화된 행만 갱신하는 희소 지연 Adam입니다.
  - 가중치는 FT·출력 모두 `|w| ≤ 1.98`로 자릅니다(M8 확정). FT: `1.98·QA = 505`라 활성 특징 37개+편향이 모두 최대여도 accumulator 19,190 < 32,767. 출력: `1.98·QB = 127`이라 `Σ QA²·|w|` = 2.11e9 < 2³¹로 int32 SIMD 경로가 항상 성립합니다.
- **학습 병렬화**: 배치를 **고정 8조각**으로 나눠 조각별 기울기 버퍼를 만들고 조각 순서대로 합칩니다. 쓰레드는 조각을 나눠 맡기만 하므로 결과가 쓰레드 수와 무관하게 비트 단위로 같습니다.
- **세대 루프**: `자기대국(games_per_gen) → 학습(epochs, 최근 window_gens 세대) → 양자화 → 자기대국 엔진 갱신 → [게이트] → 체크포인트`

### 6.2 무작위 합법 포지션 생성 (`random_pos.h`)
**생성 절차**
1. 쪽별 기물 구성을 무작위로 정합니다.
   - 폰 0–8개
   - 기물 수는 표준 구성 + 프로모션 가능 수 이내: 쪽별 `추가 Q/R/B/N 수 ≤ 8 - 폰 수`, 전체 ≤ 16
   - 분포 설정 `material_profile`: `uniform` / `game_like`(중반·엔드게임 비율을 실제 게임과 비슷하게) / `balanced`(두 쪽 재료 차 ≤ 설정값). **기본 `game_like`** (v0.8)
     - `uniform`: 쪽별 폰 0~8, N·B·R 0~2, Q 0~1 독립 추첨
     - `game_like`: 진행도 t~U(0,1)를 두 쪽이 공유하고, 표준 기물을 각각 확률 `1−0.9t`(폰 `1−0.7t`)로 남김
     - `balanced`: `game_like` 중 재료 차 ≤ `max_material_diff`(기본 300cp)만
     - 프로모션 기물: 쪽별로 확률 `promo_prob`(기본 0.05)씩 Q/R/B/N을 추가(폰 수 제한 안에서)
2. 배치: 킹 1개씩(인접 금지), 폰은 2~7랭크에만, 나머지는 빈 칸에 무작위로 둡니다.
3. 차례를 무작위로 정합니다.
4. 캐슬링 권리는 킹과 룩이 원래 자리에 있을 때만 확률 p로 부여하고, 앙파상은 없음, 50수 카운터는 0입니다.

**거부 조건 (하나라도 해당되면 다시 생성)**
- 차례가 아닌 쪽 킹이 체크 상태
- checkers가 3개 이상이거나 불가능한 더블 체크(엄격 모드: 둘 다 비슬라이더, 폰+폰, 비숍+비숍, 룩+룩)
- 합법수 없음 (체크메이트나 스테일메이트)
- 기물 불충분
- (선택) 재료 차 `> max_material_diff`(`balanced` 프로필). 포지션을 고를 때도 HCE는 쓰지 않습니다.

**옵션**
- `start_mix`: 무작위 포지션 대신 "시작 배치 + 무작위 8수"로 시작하는 게임의 비율. **기본 0.3 (v0.9)**. 시작 배치는 Chess960 960개 중 하나를 고르게 뽑습니다(518번 = 표준). 그래서 캐슬링·앙파상·프로모션 등 체스의 모든 요소가 있는 포지션을 다양하게 얻습니다.
  - 측정(FAST, 300판): 캐슬링 권리가 남은 샘플 비율은 start_mix 0.3에서 13.6%, 0.4에서 16.8%입니다(0이면 0.1% 미만).
- 검증: `test random-pos N`으로 N개를 만들어 합법성 검사를 통과하는지 확인합니다.

### 6.3 모드 A — FAST (깊이 1, HCE가 섞인 정답으로 학습)
- 목적: 빠르게 많은 게임을 두어 HCE의 판단을 NNUE로 옮기는 것(부트스트랩).
- HCE는 아래 타깃의 `H_t`, `I_t`를 계산할 때만 씁니다. 대국 중 수를 고르는 평가는 NNUE만 사용합니다.
- 대국 엔진: NNUE, **깊이 1 + QS**(QS는 설정으로 끌 수 있음), 쓰레드 1개, 게임 단위 병렬.
  - 첫 세대에서 망 파일이 없으면 무작위 초기화된 망으로 둡니다. 첫 세대의 게임 품질은 낮지만, 타깃에 HCE 항이 있어서 첫 학습부터 HCE 방향으로 수렴합니다.
- 탐험:
  - 루트의 모든 수에 정확한 점수가 있으므로 `random_margin`(기본 30cp) 안에서 랜덤 선택합니다.
  - 여기에 ε-무작위 수(기본 5%)를 더합니다.
- 게임 길이 상한은 `max_plies`(기본 300)이고, 넘으면 무승부로 판정합니다.
- 깊이 1 탐색에도 노드 상한 `fast_max_nodes`(기본 20,000)를 둡니다(v0.8). 무작위 포지션에서 QS가 폭주하는 경우를 막으며, 쓰레드 1개라 결과는 결정적입니다.
- 샘플의 `search_score`는 둔 수의 깊이 1 점수를 s_t의 차례 기준으로 바꾼 값입니다(ε-무작위 수는 0). FAST 타깃에는 쓰지 않습니다.
- **타깃 (원안 보상식 유지, 차례 기준, 단위 cp/100)**
```
R      = +10 (s_t의 차례인 쪽 승) / 0 (무) / -10 (패)
G_t    = γ^(plies_to_end) · R                 γ = 0.99
H_t    = hce(s_t) / 100                       (hce는 차례 기준)
I_t    = (hce(s_t) - hce_prev_own(s_t)) / 100    ← 개선 점수
target = w_res·G_t + w_hce·H_t + w_imp·I_t    기본 w_res=1.0, w_hce=1.0, w_imp=0.5
```
  - `s_t`는 수를 둔 직후 포지션입니다. "직전 포지션"은 **같은 쪽이 직전에 둔 수 직후**(s_{t-2})입니다.
  - 같은 쪽의 직전 수가 없는 처음 두 샘플은 `hce_prev_own = hce(s_t)`로 기록해 `I_t = 0`입니다(v0.8).
  - s_t와 s_{t-2}는 차례가 같으므로 두 HCE를 그대로 빼면 됩니다. 식 전체가 선형이라 백 기준 원안 식과 관점만 다르고 의미는 같습니다(둔 쪽의 개선이 상대 차례 기준으로는 음수가 되어, 망 학습 방향이 원안과 일치).
- 모든 수(포지션)를 학습에 씁니다(원안 유지).
- 기본값: `games_per_gen=500`, `epochs=2`, `window_gens=4`, `batch=512`.
- 평가 지표(log.csv): 검증 세트의 loss, 망 출력과 HCE 사이의 MAE(학습 진척 확인용). HCE 모드 엔진과의 대국은 하지 않습니다.

### 6.4 모드 B — DEEP (얕은 탐색, HCE 비중 선택)
- 목적: 탐색 점수와 대국 결과를 통해 HCE 수준을 넘어서는 것.
- 탐색 평가는 NNUE만 씁니다. HCE는 `h > 0`으로 설정했을 때 타깃의 `H_t` 계산에만 씁니다.
- 시작 망: 모드 A의 `best.nnue`나 지정한 망(`from`).
- 대국 엔진: NNUE, `depth`(기본 6) 또는 `nodes`(기본 8000) 중 먼저 도달하는 쪽에서 멈춥니다.
  - `random_margin=15cp`, `random_until_ply=16`, 쓰레드 1개, 게임 단위 병렬.
- 시작 포지션: 모드 A와 같은 `random_start_fen`(무작위 포지션 70% + Chess960 배치·8수 30%).
- 조기 판정(선택, 기본 켬, **양쪽 수 기준**, v1.0 확정):
  - 매 수 그 수를 둔 쪽의 루트 점수를 백 기준으로 바꿔 셉니다.
  - 승패: 최근 10 ply(양쪽이 각각 5수)의 점수가 모두 같은 부호로 `|score| > 1500`
  - 무승부: ply 80 이후의 점수만 세어, 최근 20 ply(양쪽 각각 10수)가 모두 `|score| < 10`
- 샘플: 탐색한 포지션(수를 두기 전) 하나에 하나. `search_score`는 그 포지션의 루트 점수(차례 기준), `plies_to_end`는 그 포지션부터 게임 끝까지 남은 ply 수입니다.
- **타깃 (차례 기준, cp/100)**
```
S_t    = clip(search_score, ±2000) / 100
G_t    = γ^(plies_to_end) · R / 10 · 4        ← 결과를 ±4(=400cp)로 축소, γ=0.995
H_t    = hce(s_t)/100
target = (1-λ-h)·S_t + λ·G_t + h·H_t
λ = 0.3 (기본)
h: 선택 사항. 기본 h0 = 0 (HCE 미사용 → target = (1-λ)·S_t + λ·G_t)
   h0 > 0으로 설정하면 anneal_gens > 0일 때 세대에 따라 h0 → h_min으로 선형 감소,
   anneal_gens = 0이면 h0로 고정
```
- 필터(기본 켬): 체크 중 포지션과, 최선수(탐색이 고른 수)가 캡처인 포지션(전술적으로 불안정한 위치)은 기록하지 않습니다. 게임은 그대로 진행합니다.
- HCE는 `record_hce = true`이거나 `h0 > 0`일 때만 계산·기록합니다.
- **게이트**: `gate_every`(기본 2) 세대마다(세대 1, 3, 5, …의 학습 직후) 새 망과 `best.nnue`를 대국시킵니다.
  - 조건: 노드 5000, 쓰레드 1, 랜덤 선택 끔, 게임마다 TT 초기화. 조기 판정은 자기대국과 같은 규칙을 씁니다.
  - 시작 포지션(v1.0 확정): 쌍마다 **Chess960 배치(960개 중 무작위) + 무작위 8수**, 색을 바꿔 두 판.
  - SPRT 파라미터: elo0=0, elo1=10, α=β=0.05, 최대 400게임. 쌍 단위로 판정합니다.
  - **H1 채택일 때만 합격**입니다. H0이거나 최대 게임 수까지 판정이 안 나면 불합격입니다(v1.0 확정).
  - 합격한 망만 `best.nnue`로 채택하고 다음 자기대국부터 씁니다. **불합격이어도 학습 가중치는 되돌리지 않고 이어서 학습**하며, 다음 게이트에서 다시 도전합니다(v1.0 확정).
  - 첫 best는 시작 망(`from` 또는 무작위 초기화)입니다.
  - 쌍은 번호 순서대로 확정하고 판정도 그 순서로 내리므로 결과가 쓰레드 수와 무관하며, 게이트 도중에 중단·재개할 수 있습니다.

### 6.5 이어하기 (`checkpoint.h`, `train_loop.h`)
- **checkpoint.bin**에 저장하는 내용:
  - 매직, 버전, 모드, 설정 해시
  - 세대 번호, 세대 내 진행 단계(selfplay/train/gate), 완료 게임 수, 데이터 파일별 확정 샘플 수
  - 학습 스텝, 에폭 진행 위치
  - float 가중치, Adam m/v, 스텝 카운터, LR 스케줄 상태
  - h 감쇠 상태
  - 모든 RNG 상태(마스터 1개와 워커별 시드)
  - best 망 경로, 게이트 진행 상황(W/D/L, LLR)
  - 체크섬
- **저장 시점**:
  - 자기대국: 게임 K개(기본 50)마다
  - 학습: 배치 N개(기본 2000)마다
  - 각 단계 종료 시
  - 사용자가 `stop`을 입력했을 때
- **원자적 저장**: `checkpoint.tmp`에 쓰고 fflush/fsync한 뒤, 기존 파일을 `.prev`로 바꾸고, `tmp`를 정식 이름으로 바꿉니다. 로드할 때 체크섬이 틀리면 `.prev`를 씁니다.
- **데이터 일관성**: 데이터 파일은 게임 단위로 덧붙입니다. 재개할 때 체크포인트에 기록된 확정 샘플 수를 넘는 꼬리 부분은 잘라냅니다.
- **정상 중단**: 학습 중 `stop`을 입력하면 현재 게임이나 배치를 마치고 저장한 뒤 종료합니다. 앱이 강제로 종료되면 마지막 체크포인트부터 재개합니다(최대 K게임 또는 N배치 손실).
- 플랫폼 이동: `runs/<name>` 폴더를 통째로 복사한 뒤 `train resume <name>`을 실행합니다. 쓰레드 수 등 실행 환경 설정은 재개할 때 다시 지정할 수 있습니다.

---

## 7. CLI

입출력은 모두 `std::cin`과 `std::cout`(줄 단위)을 씁니다. 분석이나 학습처럼 오래 걸리는 작업 중에는 `util/input.h`의 입력 쓰레드가 `stop`, `status` 같은 명령을 받습니다.
- 시작할 때 첫 입력이 `uci`이면 UCI 모드로 들어갑니다(GUI 연결용).
- 설정은 `dolus.cfg`에 저장하고 시작할 때 불러옵니다.

### 7.1 메인 메뉴 (`dolus>`)
| 명령 | 기능 |
|---|---|
| `play` | 대국 세션 |
| `analyze` | 분석 전용 세션(엔진이 자동으로 두지 않음) |
| `train …` | 학습(§7.4) |
| `test …` | 테스트(§8) |
| `bench [depth]` | 벤치마크 |
| `uci` | UCI 모드 |
| `set <key> <value>` / `show` / `save` | 설정 |
| `help`, `quit` | |

### 7.2 대국/분석 세션 (`play>`)
| 명령 | 기능 |
|---|---|
| `new [w|b|both|none] [fen <FEN> | random]` | 새 대국, 엔진 담당 색 지정 |
| `e2e4`, `e7e8q`, `Nf3`, `O-O` | 수 입력 (UCI 좌표 또는 SAN) |
| `go` | **엔진이 대신 두기** (현재 차례) |
| `hint` | 최선수 제안만 (두지 않음) |
| `swap` | 엔진과 사람의 색 교체 |
| `undo [n]` / `redo` | **수 무르기** (기본: 사람 차례까지) / 다시 두기 |
| `flip` | **보드 돌리기** |
| `resign` | **기권** |
| `analysis on/off` | **분석만 모드**: 엔진은 두지 않고 매 수 평가 |
| `analyze [limits]` / `stop` | 무한 또는 제한 분석, 반복마다 정보 출력 |
| `limit time <ms> | nodes <n> | depth <d> | clock <min> <inc> | off` | **엔진 제한 사항** |
| `threads <n>`, `hash <MB>`, `evalmode nnue|hce|hybrid [w]`(바꾸면 TT 초기화), `net <file>` | 엔진 옵션 |
| `random <cp> [plies <n>] [k <n>]` | 근사 최선수 랜덤 선택 |
| `stats` / `stats live on/off` | 마지막 탐색 통계 / 실시간 반복 정보 |
| `history` | 수별 평가치 이력 |
| `eval` | 현재 모드의 평가치. 참고용으로 HCE 카테고리 분해와 NNUE 값을 함께 표시하며, 엔진 평가에는 영향 없음 |
| `board`, `moves`, `fen`, `pgn [file]`, `movelist` | 보드, 합법수, FEN, PGN 저장, 지금까지의 수순 |
| `clearhash` | TT 비우기 |
| `quit` | 메뉴로 |

- 대국이 끝나면 종료 사유와 **지금까지의 수순(번호 붙은 SAN, 결과 포함)**을 출력합니다: 체크메이트, 스테일메이트, 50수 규칙, 기물 불충분, 3회 동형, 기권, 시간 초과. 시작이 표준 포지션이 아니면 시작 FEN도 함께 출력합니다. 수순은 종료를 처음 알릴 때 한 번만 출력합니다.
- `new random`: 학습과 같은 분포(무작위 포지션 70% + Chess960 배치·8수 30%)의 시작 포지션.

### 7.3 UCI
- 진입: 메뉴에서 `uci` 또는 `./dolus3 uci`. GUI가 실행하면 표준 입력이 터미널이 아니므로 시작 배너와 `dolus>` 프롬프트를 내보내지 않습니다. 그래서 GUI가 보낸 첫 `uci`에 바로 응답합니다(v1.1).
- `uci` 응답: `id name Dolus 3.0`, 옵션 목록:
  - `Hash`(1~4096MB), `Threads`(1~256), `EvalFile`, `EvalMode`(nnue/hce/hybrid), `HceWeight`(0~100, %)
  - `RandomMargin`, `RandomPlies`, `KeepTT`, `ClearHash`(button)
  - `Move Overhead`(ms, 기본 20): 시계 대국에서 남겨 둘 입출력 지연 여유
  - `UCI_Chess960`: 켜면 캐슬 수를 "킹 → 자기 룩 칸"(예: `g1h1`)으로 내보냅니다. 입력은 켜짐과 무관하게 두 표기를 모두 받습니다.
  - 옵션 초깃값은 `dolus.cfg`에서 읽고, `setoption`은 그 세션에만 적용합니다(저장하지 않음).
- 지원 명령: `isready`, `ucinewgame`, `position startpos|fen … moves …`, `go`(wtime/btime/winc/binc/movestogo/depth/nodes/movetime/infinite), `stop`, `quit`, 디버그 `d`(현재 FEN). `ponder`·`searchmoves`는 무시하고 일반 탐색합니다.
- 탐색은 별도 쓰레드에서 돌립니다. 탐색 중에도 `isready`(즉시 `readyok`), `stop`, `quit`에 응답합니다.
- 제한 없는 `go`와 `go infinite`는 규약대로 `stop`까지 탐색합니다. 메이트를 찾아도 중단하지 않고(`stop_on_mate=false`), 탐색이 먼저 끝나도 `stop`을 받을 때까지 `bestmove`를 보내지 않습니다.
- `info` 출력: `depth seldepth score cp|mate [lowerbound|upperbound] nodes nps hashfull time pv`. 점수는 **차례 기준**입니다. `bestmove`에는 PV 둘째 수를 `ponder`로 붙입니다.
- **망이 없을 때(v1.1 확정)**: `EvalMode`가 nnue/hybrid인데 망이 없거나 읽지 못하면, UCI에서만 `info string`으로 알린 뒤 HCE로 탐색합니다. GUI 대국이 깨지지 않게 하기 위해서입니다. 대화형 CLI는 결정 사항 10번대로 탐색을 거부합니다.
- 종료: 입력 쓰레드가 표준 입력을 읽는 중에 `quit`하면 일반 종료가 stdio 정리에서 멈출 수 있습니다. 그래서 출력을 비운 뒤 `_Exit`로 바로 끝냅니다.
- 검증: `test uci`(그리고 `test all`)가 명령 시나리오 11개를 돌려 기대 출력을 확인합니다. 시나리오는 uciok, readyok, 메이트 점수, 표준·Chess960 캐슬 표기, 시계 대국, 망 없음 대체, infinite/stop입니다.

### 7.4 학습 명령 (`train …`)
| 명령 | 기능 |
|---|---|
| `train new <name> fast|deep [from <net>]` | 실행 폴더와 기본 설정 생성 |
| `train config <name> [key value]` | 설정 보기/수정 |
| `train start <name>` | 시작 (체크포인트가 있으면 자동으로 재개) |
| `train resume <name> [threads n]` | 재개 |
| (실행 중) `stop` / `status` | 정상 중단 / 진행 상황 |
| `train status <name>` | 세대, 게임 수, 샘플 수, 최근 loss, 게이트 결과 |
| `train export <name> <file>` | 망 내보내기 |
| `train list` | 실행 목록 |

---

## 8. 테스트 체계 (`test …`)

| 명령 | 내용 | 통과 기준 |
|---|---|---|
| `test perft <d>` / `test divide <d>` | 현재 포지션 perft | — |
| `test perft-suite [file]` | `data/perft_suite.epd`, Chess960은 `data/perft960.epd`(96개 포지션, D1~D6) | 모든 노드 수 일치 |
| `test unit [group]` | 단위 테스트 | 전부 PASS |
| `test random-pos <n> [프로필] [seed]` | 무작위 포지션 검증 (체크 중·캐슬링 비율, 평균 기물 수 보고) | 0 실패 |
| `test bench [깊이]` | `data/bench.epd` 12개, 기본 깊이 9, HCE 모드, 포지션마다 TT·히스토리 초기화 | 노드 서명이 `BenchSignature`와 일치(회귀 감지), NPS 보고. 최상위 `bench`도 같음 |
| `test bench-nnue [깊이]` | 같은 벤치를 NNUE 모드로 (고정 시드 무작위 시험 망) | 노드 서명이 `NnueBenchSignature`와 일치 |
| `test nnue-gen <file> [seed]` | 무작위 시험 망 파일 생성 | — |
| `test match <A> <B> [games N] [time ms] [nodes N] [conc N] [sprt elo0 elo1] [960 on] [adj on]` | 엔진 대 엔진 대국 + SPRT. 엔진: 프리셋 v1/v2/hce_m4 또는 `nnue:<망 파일>`(망 비교, M9) | 무작위 8수 오프닝(`960 on`이면 Chess960 배치에서)을 색 바꿔 2판, 삼항 근사 LLR, α=β=0.05. 판정 즉시 결과 고정. `adj on`: 조기 판정 |
| `test all` | perft-suite + perft960(깊이 4) + random-pos 2000 + unit + bench (v1.0 시점: unit 59개 + bench·bench-nnue 서명) | |

**perft 스위트 (기준값)**

| 포지션 | 깊이별 노드 수 |
|---|---|
| startpos | 20, 400, 8902, 197281, 4865609 |
| Kiwipete `r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1` | 48, 2039, 97862, 4085603 |
| Pos3 `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1` | 14, 191, 2812, 43238, 674624 |
| Pos4 `r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1` | 6, 264, 9467, 422333 |
| Pos5 `rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8` | 44, 1486, 62379, 2103487 |
| Pos6 `r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10` | 46, 2079, 89890, 3894594 |

**단위 테스트 그룹 (`unit_tests.h`)**

| 그룹 | 검사 내용 |
|---|---|
| `core` | FEN 왕복, do/undo 뒤 상태 완전 복원, 증분 Zobrist == 재계산, `gives_check` == 실제 체크, `is_pseudo_legal`/`is_legal` 대 생성기 일치, SEE 기대값 |
| `movegen` | CAPTURES ∪ QUIETS == NON_EVASIONS (중복 없음), 체크 중 EVASIONS == LEGAL, QUIET_CHECKS ⊂ 체크 주는 수 |
| `rules` | 50수, 기물 불충분 4종, 3회 동형(캐슬링/앙파상 권리 차이 반영), 스테일메이트, 체크메이트 |
| `notation` | SAN 왕복(모호성 표기, 프로모션, 캐슬) |
| `eval` | HCE 대칭 `hce(p) == -hce(flip(p))`, 분해 합, 폰 캐시, 평가 모드·망 없음 거부 |
| `nnue` | CRC-32·LE 입출력·원자적 저장, 특징 인덱스(관점 반전), 증분(지연) 갱신 == 재계산(무작위 대국·무르기·null move), 루트 캐시 == 재계산, 색 반전 대칭(정확히 일치), 정수 ≈ 부동소수(±2cp)·int32 == int64 경로, 파일 왕복·손상/구조 불일치/잘림 거부, NNUE·hybrid·2쓰레드 탐색과 망 교체 |
| `search` | 메이트 인 N 퍼즐(정답 수와 mate 점수), TT mate 보정 왕복, 제한(노드/깊이/시간) 준수 |
| `train` | 무작위 포지션 규칙·시드 재현, PackedSample 왕복·특징 == 엔진 특징, 데이터 꼬리 잘림 복구, 역전파 == 수치 미분·양자화 ≈ float, FAST 타깃·쓰레드 수 무관 학습, 체크포인트 왕복·.prev 복구, 자기대국 재현성·정합, **모드 A 2세대 중단→재개 비트 일치** |

**개발 규칙**: 탐색이나 평가를 바꾸면 `test all`을 실행하고 bench 서명을 갱신합니다. 기능 변경은 `test match`로 SPRT 통과를 확인합니다.

---

## 9. 빌드와 환경

- 표준: C++17, `-O3 -pthread -DNDEBUG`. 디버그 빌드는 `-O1 -g -fsanitize=address,undefined`(Linux).
- SIMD:
  - `__ARM_NEON`이 정의되면 NEON
  - `__AVX2__`이면 AVX2
  - 그 외는 스칼라
- **Cxxdroid**: `src/main.cpp`를 열고 컴파일러 플래그에 `-O3 -std=c++17 -pthread`를 지정해 실행합니다.
  - 단일 TU라서 별도 프로젝트 설정이 필요 없습니다.
  - 실제 기기에서 확인할 항목: `std::thread` 동작 여부(안 되면 threads=1로 자동 대체), 작업 디렉터리 경로(설정 `base_dir`).
- **Linux/Colab**: `make` → `./dolus3`.
- 데이터, 망, 체크포인트는 모두 고정 크기 LE 형식이므로 플랫폼 간에 그대로 호환됩니다.

---

## 10. 로드맵

| 단계 | 내용 | 완료 기준 |
|---|---|---|
| M0 | 프로젝트 골격, 기획서 | **완료** |
| M1 | types, bitboard, 매직, zobrist, position, movegen(전 GenType), perft, 최소 CLI(`test` 명령) | **완료**: perft-suite 6개 포지션 전부 통과, 단위 테스트 18개 통과 (g++/clang, ASan·UBSan) |
| M2 | notation, game(규칙·종료), board_view, play 세션(사람 vs 사람) | **완료**: SAN 왕복·모호성·종료 규칙·PGN 테스트 통과 |
| M3 | 탐색 v1: negamax+AB, QS, TT, IDS, limits/timeman, stats, 재료 전용 HCE | **완료**: 엔진 대국·분석 가능, mate 1·2수(색 반전 포함), 깊이·노드 제한 테스트 통과. 계획보다 앞당김: 루트/내부 PVS, 킬러, QS의 SEE<0·델타 가지치기. 종료 사유에 TIMEOUT 추가 |
| M4 | HCE 전체 카테고리, breakdown, pawn_cache | **완료**: 색 대칭(샘플 전 국면), 분해 합, 폰 캐시 일관성, 상식 검사 통과, `eval` 분해표 출력 |
| M5 | 탐색 v2: PVS, aspiration, NMP+검증, LMR, 킬러/히스토리, SEE, 단계식 MovePicker, 체크 연장 | **완료**: bench 서명 2,312,395(깊이 9), v1 대비 SPRT(0, 10) H1 채택 (+64 =3 −11, 약 +288 Elo) |
| M6 | Lazy SMP, root_select(랜덤 선택), engine 퍼사드 | **완료**: 쓰레드별 NPS 확장(아래 M6 메모), SMP·랜덤 선택 단위 테스트 |
| M7 | NNUE 추론, 증분/캐시, 양자화, 파일 I/O | **완료**: NNUE 단위 테스트 8개(증분 == 재계산, 루트 캐시, 색 반전 대칭, 정수 ≈ 부동소수 ±2cp, 파일 왕복·손상 거부, 탐색 연동), NNUE 벤치 서명 1,546,688 |
| M8 | random_pos, dataformat, float_net, optimizer, trainer, checkpoint, 모드 A | **완료**: 모드 A 다세대 실행(8세대 val loss 50.9 → 12.2), 중단 4회·쓰레드 수 변경 재개 == 중단 없는 실행 (데이터·망·가중치·Adam 상태 비트 일치) |
| M9 | 모드 B, match/SPRT, 게이트 | **완료**: 모드 B 자기대국·학습·게이트, 게이트 합격/불합격 처리, 게이트 도중 중단 포함 재개 == 중단 없는 실행(비트 일치). (Chess960 규칙 지원과 start_mix 0.3도 이 단계에서 추가) |
| M10 | UCI, 설정 저장, [Phase 2] 가지치기 실험, 다듬기 | **완료**: UCI 자기 시험 11개(파이프로 GUI 흉내: uci/isready/position/go/stop/quit, 탐색 중 응답, Chess960 표기), Phase 2 SPRT(RFP·LMP·Futility 채택), 대국 종료 시 수순 출력. 실제 GUI 앱 연결은 사용자 확인 필요 |

---

## 11. 확인이 필요한 임의 결정 사항

아래 항목은 지침 범위 안에서 기획자가 정한 값과 해석입니다. 바꾸고 싶으면 알려주세요.
1. "`.h`에 구현, `.cpp`에서 사용"을 **헤더 구현 + 단일 `main.cpp`**로 해석했습니다(§2.1).
2. **(확정, v0.5)** 평가값은 엔진 내부·API·학습 데이터 모두 **차례 기준**이고, CLI 표시만 백 기준입니다. 차례 입력 특징은 관점 순서로 대체했습니다(§5.2.1).
3. 깊이 제한은 반복 깊이에만 적용합니다. 체크 연장은 `ply < 2d`, QS는 제한과 별개입니다(§4.1).
4. **(확정, v0.9)** `start_mix` 기본 0.3: Chess960 시작 배치 + 무작위 8수, 나머지는 무작위 포지션(§6.2).
5. 모드 A의 γ와 가중치, 모드 B의 λ, 결과 축소(±4) 기본값(§6.3, §6.4).
6. 원안에 없던 가지치기 기법(RFP, IIR, LMP, futility)은 [Phase 2] 선택 사항으로 두었습니다(§4.2).
7. HCE 카테고리 배수와 세부 초기값(§5.1).
8. 모드 B의 포지션 필터는 기본으로 켭니다(모드 A는 원안대로 모든 수를 학습).
9. 무승부 점수는 0입니다(contempt 없음).
10. `nnue` 모드에서 망 파일이 없으면 HCE로 전환하지 않고 탐색을 거부합니다(§5.3). 학습 첫 세대는 무작위 초기화 망으로 시작합니다(§6.3).
11. DEEP 모드의 HCE 비중 기본값은 0(미사용)입니다(§6.4).
12. `hybrid` 모드는 cp 단위 선형 결합 `(1-w)·NNUE + w·HCE`이고 w 기본값은 0.3입니다(§5.3). 학습 엔진은 계속 `nnue` 고정입니다.
13. **(확정, v0.8)** 망 내보내기 SCALE=100, 색 반전 증강 생략, `material_profile` 기본 `game_like`, LR 세대 단위 감쇠, 첫 두 샘플 `I_t = 0`.
14. **(확정, v0.9)** Chess960은 코어에서 완전 지원(FEN·캐슬링·perft), 학습 시작은 960 배치 + 무작위 8수, CLI는 FEN 입력만(UCI_Chess960은 M10).
15. **(확정, v1.0)** 게이트 시작 포지션 Chess960 배치 + 8수, 최대 게임까지 미판정이면 불합격, 조기 판정은 양쪽 수 기준, 불합격 시 학습 가중치는 이어서 학습.
16. (v1.0, 임의 결정) 게이트 대국에도 자기대국과 같은 조기 판정을 씁니다(시간 절약). 게이트 엔진은 랜덤 선택을 끄고 쓰레드 1개입니다.
17. **(확정, v1.1)** 대국 종료·기권 시 번호 붙은 SAN 수순 출력, Phase 2는 SPRT 통과 기법만 기본 켬, UCI 진입은 자동 감지 + `uci` 인자, UCI에서 망이 없으면 HCE로 대체(경고).
18. (v1.1, 임의 결정) Phase 2 판정 조건(HCE, 20ms, 최대 800판, 미판정 = 불합격)과 기법별 상수, SEE 가지치기는 조합에서 미판정이라 끔. UCI `setoption`은 저장하지 않음, `go`에 제한이 없으면 무한 탐색, `ponder`·`searchmoves` 무시.

### M2~M4 구현 메모 (확인 필요 항목은 보고서 참고)
- 메이트 증명 시 중단(v0.5): 루트 점수가 메이트(승·패 모두)이고 반복 깊이 ≥ 메이트까지의 ply 이면 탐색을 끝낸다. 시간·깊이·무한 분석(CLI) 모두 적용, UCI `go infinite`만 예외.
- 시간: 수당 고정 시간(`limit time`)은 그 시간을 끝까지 쓰고(하드 한계), 다음 반복 시작 여부의 소프트 판단은 시계(`clock`) 사용 시에만 적용한다.
- 탐색 중 입력: 대화형 탐색은 `stop` 한 줄로만 중단된다. 그 밖의 입력은 대기열에 남아 탐색이 끝난 뒤 실행된다.
- 노드 제한은 정확히 지킨다 (중단 요청 이후의 노드는 세지 않는다).
- `play fen <FEN>` / `analyze fen <FEN>` 로 임의 국면에서 세션을 시작할 수 있다.

### M5 구현 메모
- 기법별 스위치 `SearchFeatures {aspiration, null_move, lmr, history, check_ext}`(기본 모두 켬). `SearchFeatures::v1()`은 모두 끈 M3 탐색(PVS·킬러·MVV-LVA·QS)이며 `test match v2 v1`로 비교한다.
- "전술 수" = CAPTURES 생성기가 내는 수(퀸 프로모션, 프로모션이 아닌 캡처). 언더프로모션은 캡처여도 조용한 수로 취급한다(QUIETS 단계, 버터플라이 히스토리).
- MovePicker: TT → 좋은 캡처(SEE ≥ 0) → 킬러1·킬러2·카운터 → 조용한 수(버터플라이) → 나쁜 캡처. 나쁜 캡처는 같은 배열 앞쪽에 모아 스택을 아낀다(헬퍼 쓰레드·모바일 고려). 체크 중에는 회피 단일 단계, QS는 캡처 단계.
- 히스토리: gravity 갱신 `v += b − v·|b|/16384`, 보너스 `min(32d² + 16d, 1600)`. 컷을 낸 조용한 수 +, 먼저 시도한 조용한 수·캡처 −. TT 컷을 낸 조용한 수도 킬러·히스토리에 반영. 새 대국과 `clearhash`에서 비운다.
- NMP 검증: 같은 노드를 `depth−R`로 다시 탐색하고, 그 아래 `ply + 3(depth−R)/4`까지는 NMP를 금지한다(전체 서브트리 금지보다 싸다). 증명되지 않은 메이트 점수는 β로 바꿔 돌려준다.
- LMR: 조용한 수와 SEE < 0 캡처, `depth ≥ 3`, `moveCount > 1 + PV`. 감소량 `lmr[d][m] − PV − 체크 + cutNode − 히스토리/8192`, `[0, newDepth−1]`로 자른다.
- 체크 연장: `gives_check && SEE ≥ 0 && ply < 2·rootDepth`. 루트에도 적용.
- Aspiration: 깊이 4부터 `±25`, 실패한 쪽을 `v ∓ delta`(delta 2배)로 넓히고 delta > 1000이면 무한 창.
- 루트 정렬: 반복이 끝나면 점수 순, 같으면 이번 반복 서브트리 노드 수 순. 중단된 반복에서는 이전 최선보다 높은 점수(fail-high 하한 포함)가 나온 수만 채택한다.
- 벤치(깊이 8, 12개 포지션) 노드 수: v1 24,200,881 → v2 1,237,788. 서명(깊이 9) 2,312,395 (M5). v0.6 HCE 수정 뒤 1,851,304.
- SPRT v2 대 v1 (HCE, 수당 50ms, 무작위 8수 오프닝, elo0=0, elo1=10): **+64 =3 −11 (78판), Elo +288, LLR 2.99 → H1 채택**.

### M6 구현 메모
- `ThreadPool`(threads.h): 메인 Worker는 호출한 쓰레드에서, 헬퍼는 탐색마다 새 `std::thread`로 돈다. TT와 `stop` 플래그만 공유하고 Position·히스토리·킬러·평가 캐시는 쓰레드별이다. 메인이 반복 심화를 끝내면 `stop`을 세워 헬퍼를 멈추고 합류시킨다.
- 헬퍼 깊이 분산: 20칸 skip 테이블(SkipSize/SkipPhase)로 헬퍼마다 일부 깊이를 건너뛴다.
- 제한 검사·진행 보고는 메인만 한다. 노드 제한은 전체 쓰레드 합으로 보며, 1 쓰레드에서는 매 노드(정확), 여러 쓰레드에서는 메인 256노드마다 검사하므로 `쓰레드 수 × 약 256`만큼 넘을 수 있다.
- 결과 선택: 기본은 메인 결과. 헬퍼가 더 깊이 완료했고 점수가 더 높으면 그 헬퍼의 수를 쓴다. 통계에 쓰레드별 노드를 표시한다.
- 헬퍼 쓰레드 스택은 플랫폼 기본값(안드로이드 약 1MB)을 쓴다. 탐색 1 ply당 약 3KB × MAX_PLY 128이라 충분하다(MovePicker 나쁜 캡처를 같은 배열에 둔 이유).
- 근사 최선수 랜덤 선택(root_select.h): 메인 루트 순서의 상위 K−1개 후보를 창 `(best − margin − 1, best + 1)`, 깊이 `완료깊이 − 1`로 검증해 `best − margin` 이상인 수만 남긴 뒤 균등 또는 softmax(`exp((s − best)/(100·T))`)로 고른다. 검증 비용 상한은 `verify_budget_pct`(기본 20%, 최소 5000노드, 시간 제한 탐색이면 시간도 20%)이고 넘으면 남은 후보를 생략한다. 메이트 점수와 `random_until_ply` 이후에는 바꾸지 않는다. 깊이 1에서는 검증이 QS가 되어 정확 점수를 얻는다.
- CLI: 설정 키 `threads`(기본 코어 수/2), `random_margin`, `random_until_ply`, `random_candidates`, `random_mode`, `random_temp`. 세션 명령 `random <cp> [until] [K] [uniform|weighted] [T]`. 랜덤으로 다른 수를 두면 원래 최선수를 함께 표시한다.
- NPS 확장(HCE, 3초, 4코어 컨테이너): 1 쓰레드 1.1~1.2M → 2 쓰레드 2.1~2.4M → 4 쓰레드 4.2~5.1M. 같은 시간에 도달 깊이 12 → 13~14.
- HCE 안전한 체크 수정 검증: 새 가중치 대 M4 가중치(`test match v2 hce_m4`, 50ms/수) 411판 +180 =76 −155, **+21 Elo (95% 구간 −9 ~ +52)**. SPRT(0, 5)는 판정 전에 중단했으며 기력 저하는 보이지 않는다.

### M7 구현 메모
- 파일: `util/fileio.h`(LE BinWriter/BinReader, CRC-32, atomic_save, make_dirs 등), `util/simd.h`, `eval/nnue_arch.h`(상수·arch_hash), `eval/nnue_features.h`(관점별 인덱스), `eval/nnue_accumulator.h`(Network 배치, Accumulator, 스택, 루트 캐시), `eval/nnue.h`(순전파·파일 입출력·공유 망·시험 망).
- 특징 인덱스(관점 p): 기물 `(우리0/상대1 ·6 + 종류−1)·64 + (p가 흑이면 sq^56)`, 캐슬링 `768 + {우리K, 우리Q, 상대K, 상대Q}`, 앙파상 `772 + 파일`. 앙파상은 실제 합법 캡처가 있을 때만 켜진다(Position의 epSquare 규약과 같음).
- Accumulator 스택: 탐색 쓰레드마다 `MAX_PLY+4`칸. `make_move/make_null`(search.h)이 수를 둔 뒤 `push`(상태 포인터와 키만 기록), 무를 때 `pop`. 평가할 때 마지막으로 계산된 조상부터 DirtyPieces·캐슬링·앙파상 차이를 차례로 반영한다(지연 갱신). 경로의 변경 수가 기물 수보다 많으면 그 노드만 처음부터 계산한다. 기물 1개 이동은 `dst = src + add − sub` 한 번으로 처리한다.
- 스택 최상단의 상태 포인터·키가 평가 대상과 다르면(탐색 밖 호출: CLI `eval` 등) 루트 캐시로 다시 맞춘다. 같은 주소의 StateInfo가 다른 포지션에 재사용되는 경우를 키로 구분한다.
- 루트 캐시: 쓰레드마다 마지막 루트의 accumulator와 기물별 비트보드를 보관한다. 새 루트는 비트보드 차이(+캐슬링·앙파상 차이)만 반영하고, 차이가 기물 수 이상이거나 망이 바뀌었으면 처음부터 계산한다. `clearhash`에서 비운다.
- 출력층 SIMD: AVX2·NEON은 int32 누적(`c·w`를 int32로 곱한 뒤 `c`를 한 번 더 곱함). 망을 불러올 때 `Σ QA²·|outW|`가 int32에 들어가는지 검사해 넘으면 int64 스칼라 경로로 바꾼다(정확성 보장, 학습 쪽 가중치 제약 없음). FT 갱신은 단순 루프(컴파일러 자동 벡터화). NEON 경로는 이 환경에서 aarch64·armv7 교차 컴파일만 확인했다 → 휴대폰에서 `test all`의 "int32/int64 경로 일치" 테스트로 검증한다.
- 공유 망: `eval::set_network / current_network`(shared_ptr). 각 쓰레드의 EvalContext는 탐색 준비(prepare) 때 스냅숏을 쥔다. 망이 바뀌면 Engine이 다음 `go`에서 TT를 비우고(NNUE·hybrid 모드), 각 쓰레드는 평가 캐시·루트 캐시를 비운다. `EvalContext::set_fixed_network`로 엔진마다 다른 망을 고정할 수 있다(M9 게이트 대국용).
- CLI: 최상위 `net [file]`, 세션 `net [file]`, `set net_path <file>`(바로 불러옴). 시작 시 `net_path`(기본 `nets/dolus.nnue`) 파일이 있으면 불러온다. 세션 `eval`은 현재 모드 평가와 함께 NNUE 단독 평가를 보여 준다.
- 시험 망: `make_random_network(seed)`(학습 안 된 망, 기물 종류별 약한 편향). `test nnue-gen <file> [seed]`로 파일을 만들 수 있다. 기력은 의미가 없고 입출력·증분·탐색 연동 시험용이다.
- 벤치: `test bench`는 HCE(서명 1,851,304), `test bench-nnue`는 시험 망 seed 7로 NNUE 경로(서명 1,546,688). 깊이 9 NPS(4코어 컨테이너, 1 쓰레드): HCE 1.3M, NNUE AVX2 2.6~4.2M, NNUE 스칼라 빌드 1.9M. 스칼라·AVX2·clang 빌드 모두 같은 서명.
- 미결(M8에서 확정): 학습 단위(출력 1.0 = 100cp)와 SCALE=400의 관계. 추론은 파일 헤더의 SCALE을 그대로 쓰므로, 내보낼 때 SCALE=100으로 저장하거나 출력 가중치를 100/400배로 조정하는 방식 중 하나를 M8에서 정한다.

### M8 구현 메모
- 파일: `game/random_pos.h`, `train/{train_config, dataformat, targets, float_net, optimizer, trainer, selfplay, checkpoint, train_loop}.h`, `cli/train_cli.h`. 엔진 쪽 추가: `SearchFeatures::qsearch`, `Engine::set_fixed_network`(엔진별 망 고정), `Engine::reseed`.
- 재현성 설계: 모든 난수를 `(seed, gen, 번호)`에서 파생한다 — 게임 시드 `mix(seed, gen, game)`, 에폭 셔플 `mix(seed, gen, epoch)`, 미러 증강 `mix(seed, gen, epoch, i)`, 초기 가중치 `mix(seed)`. 그래서 체크포인트에는 진행 위치(게임 수, 에폭, 배치)만 있으면 된다.
  - 자기대국: 게임마다 TT·히스토리를 비우고 랜덤 선택 RNG를 게임 시드로 다시 시드한다. 쓰레드 1·깊이/노드 제한이라 결정적이다. 끝난 게임은 **번호 순서대로** 파일에 붙이고, 중단 시 이어지지 않는 게임은 버린다(재개 때 같은 시드로 다시 둠).
  - 학습: 고정 8조각 기울기(쓰레드 수 무관).
  - 검증: 같은 바이너리에서 중단 4회(자기대국·학습 각각 두 세대)와 쓰레드 수 1~4 변경을 섞은 실행이 중단 없는 실행과 데이터·망 파일·float 가중치·Adam 상태 모두 비트 일치. 다른 기기(컴파일러·FMA·벡터화 차이)로 옮기면 재개는 되지만 비트 일치는 보장하지 않는다.
- 검증 세트: 최신 세대 샘플 중 `val_every`(기본 50)번째마다 하나. 이전 세대의 같은 위치 샘플도 학습에서 뺀다(고정 홀드아웃). log.csv의 `val_mae_hce_cp`는 |망 출력 − HCE|(cp)로, 타깃에 결과 항(±1000cp)이 섞여 있어 0으로 가지 않는다.
- 데이터 파일은 헤더 없는 40바이트 레코드 연속. 체크포인트 직전에 fsync하고, 재개 시 확정 샘플 수를 넘는 꼬리를 잘라낸다. 체크포인트는 `checkpoint.bin`(약 2.4MB: 진행 상태 + float 가중치 + Adam m·v), 직전 것은 `checkpoint.prev.bin`.
- 시작 망: 기본 무작위 초기화(FT U(±0.05), FT 편향 0.1±0.05, 출력 U(±0.1)). `train new <name> fast from <net>`이면 양자화 망을 float로 되돌려 시작한다.
- 모드 A는 게이트가 없으므로 세대가 끝날 때마다 `nets/gen_XXXXX.nnue`와 `nets/best.nnue`(최신)를 저장하고, 다음 세대 자기대국은 그 망으로 둔다.
- CLI: `train new|config|start|resume|status|export|list`, 실행 중 `stop`/`status`. `threads n`(동시 게임·학습 쓰레드), `workers n`, `gens n`(max_gens)은 결과에 영향이 없어 재개할 때 바꿀 수 있다.
- 관찰: 무작위 시작 포지션의 약 40%가 체크 중이고, 캐슬링 권리가 있는 포지션은 2만 개 중 10여 개뿐이다(킹·룩이 제자리일 확률이 낮음). → v0.9에서 `start_mix` 0.3 + Chess960 시작 배치로 보완.
- 속도(4코어 컨테이너, threads 4): 세대당 500판 + 학습 2에폭(약 1.5만~10만 샘플)이 1초 안팎. 8세대 실행에서 val loss 50.9 → 12.2, 학습 망 평가: 시작 +0.53, 흑 퀸 없음 +14.3, 백 나이트 없음 −4.7.

### M9 구현 메모
- 파일: `train/selfplay.h`(`play_deep_game`), `train/train_loop.h`(게이트 단계, best 관리), `game/match.h`(`Adjudication`/`Adjudicator`, `pair_opening`, 시작 FEN을 받는 `play_engine_game`, 엔진별 고정 망), `game/random_pos.h`(`chess960_opening_fen`), `train/checkpoint.h`(v2: 게이트 진행·통계, v1 체크포인트도 읽음), `test/test_runner.h`(`test match nnue:<file>`, `960 on`, `adj on`).
- 자기대국 엔진: NNUE 고정 망(best.nnue), 쓰레드 1, `depth 6` + `nodes 8000`(먼저 닿는 쪽), 루트 랜덤 선택 `margin 15cp`를 게임 ply(FEN 기준) 16 전까지. 랜덤 선택 기준이 FEN의 ply라 Chess960 시작(이미 8수 둔 상태)은 8수 더, 무작위 포지션은 16수 동안 무작위 선택이 들어갑니다.
- 게이트 시드: 쌍 p의 오프닝 = `pair_opening(mix(seed, gen), p, 8, chess960)`. 같은 세대에서 재개하면 같은 오프닝을 다시 둡니다.
- log.csv에 `gate`(예: `pass +30=40-20`, `fail …`, 게이트 없는 세대는 `-`)와 `gate_s` 열을 더했습니다. `train status`는 누적 게이트 통과 수를 보여 줍니다.
- 단위 테스트(3개 추가): 조기 판정 규칙, DEEP 자기대국 재현성·필터·결과 정합, 모드 B 2세대 + 게이트(게이트 도중 중단 포함, 쓰레드 수 변경) == 중단 없는 실행. 합격 경로는 `lr = 0`(새 망 == best → 쌍마다 1:1 또는 ½:½)으로 결정적으로 검사합니다.
- 측정(4코어 컨테이너, threads 4, 모드 A 4세대 망에서 시작): 기본 설정 200판 자기대국 3초(샘플 6.7천, 평균 49 ply, 필터로 약 32% 제외), 학습 1초 미만, 게이트 364판 13초(불합격, −77 Elo: 한 세대 소량 데이터로는 모드 A 망보다 약했음).

### M10 구현 메모
- 파일: `cli/uci.h`(UciSession, `uci_self_test`), `cli/cli.h`(UCI 진입, 비터미널이면 배너·프롬프트 생략, `exit_status`), `util/input.h`(`stdin_is_terminal`), `search/limits.h`(`overhead_ms`, Phase 2 스위치, 프리셋 v2), `search/search.h`(RFP·IIR·LMP·futility·SEE 가지치기), `cli/settings.h`(`prune_*` 키), `cli/play_session.h`(종료 시 수순, `movelist`, `save`, `new random`), `game/game.h`(`movetext`).
- 종료 버그 수정: 입력 쓰레드가 `std::getline`으로 stdin을 잡고 있는 동안 `exit()`가 stdio를 정리하면서 stdin 잠금을 기다려 멈췄습니다(GUI가 파이프를 열어 둔 채 `quit`하면 재현). 입력이 아직 열려 있으면 출력을 비우고 `_Exit`로 끝냅니다.
- `test all`은 test 계층 시험 뒤에 cli 계층의 UCI 자기 시험을 덧붙입니다(계층 규칙상 test가 cli를 부를 수 없어서).
- 게이트 합격 경로 단위 테스트는 점수율 0.5에서 LLR이 경계를 넘도록 최대 게임 수를 40으로 늘렸습니다(가지치기로 게임 양상이 바뀌어 12판으로는 2.87에 그침).
