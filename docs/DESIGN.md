# Dolus 3 기획서

이 문서는 Dolus가 **지금 어떻게 만들어져 있고, 왜 그렇게 만들었고, 앞으로 무엇을 만들지**를 적은 개발 기준서입니다. 코드를 열지 않고도 각 부분의 구조와 데이터가 흐르는 순서를 알 수 있게 쓰는 것이 목표입니다.
- 설계를 바꾸면 이 문서를 먼저 고칩니다.
- 버전별 변경 내용, 원안과 달라진 점, 측정 기록은 이 문서에 적지 않고 [`CHANGELOG.md`](CHANGELOG.md)에 모읍니다.
- **버전**: 메이저.일반.마이너(예: 3.2.0). 메이저 = 아주 큰 업데이트, 일반 = 일반적인 업데이트, 마이너 = 작은 버그 수정·사소한 수정(CHANGELOG에 기록하지 않음). 버전은 `src/util/version.h` 한 곳에서만 정하고, 소스 주석에는 메이저만 적습니다(`Dolus 3`).

---

## 0. 개요

### 0.1 목표
- 모바일(Cxxdroid)에서 빌드·실행·학습이 모두 가능한 UCI 체스 엔진.
- 탐색: Negamax + Alpha-Beta(PVS), 반복 심화(IDS), TT, Quiescence, Null Move(검증 탐색), LMR, 가지치기, Lazy SMP.
- 평가: `nnue`(기본), `hce`(수작업 평가), `hybrid`(둘의 선형 결합) 중 사용자가 하나를 고릅니다.
- 학습: 자기대국으로 NNUE를 학습합니다. HCE는 학습에서 **정답값(타깃)을 계산할 때만** 쓰고, 학습 중 수를 고르는 평가는 항상 NNUE입니다.
  - FAST: 깊이 1로 많은 게임을 두어 HCE의 판단을 망으로 옮깁니다(부트스트랩).
  - DEEP: 얕은 탐색 점수와 대국 결과로 HCE 수준을 넘어섭니다.
  - 두 모드 모두 자기대국은 최신 학습 망으로 두고, 게이트(SPRT)를 통과한 망만 best로 채택합니다.
- 대국·분석·학습·테스트를 모두 CLI로 합니다. 입출력은 `iostream`만 씁니다.

### 0.2 엔진 컨셉
**공간 장악 → 압박 → 상대가 할 수 있는 것이 없는 상태(최종적으로 체크메이트)**.
HCE의 가중치와 세부 항목, 학습 보상은 이 컨셉을 우선합니다.
- 상대의 안전한 수를 줄이는 것(기동성 제한)에 큰 가치를 둡니다.
- 상대 진영 칸을 지배하는 것(공간)에 큰 가치를 둡니다.
- 상대 킹의 도주로를 줄이는 것(킹 안전의 공격 측면)에 큰 가치를 둡니다.
- 승부를 굳히는 성향(선택): 앞서면 기물을 바꿔 변수를 줄이고, 뒤지면 교환을 피해 변수를 남깁니다(§5.1.4).

### 0.3 실행·학습 환경
| 구분 | 환경 | 비고 |
|---|---|---|
| 1차 | Android + Cxxdroid (clang, aarch64) | 단일 TU 빌드, NEON SIMD |
| 2차 | Colab / VPS (Linux x86-64) | 같은 소스, `Makefile`, AVX2 |

학습 데이터, 망, 체크포인트는 리틀엔디언 고정 크기 바이너리입니다. 그래서 모바일에서 진행하던 학습 폴더를 그대로 Colab이나 VPS로 옮겨 이어갈 수 있습니다.

---

## 1. 전체 구조와 흐름

### 1.1 대국·분석 흐름
```
main() → core::init() (매직 비트보드, Zobrist, 테이블)
       → cli::run()
           ├─ 표준 입력이 터미널이 아니거나 첫 입력이 `uci` → UciSession (§7.3)
           └─ 메인 메뉴 dolus> → play / analyze → PlaySession (§7.2)

PlaySession: 사람 수 입력 → game::Game 에 기록 (규칙·종료 판정)
             엔진 차례 → Engine::go(시작 FEN, 수 목록, 제한, 반복 콜백, 중단 확인)
Engine (퍼사드): TT + 옵션 + 쓰레드 풀. 옵션이 바뀌면 TT·평가 캐시를 비움
  → ThreadPool::go: 쓰레드마다 Worker::prepare (포지션 재생, 루트 수 목록)
                    메인·헬퍼 Worker 가 각자 반복 심화 (Lazy SMP, TT 공유)
                    메인이 끝나면 stop → 결과 선택 → (선택) 근사 최선수 랜덤 선택
  → Worker::iterative_deepening: 깊이 1, 2, … 마다 root_search (Aspiration)
       → negamax (PVS, TT, NMP, 가지치기, LMR, 연장) → qsearch
       → eval::evaluate(pos, EvalContext): 모드에 따라 NNUE / HCE / hybrid
  ← SearchResult { 최선수, ponder, 점수(차례 기준), 반복 정보, 통계 }
PlaySession: 수를 두고 결과 줄·통계 출력 (점수는 둔 쪽 입장), 종료면 수순 출력
```

### 1.2 학습 흐름
```
train new <name> fast|deep → runs/<name>/config.cfg
train start <name> → TrainLoop (체크포인트가 있으면 그 단계부터 재개)
  세대 g 반복:
    ① 자기대국: 게임 단위 병렬. 워커마다 쓰레드 1개 엔진(NNUE 고정 망 = 최신 학습 가중치)
       게임 시드 = mix(seed, g, 게임 번호) → 같은 시드면 같은 기록
       끝난 게임을 번호 순서대로 data/gen_g.bin 에 덧붙임 (샘플 40바이트)
    ② 학습: 최근 window_gens 세대 데이터 (검증용 게임은 제외)
       타깃 = 모드별 식(샘플에 저장된 구성 요소로 계산) → MSE, AdamW, epochs 회
    ③ 양자화 → nets/gen_g.nnue
    ④ (gate_every 세대마다, 두 모드) 게이트: 새 망 대 best.nnue SPRT → H1 이면 best 교체 (자기대국과 같은 탐색 제한)
    ⑤ 체크포인트 저장, log.csv 한 줄
```

### 1.3 점수 관점 규약
- 엔진 내부, API(`SearchResult::score_stm`, `IterationInfo::score_stm`), TT, NNUE 출력, 학습 데이터와 타깃은 모두 **차례 기준**입니다. 불필요한 백 기준 왕복 변환을 하지 않습니다.
- 대국·분석 화면은 **둔 쪽(그 탐색의 차례) 입장** 그대로 보여 주고 `(백 입장)` / `(흑 입장)`을 붙입니다. 사람이 "지금 수를 둔 쪽이 얼마나 좋다고 보는지"를 바로 읽기 위해서입니다.
- 백 기준 변환(`search::white_view`)은 조기 판정처럼 대국 전체를 한 관점으로 세야 하는 곳에만 씁니다.
- UCI `score`는 규약대로 차례 기준입니다.

---

## 2. 아키텍처

### 2.1 빌드 방식: 헤더 구현 + 단일 `main.cpp`
- 모든 기능은 기능별 `.h`에 `inline` 함수와 `inline` 변수(C++17)로 구현합니다. `src/main.cpp` 하나만 컴파일하면 전체가 빌드되므로, Cxxdroid에서 파일 하나를 열고 실행하는 흐름에 맞습니다.
- include는 모두 **상대 경로**(`"../core/types.h"`)라 `-I` 옵션이 필요 없습니다.
- 모든 코드는 `namespace dolus`(하위: `dolus::core`, `dolus::eval`, …) 안에 둡니다.
- 각 헤더 첫머리 주석에 책임, 포함 내용, 사용처를 적습니다.

### 2.2 디렉터리
```
dolus/
├─ Makefile              Linux/Colab 빌드 (Cxxdroid는 main.cpp 직접 빌드)
├─ README.md
├─ docs/DESIGN.md        이 문서
├─ docs/CHANGELOG.md     변경 기록
├─ docs/REVIEW.md        기보 평가(review) 기준
├─ data/                 perft_suite.epd, perft960.epd, bench.epd
├─ nets/                 NNUE 가중치(.nnue), HCE 가중치 파일(hce.cfg, 선택)
├─ runs/<run-name>/      학습 실행 단위 (config, checkpoint, data, nets, log)
└─ src/
   ├─ main.cpp
   ├─ util/   timer.h rng.h simd.h fileio.h input.h kvconfig.h version.h
   ├─ core/   types.h bitboard.h zobrist.h position.h movegen.h
   ├─ eval/   hce_weights.h pawn_cache.h hce.h
   │          nnue_arch.h nnue_features.h nnue_accumulator.h nnue.h evaluate.h
   ├─ search/ limits.h timeman.h tt.h history.h movepick.h stats.h
   │          search.h root_select.h threads.h engine.h
   ├─ game/   notation.h game.h random_pos.h match.h pgn.h review.h
   ├─ train/  train_config.h dataformat.h targets.h float_net.h optimizer.h
   │          trainer.h selfplay.h checkpoint.h train_loop.h
   ├─ test/   perft.h unit_tests.h bench.h test_runner.h
   └─ cli/    settings.h board_view.h play_session.h train_cli.h review_cli.h uci.h cli.h
```

### 2.3 의존성 계층
위 계층은 아래 계층만 include할 수 있습니다. 같은 계층 안에서는 아래 순서대로만 include합니다. **순환 의존은 금지합니다.**

```
L7 cli      settings → board_view → play_session → train_cli → review_cli → uci → cli
L6 test     perft → unit_tests → bench → test_runner
L5 train    train_config → dataformat → targets → float_net → optimizer → trainer
            → selfplay → checkpoint → train_loop
L4 game     notation → game → random_pos → match → pgn → review
L3 search   limits → timeman → tt → history → movepick → stats → search
            → root_select → threads → engine
L2 eval     hce_weights → pawn_cache → hce ; nnue_arch → nnue_features
            → nnue_accumulator → nnue ; evaluate
L1 core     types → bitboard → zobrist → position → movegen
L0 util     timer, rng, simd, fileio, input, kvconfig (상호 독립)
```
- 예외 처리: `test all`은 cli 계층의 UCI 자기 시험도 돌려야 하므로, test가 cli를 부르지 않고 cli 쪽에서 `test all` 결과 뒤에 UCI 시험을 덧붙입니다.

### 2.4 헤더별 책임과 직접 의존

| 헤더 | 책임 | 직접 include |
|---|---|---|
| util/timer.h | 단조 시계 ms/µs, 스톱워치 | `<chrono>` |
| util/rng.h | xoshiro256** PRNG, 상태 직렬화, 시드 섞기 | `<cstdint>` |
| util/simd.h | NEON/AVX2/스칼라 int16 벡터 래퍼 | `<cstdint>`, `<arm_neon.h>`(조건부) |
| util/fileio.h | LE 바이너리 R/W, CRC-32, 원자적 저장(tmp→fsync→rename), 디렉터리 생성 | `<cstdio>` `<string>` `<vector>` |
| util/input.h | 비동기 stdin 줄 읽기 쓰레드(분석·학습 중 `stop`), 터미널 여부 | `<thread>` `<mutex>` `<deque>` `<iostream>` |
| util/kvconfig.h | `key = value` 텍스트 설정 파싱/저장 | `<map>` `<string>` `<fstream>` |
| util/version.h | 프로그램 버전 상수(`VERSION`, `ENGINE_NAME`) — 유일한 정의 | 없음 |
| core/types.h | Color, Piece, Square, Move(16bit), Value(cp), 상수 | `<cstdint>` |
| core/bitboard.h | 비트 연산, 마스크, 리퍼/매직 공격 테이블 | types, util/rng |
| core/zobrist.h | Zobrist 키(고정 시드) | types, util/rng |
| core/position.h | 보드, StateInfo, FEN(X-FEN·Shredder), do/undo/null, gives_check, SEE, 무승부, Chess960 캐슬링 | types, bitboard, zobrist |
| core/movegen.h | 템플릿 특수 생성기(§3.4), MoveList | position |
| eval/hce_weights.h | HCE 카테고리 배수와 세부 가중치(교환 성향 계수 포함), 파일 로드/저장 | core/types, util/kvconfig |
| eval/pawn_cache.h | 폰 구조 해시 캐시 | core/types |
| eval/hce.h | HCE 평가(차례 기준 cp), 카테고리 분해(표시용), 교환 성향 항 | core/position, hce_weights, pawn_cache |
| eval/nnue_arch.h | 망 크기, 양자화 상수, 파일 매직/버전, 구조 식별값 | core/types |
| eval/nnue_features.h | 특징 인덱스(관점별), 부가 특징 | core/types, nnue_arch |
| eval/nnue_accumulator.h | Network 배치, Accumulator, 쓰레드별 스택, 지연 갱신, 루트 캐시 | nnue_arch, nnue_features, core/position, util/simd |
| eval/nnue.h | 양자화 망 로드/저장, 순전파(차례 기준 cp), 공유 망, 시험 망 | nnue_accumulator, util/fileio |
| eval/evaluate.h | 평가 모드 선택, EvalContext(쓰레드별 캐시·스택·스위치), 평가 캐시 | hce, nnue |
| search/limits.h | SearchLimits, SelectionPolicy, SearchFeatures(기법 스위치), EngineOptions | core/types, eval/evaluate |
| search/timeman.h | soft/hard 시간 계산 | limits, util/timer |
| search/tt.h | 트랜스포지션 테이블 | core/types |
| search/history.h | 킬러, 버터플라이/캡처 히스토리, 카운터무브 | core/types |
| search/movepick.h | 단계식 MovePicker(주탐색/QS/회피) | core/movegen, history |
| search/stats.h | 반복별 정보, 탐색 통계, 대국 통계, 문자열 포맷 | core/types |
| search/search.h | Worker: IDS, 루트 PVS, negamax, QS, 루트 수 | core/position, eval/evaluate, tt, movepick, timeman, stats |
| search/root_select.h | 근사 최선수 후보 검증, 랜덤 선택 | search, util/rng |
| search/threads.h | Lazy SMP 쓰레드 풀, 중단 플래그, 결과 선택 | search, root_select |
| search/engine.h | 엔진 퍼사드(TT+망+옵션+풀), 모든 상위 계층의 진입점 | threads |
| game/notation.h | UCI/SAN 변환, PV → SAN | core/movegen |
| game/game.h | 대국 기록, 종료 판정, 무르기/다시두기, PGN·수순 | core/movegen, notation |
| game/random_pos.h | 무작위 합법 포지션, Chess960 배치, 학습 시작 FEN | core/movegen, util/rng |
| game/match.h | 엔진 대 엔진 대국, 조기 판정, SPRT | game, random_pos, search/engine |
| game/pgn.h | PGN 읽기 (여러 판, 주석·변화·NAG 건너뜀, SetUp/FEN) | core/movegen, notation |
| game/review.h | 기보 평가: 모든 포지션 깊이 평가, 수별 기호, JSON·PGN 출력 (docs/REVIEW.md) | game, notation, pgn, search/engine |
| train/train_config.h | 학습 설정(공통/FAST/DEEP), 저장·로드 | util/kvconfig |
| train/dataformat.h | 40바이트 PackedSample, 데이터 파일 R/W, 게임 경계 | core/position, util/fileio |
| train/targets.h | 모드별 타깃 계산, 함정 수 추세 | train_config, dataformat |
| train/float_net.h | float 망, 순/역전파, 양자화 내보내기 | eval/nnue, util/rng |
| train/optimizer.h | AdamW(희소 행 지연 갱신), LR 스케줄 | float_net |
| train/trainer.h | 배치, 손실, 증강, 고정 8조각 기울기 | float_net, optimizer, dataformat, targets |
| train/selfplay.h | 자기대국 워커, 샘플 기록(HCE는 정답 구성요소 계산에만) | game, search/engine, eval/hce, targets |
| train/checkpoint.h | 학습 상태 전체 저장/복원 | trainer, train_config, util/fileio, util/rng |
| train/train_loop.h | 세대 루프, 검증 세트, 게이트, 중단/재개 | selfplay, trainer, checkpoint, game/match, util/input |
| test/perft.h | perft, divide, 스위트 | core/movegen, util/timer |
| test/unit_tests.h | 단위 테스트 모음 | (각 모듈) |
| test/bench.h | 고정 포지션 벤치(노드 서명, NPS) | search/engine |
| test/test_runner.h | 테스트 명령 진입점, 엔진 대국 프리셋 | perft, unit_tests, bench, game/match |
| cli/settings.h | 사용자 설정(`dolus.cfg`) | search/limits, util/kvconfig |
| cli/board_view.h | ASCII 보드, 평가 막대 | core/position |
| cli/play_session.h | 대국/분석 세션 | settings, board_view, game, search/engine, util/input |
| cli/train_cli.h | 학습 명령 | train/train_loop, util/input |
| cli/review_cli.h | review 명령 (PGN → `<이름>.review.json`, `<이름>.review.pgn`) | settings, game/review |
| cli/uci.h | UCI 프로토콜 루프, UCI 자기 시험 | settings, search/engine, game/notation |
| cli/cli.h | 메인 메뉴 REPL, UCI 진입 판단 | settings, play_session, train_cli, uci, test/test_runner |

---

## 3. 코어 (보드, 수 생성)

### 3.1 기본 타입 (`core/types.h`)
- `Value`: `int32_t` 기반 centipawn. 폰은 항상 100입니다.
  - `VALUE_MATE = 32000`, `VALUE_INF = 32001`, `MAX_PLY = 128`, `MATE_IN_MAX_PLY = VALUE_MATE − MAX_PLY`.
  - 일반 평가값은 `±(MATE_IN_MAX_PLY − 1)`로 자릅니다.
- **Move (16bit)**: `from(6) | to(6) | flags(4)`

| flag | 의미 | flag | 의미 |
|---|---|---|---|
| 0 | 조용한 수 | 8–11 | 프로모션 N/B/R/Q |
| 1 | 폰 2칸 전진 | 12–15 | 캡처+프로모션 N/B/R/Q |
| 2 | 킹사이드 캐슬 | 4 | 캡처 |
| 3 | 퀸사이드 캐슬 | 5 | 앙파상 |

  - `is_capture`, `is_promotion`, `is_castle`, `is_ep`는 플래그 비트 검사 한 번입니다.
  - 움직인 기물은 `board[from]`으로 O(1)에 구하므로 따로 저장하지 않습니다.
  - 정렬용으로 `ExtMove { Move move; int32_t score; }`를 씁니다.
- `MOVE_NONE = 0`, `MOVE_NULL = 65`(생성될 수 없는 값).

### 3.2 보드 (`core/position.h`)
- 표현: `byType[7]`(0 = 전체, 1\~6 = 폰\~킹), `byColor[2]` 비트보드, `board[64]` 메일박스, 쪽별 non-pawn 재료 합(phase, NMP 조건, 교환 성향에 사용).
- **StateInfo** (do_move 때 스택에 push):
  - 복사 갱신: `castling`, `epSquare`, `rule50`, `pliesFromNull`, `key`, `pawnKey`, `materialKey`
  - 재계산: `captured`, `checkers`, `blockersForKing[2]`, `pinners[2]`, `checkSquares[6]`
  - NNUE 증분용 `DirtyPieces`(최대 3개: 이동·잡힘·프로모션 또는 캐슬 룩)
- 앙파상 칸은 실제로 합법적으로 잡을 수 있을 때만 설정합니다. 그래야 해시와 반복 판정이 정확합니다.
- **gives_check(m)**: 포지션마다 한 번 계산한 `checkSquares[pt]`와 디스커버드 후보로 거의 O(1)에 판정합니다. 수 생성 때 모든 수의 체크 여부를 계산하지 않습니다(대부분 컷오프로 탐색되지 않음).
- **is_legal(m)**: pseudo-legal 수 중 킹 이동, 핀된 기물, 앙파상만 정밀 검사합니다.
- **is_pseudo_legal(m)**: TT 수와 킬러 수를 생성 없이 검증합니다.
- **see_ge(m, threshold)**: Static Exchange Evaluation. 수 정렬, QS 가지치기, 체크 연장 조건에 씁니다.
- **무승부 판정** `is_draw(ply)`:
  - 50수 규칙(`rule50 ≥ 100`, 체크메이트가 아닐 때), 기물 불충분(KvK, KNvK, KBvK, 같은 색 칸 비숍들만).
  - 반복: 탐색 트리 안에서는 2회 반복을 무승부로 보고, 실제 대국(`game.h`)은 3회 동형입니다. 키 비교는 `min(rule50, pliesFromNull)` 범위에서 2수 간격으로만 합니다.
  - 무승부 점수는 0입니다(contempt 없음).
- `flip()`: 색 반전 포지션. 대칭 테스트에 씁니다.
- **Chess960**: 캐슬링 권리마다 룩 원위치와 통과 칸을 저장합니다. 표준 체스는 이 일반 규칙의 특수한 경우입니다.
  - 캐슬 수는 `from = 킹, to = 킹 도착 칸(g/c 파일)`, 플래그 캐슬입니다. 킹이 이미 도착 칸에 있으면 `from == to`일 수 있습니다.
  - 비어 있어야 하는 칸: 킹 경로와 룩 경로에서 킹·캐슬 룩의 원래 칸을 뺀 것. 공격 검사는 킹 경로 전체를 킹·캐슬 룩을 뺀 점유로 봅니다.
  - FEN 입력은 `KQkq`(X-FEN)와 Shredder 파일 문자(`A-H/a-h`)를 모두 받습니다. 출력은 룩이 가장 바깥이면 `KQkq`, 아니면 파일 문자입니다.
  - 수 입력은 SAN `O-O`/`O-O-O`, UCI `킹→도착 칸`, `킹→자기 룩 칸`을 모두 받습니다.

### 3.3 공격 생성
- 슬라이더는 **매직 비트보드**입니다(ARM에는 PEXT가 없음). 매직 숫자는 처음 실행할 때 고정 시드로 찾습니다(수십 ms).
- 리퍼(나이트, 킹, 폰)는 테이블입니다. `between[64][64]`, `line[64][64]` 테이블로 핀과 체크 차단을 계산합니다.

### 3.4 특수 상황별 생성 함수
`template<GenType T> ExtMove* generate(const Position&, ExtMove*)`

| GenType | 생성 대상 | 사용처 | 최적화 포인트 |
|---|---|---|---|
| `CAPTURES` | 캡처 + 퀸 프로모션 | QS, 주탐색 캡처 단계 | 목표 칸을 상대 기물로 한정 |
| `QUIETS` | 조용한 수 + 언더프로모션 | 주탐색 후반 단계 | 캡처 단계에서 컷이 나면 호출 없음 |
| `QUIET_CHECKS` | 체크를 주는 조용한 수 | (선택) | `checkSquares` 교집합 + 디스커버드 후보만 |
| `EVASIONS` | 체크 회피 수 | 체크 중 모든 노드 | 더블 체크면 킹 수만, 싱글 체크면 `between ∪ checker`만 |
| `NON_EVASIONS` | CAPTURES ∪ QUIETS | perft | — |
| `LEGAL` | 합법수 전체 | 루트, CLI, 종료 판정 | pseudo + `is_legal` 필터 |

- `has_legal_move(pos)`: 첫 합법수를 찾는 즉시 끝납니다. 종료 판정과 무작위 포지션 검증에 씁니다.
- 기동성 평가(HCE)는 수 리스트 없이 공격 비트보드 popcount로 계산합니다.
- "전술 수"는 CAPTURES 생성기가 내는 수(퀸 프로모션, 프로모션이 아닌 캡처)입니다. 언더프로모션은 캡처여도 조용한 수로 취급합니다.

---

## 4. 탐색

### 4.1 제한과 시간 관리 (`limits.h`, `timeman.h`)
| 제한 | 의미 | 동작 |
|---|---|---|
| `time` (ms) | 수당 시간 | 그 시간을 끝까지 쓰고 도달하면 즉시 중단(hard) |
| `nodes` | 전체 노드 수(모든 쓰레드 합) | 도달하면 즉시 중단 |
| `depth` | 반복 깊이 상한 | 이 깊이를 넘는 반복은 시작하지 않음 |
| 대국 시계 (`wtime/btime/inc/movestogo`) | UCI·CLI 시계 대국 | soft와 hard 계산 |

- **soft/hard (시계 대국)**: `soft = remaining/30 + inc·3/4`, `hard = min(remaining/4, soft·4)`. 직전 반복 시간 × 2가 남은 soft 시간을 넘으면 다음 반복을 시작하지 않습니다. UCI는 `Move Overhead`만큼 시간을 남깁니다.
- **검사 방식**: 노드 카운터는 쓰레드마다 따로 둡니다(relaxed atomic). 제한 검사는 메인 쓰레드만 합니다.
  - 1 쓰레드: 노드 제한은 매 노드 검사(정확히 지킴, 중단 요청 뒤의 노드는 세지 않음).
  - 여러 쓰레드: 메인 256노드마다 전체 합을 검사하므로 `쓰레드 수 × 약 256`만큼 넘을 수 있습니다.
  - 시간과 외부 중단 요청(`stop` 입력)은 1024노드마다 확인합니다.
  - 제한에 닿으면 공유 `stop` 플래그를 세웁니다. 헬퍼는 이 플래그만 읽습니다.
- **중단되었을 때 결과**: 마지막으로 끝난 반복의 최선수를 씁니다. 중단된 반복에서 점수가 나온 수가 이전 최선보다 높으면 그 수를 채택합니다.
- **깊이 제한의 의미**: 반복 깊이 d만 제한합니다. 체크 연장은 `ply < 2·d`까지 허용하고, QS는 제한과 별개입니다(최대 도달 깊이는 `seldepth`로 보고).
- **메이트 증명 시 중단**: 루트 점수가 메이트(승·패 모두)이고 반복 깊이가 메이트까지의 ply 이상이면 탐색을 끝냅니다. 그 수순은 전폭 탐색 범위 안에서 확인된 것이기 때문입니다. UCI `go infinite`만 규약대로 `stop`까지 계속합니다.

### 4.2 노드 탐색 흐름 (Negamax + PVS)
```
negamax(α, β, depth, ply, pvNode, cutNode):
  if depth <= 0: return qsearch(...)
  노드 수 증가 (메인: 제한 검사)
  if stop: return 0
  if ply>0: 무승부 → 0, mate distance pruning
  TT probe: tte.depth >= depth && bound 가 맞고 && !PV → 컷
  staticEval: TT 의 eval 또는 evaluate() (차례 기준)
  if 체크 중: 가지치기 생략 → 회피 수 탐색
  [rfp]  !PV, depth<=6, eval − 80·depth >= β → eval 반환
  NMP:   !PV, eval >= β, 직전 수가 null 아님, 우리 non-pawn 재료 > 0, depth >= 3
         R = 3 + depth/4 + min(3, (eval−β)/200)
         v = −search(null 이후, −β, −β+1, depth−1−R)
         v >= β 이면 검증 탐색 search(β−1, β, depth−R) (그 아래 일정 ply 까지 NMP 금지)
         검증도 >= β 이면 v 반환 (증명되지 않은 메이트 점수는 β)
  [iir]  TT 수가 없고 depth>=4 → depth −1
  MovePicker 루프:
     합법성 검사, moveCount++
     [lmp]      !PV, depth<=8, 조용한 수 moveCount > 3 + depth² → 나머지 조용한 수 생략
     [futility] depth<=6, eval + 100 + 100·depth <= α 인 조용한(체크 아닌) 수 생략
     [see]      depth<=6, 조용한 수 SEE < −50·depth, 캡처 SEE < −100·depth 생략
     연장: gives_check && SEE >= 0 && ply < 2·rootDepth → +1
     첫 수: full window PV 탐색
     이후: LMR 감소 r 로 null window → 필요하면 감소 없이 → 필요하면 full window
  합법수 0 → 체크면 −MATE+ply, 아니면 0
  TT store(bound, depth, 값(메이트 보정), staticEval, 최선수)
```
- **LMR**: 조용한 수와 SEE < 0 캡처, `depth ≥ 3`, `moveCount > 1 + PV`. `lmr[d][m] = 0.75 + ln(d)·ln(m)/2.25`(init 때 계산)에서 PV·체크 주는 수는 빼고 cutNode는 더하며, 히스토리/8192를 뺍니다. `[0, newDepth−1]`로 자릅니다.
- **수 정렬 (MovePicker)**: TT 수 → 좋은 캡처(SEE ≥ 0, MVV-LVA + 캡처 히스토리, 하나씩 꺼내는 부분 선택 정렬) → 킬러 2개 → 카운터무브 → 조용한 수(버터플라이 히스토리) → 나쁜 캡처. 나쁜 캡처는 같은 배열 앞쪽에 모아 스택을 아낍니다(헬퍼 쓰레드 스택이 작은 모바일 고려). 체크 중에는 회피 단일 단계, QS는 캡처 단계만 씁니다.
- **히스토리**: gravity 갱신 `v += b − v·|b|/16384`, 보너스 `min(32d² + 16d, 1600)`. 컷을 낸 조용한 수는 +, 먼저 시도한 조용한 수·캡처는 −. TT 컷을 낸 조용한 수도 킬러·히스토리에 반영합니다. 새 대국과 `clearhash`에서 비웁니다.
- **기법 스위치 (`SearchFeatures`)**: 모든 기법은 끄고 켤 수 있습니다. 새 기법은 SPRT를 통과할 때만 기본으로 켭니다.

| 스위치 | 기본 | 설정 키 / 프리셋 수식어 |
|---|---|---|
| aspiration, null_move, lmr, history, check_ext, qsearch | 켬 | (프리셋 `v1`은 모두 끔) |
| rfp, lmp, futility | 켬 | `prune_rfp`, `prune_lmp`, `prune_futility` / `+rfp` … |
| iir, see_prune | 켬 (3.1, SPRT H1) | `prune_iir`, `prune_see` / `+iir`, `+see` |

  - 엔진 대국 프리셋: `v1`(M3 탐색), `v2`(가지치기 모두 끔), `v3`(3.0 기본: iir·see 끔), `v4`(현재 기본). 프리셋이나 `nnue:<망>.nnue` 뒤에 `+기법`/`-기법`을 붙여 비교합니다(예: `v4-see`, `v2+rfp`, `nnue:a.nnue-iir`).
  - 학습 자기대국·게이트 엔진도 같은 기본값(v4)을 씁니다.
  - 3.1에서 시험한 루트 함정 수 보정(깊이에 따른 루트 점수 추세로 가점·감점)은 NNUE·HCE 모두 H0(−10, −23 Elo)이라 코드를 지웠습니다. FAST 타깃의 함정 수 추세(`w_trap`, §6.3)는 학습 기능이라 별개로 남아 있습니다.

### 4.3 Quiescence Search
- 체크가 아니면 stand-pat: `eval ≥ β → 반환`, `α = max(α, eval)`.
- `CAPTURES` 단계만 탐색합니다. SEE가 음수인 캡처는 제외하고, `eval + 잡히는 기물 가치 + 200 < α`이면 건너뜁니다(delta pruning).
- 체크 중이면 `EVASIONS` 전체를 탐색합니다.
- TT는 depth 0으로 조회하고 저장합니다.

### 4.4 반복 심화와 루트 (`search.h`)
- 반복 깊이 d = 1, 2, …
- **Aspiration**: d ≥ 4부터 직전 최선 점수 ± 25로 시작합니다. 실패하면 실패한 쪽을 `v ∓ delta`(delta 2배)로 넓히고, delta > 1000이면 무한 창입니다.
- **루트 수** `RootMove { move, score, prevScore, pv, nodes }`
  - 반복이 끝나면 점수 순, 같으면 이번 반복의 서브트리 노드 수 순으로 정렬합니다(다음 반복의 수 정렬).
  - 루트는 PVS입니다. 첫 수는 full window, 나머지는 null window로 보고 α를 넘으면 다시 탐색합니다. fail high면 그 수를 맨 앞으로 옮기고 곧바로 반환합니다.

### 4.5 TT (`tt.h`)
- 엔트리 10바이트: `key16`, `move16`, `value16`, `eval16`, `depth8`, `genBound8`(세대 5bit + PV 1bit + bound 2bit).
- 클러스터: 엔트리 3개 + 패딩 = 32바이트. 인덱스는 `mulhi64(key, clusterCount)`.
- **사용 규칙**: `tte.depth ≥ depth`이고 bound가 맞을 때만 점수 컷(EXACT 항상, LOWER는 `≥ β`, UPPER는 `≤ α`). 깊이가 모자라도 TT 수와 staticEval은 씁니다.
- **교체**: 같은 키면 새 결과가 더 깊거나 EXACT이거나 다른 세대일 때 갱신합니다. 같은 키가 없으면 클러스터에서 `depth − 8·age`가 최소인 엔트리를 바꿉니다.
- **대국 간 유지**: `new_search()`는 세대만 올립니다. `keep_tt`(기본 켬)면 새 대국에서도 지우지 않습니다. `clearhash`로 비웁니다.
- 메이트 점수는 저장할 때 `+ply`, 꺼낼 때 `−ply`로 보정합니다.
- `hashfull()`: 앞 1000개 클러스터 중 현재 세대 엔트리 비율(‰).
- 의도: 색 반전 포지션 공유는 하지 않습니다(키·관점 처리 복잡도 대비 이득이 작음).

### 4.6 Lazy SMP (`threads.h`)
- N개 쓰레드가 같은 루트에서 반복 심화를 합니다. 메인 Worker는 호출한 쓰레드에서, 헬퍼는 탐색마다 새 `std::thread`로 돕니다.
- 공유: TT, `stop` 플래그. 쓰레드별: Position 사본, 히스토리, 킬러, accumulator 스택, 평가 캐시.
- **깊이 분산**: 헬퍼는 20칸 skip 테이블(SkipSize/SkipPhase)에 따라 일부 깊이를 건너뜁니다(탐색 다양성).
- 제한 검사와 진행 보고는 메인만 합니다. 메인이 끝나면 `stop`을 세워 헬퍼를 멈추고 합류시킵니다.
- **결과 선택**: 기본은 메인 결과입니다. 헬퍼가 더 깊이 완료했고 점수가 더 높으면 그 헬퍼의 수를 씁니다.
- 기본 쓰레드 수는 `hardware_concurrency / 2`(모바일 빅코어 추정)입니다.
- 학습은 Lazy SMP 대신 **게임 단위 병렬**(워커마다 쓰레드 1개 엔진)을 씁니다. 결정적이고 더 효율적이기 때문입니다.

### 4.7 근사 최선수 랜덤 선택 (`root_select.h`)
- 의도: 같은 포지션에서 늘 같은 수만 두지 않게 하고(대국 다양성, 학습 탐험), 기력 손실은 margin 안으로 묶습니다.

| 설정 키 | 의미 |
|---|---|
| `random_margin` (cp) | 0이면 끔 |
| `random_until_ply` | 이 게임 ply 전까지만 (0이면 항상) |
| `random_candidates` | 후보 수 K, 기본 4 |
| `random_mode` / `random_temp` | `uniform` 또는 `weighted`(softmax `exp((s − best)/(100·T))`) |

- 알파베타에서는 최선수 외의 수에 정확한 점수가 없으므로, 탐색 뒤 **null-window 검증**을 합니다.
  1. 후보 = 메인 루트 순서 상위 K−1개(최선수 제외).
  2. 창 `(best − margin − 1, best + 1)`, 깊이 `완료 깊이 − 1`로 검증해 `best − margin` 이상인 수만 남깁니다.
  3. 검증 비용 상한은 원래 탐색의 20%(최소 5000노드, 시간 제한 탐색이면 시간도 20%)이고, 넘으면 남은 후보를 생략합니다.
- 메이트 점수에는 적용하지 않습니다. 깊이 1에서는 검증이 QS가 되어 정확한 점수를 얻습니다.
- 통계에 "고른 수 / 원래 최선 / 후보 수"를 표시합니다.

### 4.8 통계 (`stats.h`)
- **반복 정보 (IterationInfo)**: depth/seldepth, 점수(차례 기준)와 bound, nodes, nps, 경과 ms, hashfull, TT 적중률, PV.
- **탐색 요약 (SearchStats)**: TT 조회·적중·컷, 베타 컷과 첫 수 컷 비율(수 정렬 품질), NMP 시도·컷·검증 실패, LMR 횟수·재탐색 비율, Aspiration 실패, 유효 분기율, 쓰레드별 노드, 랜덤 선택 결과.
- **대국 통계 (GameStatEntry)**: 엔진이 둔 수마다 ply, SAN, 둔 쪽, 둔 쪽 입장 점수, 깊이, 노드, 시간.
- CLI 표시 예시 (흑이 생각할 때):
```
d 12/19  -0.45 (흑 입장)  nodes 3,452,100  nps 412k  2.37s  hash 23.4%  tt 41%
  pv: e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7
```

---

## 5. 평가

### 5.1 수작업 평가 (HCE, `hce.h`)

#### 5.1.1 공통 원칙
- 단위는 centipawn이고 `evaluate_hce()`는 **차례 기준**을 반환합니다. 내부 합산은 백−흑으로 하고 마지막에 한 번 부호를 맞춥니다.
- **Tapered eval**: 모든 세부 항목은 `(mg, eg)` 쌍입니다.
  - `phase = N + B + 2·R + 4·Q` (두 쪽 합, 최대 24)
  - `score = (mg·phase + eg·(24 − phase)) / 24`
- **항목 소유권**: 하나의 요소는 하나의 카테고리에서만 점수를 받습니다(이중 계산 방지). 아래 각 카테고리의 "소유"가 기준입니다.
- **계산 순서**: 공격 맵(쪽별·기물종별 공격, 2중 공격, 폰 공격, 킹 존)을 먼저 계산하고 이후 항목들이 재사용합니다. 폰 구조 전용 항목은 `pawn_cache`(pawnKey 기준)로 캐싱합니다.
- **분해표**: `HceBreakdown`에 카테고리별 백·흑·백−흑과 교환 성향 항, 합계, phase를 담습니다. CLI `eval` 명령이 표시합니다.
- **대칭 요구**: 차례 기준 `hce(p) == hce(flip(p))`. 단위 테스트로 검증합니다.
- 의도: 전술(핀·포크 등)과 "수를 세어야 하는" 순환 항목은 HCE에 넣지 않습니다. 탐색이 다루고, HCE는 정적으로 계산 가능한 포지션 특징만 봅니다.

#### 5.1.2 카테고리와 배수
순위가 높을수록 배수가 큽니다. 각 카테고리 값 = Σ(세부 항목 원점수) × 배수.
- 기물 점수(배수 1.00)는 cp 단위를 정하는 기준점입니다. 순위는 8위지만 원래 값이 커서 재료 손실을 가볍게 보지 않습니다.

| 순위 | 카테고리 | 배수 | 컨셉 반영 |
|---|---|---|---|
| 1 | 킹 안전 | 1.50 | 상대 킹 도주로 제한, 킹 존 압박, mop-up |
| 2 | 주도권 | 1.40 | 정적으로 계산 가능한 위협과 템포만 |
| 3 | 기동성 | 1.30 | 상대 안전 수 감소(제한)에 큰 가중치 |
| 4 | 기물 조화 | 1.20 | |
| 5 | 기물 침투 | 1.15 | |
| 6 | 중앙 제어 | 1.10 | 공간(space) 포함 |
| 7 | 약점 | 1.05 | |
| 8 | 기물 점수 | 1.00 | cp 기준점 |
| 9 | 폰 구조 | 0.90 | |

배수와 세부 가중치는 모두 `hce_weights.h`의 `HceWeights`에 있고 `nets/hce.cfg`로 저장·로드할 수 있습니다(Texel 튜닝 대상).

#### 5.1.3 세부 항목 (mg / eg, cp)

**8. 기물 점수 (동적)**

| 항목 | 값 |
|---|---|
| 폰 | 100 / 100 (고정) |
| 나이트 | 310 / 290, 아군 폰이 5개를 넘을 때 1개당 +6, 서로 막힌 폰 쌍 1개당 +4 (닫힌 포지션) |
| 비숍 | 330 / 320, 중앙(c\~f) 폰이 8개보다 적은 수 1개당 +5, 막힌 폰 쌍 1개당 −3 |
| 룩 | 480 / 530, 열린 포지션 폰 1개당 +3, 아군 폰이 5개를 넘을 때 1개당 −3 |
| 퀸 | 950 / 1000 |

**1. 킹 안전 (소유: 킹 존 공격, 도주로, 킹 근처 파일·대각선, 폰 방패·폭풍, mop-up)**
- **킹 존 공격**: 기물종별 공격 단위(N 2, B 2, R 3, Q 5)를 더하고, 공격자가 2개 이상일 때만 `min(500, 2·단위합²)` 벌점(eg는 1/4)을 줍니다.
- **안전한 체크 칸**: 상대가 체크를 걸 수 있고 우리가 막지 못하는 칸은 고정 벌점이 아니라 **킹 존 공격 단위에 더합니다**(N 3, B 2, R 3, Q 3). 후속 공격이 없는 '의미 없는 체크' 가능성은 점수가 되지 않게 하려는 의도입니다.
- **도주로**: 킹이 갈 수 있는 안전한 칸 수 0칸 −60, 1칸 −30, 2칸 −10 (eg 절반). 양쪽 대칭이라 상대 도주로를 막는 것이 곧 가점입니다.
- **킹 근처 파일**: 열린 파일 −25, 반열린 파일 −12.
- **약한 대각선**: 킹 대각선을 폰이 막지 않고 상대 비숍·퀸이 그 색 칸을 통제하면 −20.
- **폰 방패**: 킹 앞 2랭크 이내 아군 폰 하나당 +12. 폰 폭풍(상대 폰 접근)은 거리별 −5 \~ −20.
- **mop-up (eg)**: 재료로 200 이상 앞설 때만. 상대 킹이 가장자리·코너에 가까울수록, 두 킹이 가까울수록 +. 체크메이트로 마무리하기 위한 항목입니다.

**2. 주도권 (소유: 위협, 템포)**
- 템포(둘 차례인 쪽): +15 / +5
- 위협: 폰이 기물 공격 +45 / +40, 마이너가 룩·퀸 공격 +35 / +30, 룩이 퀸 공격 +30 / +25
- 다음 수에 안전한 폰 전진으로 위협을 만들 수 있으면 +10 / +8

**3. 기동성 (소유: 안전 이동 칸, 핀 제한, 갇힌 기물)**
- 안전 칸 = 아군 기물이 없고 상대 폰이 공격하지 않는 칸. 기물종별 점수 `span·(√(n/max) − 0.5)`.
- **핀 제한**: 킹으로 핀된 기물은 기물 가치의 10%, 더 비싼 기물로 핀된 경우(상대적 핀)는 5% 벌점.
- **상대 제한(컨셉 핵심)**: 기동성이 대칭으로 계산되므로 상대 안전 칸을 줄이면 곧 가점입니다. 안전 칸이 1개 이하인 상대 기물(갇힘)마다 +25 / +35를 더 줍니다.

**4. 기물 조화 (소유: 아웃포스트, 비숍 쌍, 배터리, 파일 위 룩, 과부하, 협공)**
- 아웃포스트(상대 폰이 공격할 수 없고 아군 폰이 보호): 나이트 +30 / +20, 비숍 +15 / +10
- 비숍 쌍 +40 / +60
- 룩: 열린 파일 +25 / +15, 반열린 파일 +12 / +8, 룩 배터리 +15 / +10
- 퀸과 룩·비숍 배터리 +12
- 과부하: 혼자서 공격받는 아군 기물 2개 이상을 지키는 기물 1개당 −20 / −15
- 협공: 상대 기물이나 칸 하나를 아군 기물 2개 이상이 공격하고 방어 수보다 많으면 +8씩(상한 5개)

**5. 기물 침투 (소유: 상대 진영의 폰 아닌 기물)**
- 기본점: 상대 6\~8랭크 +10, 5랭크 +5.

| 조건 | 가점 |
|---|---|
| 보호받음 | +10 |
| 퇴로 있음 (뒤쪽 안전 칸 ≥ 1) | +5 |
| 상대 약점(고립 폰, 구멍)을 공격 | +10 |
| 상대 킹 존에 닿음 | +12 / +6 |
| 그 기물이 막는 상대 이동 칸 1개당 | +2 (상한 8칸) |
| 상대 폰이 영원히 공격할 수 없는 칸 | +15 / +10 |

- 더 싼 상대 기물에 공격받으면서 보호가 부족하면 −20 / −16.

**6. 중앙 제어 (소유: 중앙 점유·공격·안전, 공간)**
- 점유(d4/e4/d5/e5): 폰 +20, 기물 +10. 확장 중앙(c3\~f6)은 절반.
- 중앙 공격: 칸당 폰 +6, 마이너 +4, 룩 +2, 퀸 +1 (싼 기물로 통제할수록 가점).
- 중앙에 있는 기물이 공격받고 보호가 없으면 −15.
- **공간(컨셉)**: 상대 진영 칸 중 우리 공격이 상대보다 많은 칸 1개당 +3 / +1. 아군 폰 뒤의 안전한 칸(c\~f 파일) +2.

**7. 약점 (소유: 보호 상태, 고립 기물, 약한 색 칸, 구멍)**
- 공격받고 보호가 없는 기물: 기물 가치의 15% 벌점. 공격받지 않고 보호만 없으면 −5.
- 보호받는 기물 +3, 고립 기물(반경 2칸에 아군 없음, 보호 없음) −10.
- 약한 색 칸: 그 색 비숍이 없고 그 색 폰이 2개 이하이며 상대에게 그 색 비숍이 있으면 −20 / −15.
- 구멍(아군 폰이 영원히 공격할 수 없는 중앙 근처 칸) −8 / −4씩.

**9. 폰 구조 (소유: 폰 고유 구조, 캐시 대상)**

| 항목 | mg / eg |
|---|---|
| 더블 폰 | −12 / −25 |
| 고립 폰 | −12 / −18 |
| 뒤처진 폰 | −10 / −12 |
| 폰 체인(보호받는 폰) | +8 / +6 |
| 통과 폰 | 랭크별 테이블 (7랭크 +100 / +180) |

- 통과 폰 추가: 연결 +30%, 경로가 빔 +20%, 보호 +15%, 엔드게임에서 킹 거리(아군 −2, 상대 +5 / 칸), 규칙의 사각형을 벗어난 폰 엔드게임 +300(eg).

#### 5.1.4 교환 성향 (`hce_exchange`, 기본 켬)
- 의도: 유리하면 변수를 줄여 승리를 굳히도록 기물 교환을 유도하고 상대의 교환 제안을 거절하지 않게, 불리하면 변수를 남기도록 교환을 피하게 합니다.
- 계산 (백 기준 cp, 카테고리 밖이라 배수 없음):
  ```
  D  = 재료 차 (백 − 흑, 폰 100·N 310·B 330·R 480·Q 950), ±exchangeCap(600) 으로 자름
  p  = (24 − phase) / 24          교환 진행도: 기물이 적을수록 1에 가까움
  항 = D × p × exchangePct / 100   (exchangePct 기본 10)
  ```
  - 앞선 쪽은 기물을 바꿀수록(p 증가) 가점이 커지고, 뒤진 쪽은 같은 만큼 감점이 커집니다. 재료가 같으면 0입니다.
  - 예: 룩 하나 앞섬(480), 퀸이 있을 때 phase 10 → +28, 퀸을 바꾼 뒤 phase 2 → +44.
- tapered 합계에 더한 뒤 메이트 범위 밖으로 자릅니다. `eval` 분해표에 "교환 성향" 줄로 보입니다.
- 스위치는 엔진 옵션 `hce_exchange`(EvalContext로 전달)이고, 계수는 `HceWeights`의 `exchangePct`, `exchangeCap`입니다.
- 3.3에서 기본으로 켰습니다: sprt2(HCE `v4+exch` 대 `v4`, 수당 1500 ms, 7582판) +5.6 ± 6.4 Elo, SPRT(−5, 5) H1. 95% 구간이 0을 포함할 만큼 이득은 작습니다. 기본값 상수 `eval::HceExchangeDefault` 하나가 엔진 옵션과 학습(자기대국 샘플의 HCE 값 → FAST 정답, DEEP의 HCE 비중)에 함께 쓰입니다. 끄려면 설정 `hce_exchange false`.
- 학습 타깃의 HCE(`selfplay.h`)는 `HceExchangeDefault`를 따릅니다.

### 5.2 NNUE (`nnue_*.h`)

#### 5.2.1 구조
```
입력(관점별): 768 piece-square + 12 부가 특징
  - 캐슬링 4 (우리 K, 우리 Q, 상대 K, 상대 Q)
  - 앙파상 파일 8 (실제 합법 캡처가 있을 때만)
Feature Transformer: 780 → H (망 타입 H128 | H256)   ×2 관점 (가중치 공유)
활성화: SCReLU (clamp(x, 0, QA)²)
출력: concat[둘 차례 관점, 상대 관점] (2H) → 1
```
- **망 깊이**: 은닉층 1개(FT)와 출력층으로 된 2층 망입니다(가중치 층 2개: 780→H, 2H→1). 은닉층을 더 두는 구조는 §10에 적었습니다.
- **망 타입 H128 · H256** (`hidden`, 학습 설정 128 | 256, 기본 256): 파일 헤더에 H가 기록되고 엔진은 망을 불러올 때 타입을 고릅니다. 계산 커널(accumulator 갱신·재계산·루트 캐시·출력층)은 H를 컴파일 타임 상수로 받는 템플릿이고, `with_hidden`이 망마다 한 번 분기해 타입별 커널을 부릅니다. 그래서 루프 길이가 고정되고 FT 행이 빈틈없이(행 간격 = H) 놓입니다. 배열은 H256 크기로 잡고 H128은 앞부분만 씁니다. 학습 중에는 바꿀 수 없습니다.
  - 기본 H256 근거: 두 타입을 동시에 15시간(FAST → DEEP) 학습한 best를 수당 100 ms로 2000판 대결해 H256이 +55 ± 14 Elo였습니다. H256은 계산이 느려 같은 시간에 세대가 약 11% 적었고 시간 고정 대결이라 탐색도 불리했는데 이겼습니다. 짧은 학습(60세대)에서는 H128이 앞섰으므로, 휴대폰에서 짧게 학습할 때는 H128이 나을 수 있습니다.
- 특징 인덱스(관점 p): 기물 `(우리0/상대1 ·6 + 종류−1)·64 + (p가 흑이면 sq^56)`, 캐슬링 `768 + …`, 앙파상 `772 + 파일`.
- **차례**는 별도 입력이 아니라 concat 순서에 담깁니다. 색 대칭이 구조적으로 보장되고, 출력이 곧 차례 기준 cp라 변환이 없습니다.
- **양자화**: FT int16(QA=255), 출력 가중치 int16(QB=64).
  - 정수 계산: `sum = Σ clamp(acc,0,QA)²·w` → `out = sum/QA + outB` → `cp = out·SCALE/(QA·QB)`. 결과는 메이트 범위 밖으로 자릅니다.
  - 학습 단위는 망 출력 1.0 = 100cp이고 SCALE=100으로 내보냅니다. 가중치를 그대로 양자화하므로 정밀도 손실이 없습니다. SCALE은 파일 헤더 값을 씁니다.
- **SIMD**: AVX2·NEON 출력층은 int32 누적입니다. 망을 불러올 때 출력 가중치의 `Σ QA²·|w|`가 int32에 들어가는지 검사해 넘으면 int64 스칼라 경로로 바꿉니다. 학습은 가중치를 `|w| ≤ 1.98`로 잘라 항상 int32 경로가 성립하게 합니다.

#### 5.2.2 증분 갱신과 캐시 ("이전 정보 재활용")
- **Accumulator 스택**: 탐색 쓰레드마다 `MAX_PLY+4`칸. 수를 둘 때는 상태 포인터와 키만 기록하고(비용 0), `evaluate()`가 불릴 때 마지막으로 계산된 조상부터 DirtyPieces·캐슬링·앙파상 차이를 반영합니다(지연 갱신). 평가하지 않고 컷된 노드는 비용이 없습니다. 경로의 변경이 너무 많으면 그 노드만 처음부터 계산합니다.
- 스택 최상단이 평가 대상과 다르면(탐색 밖 호출, CLI `eval` 등) 루트 캐시로 다시 맞춥니다.
- **루트 캐시**: 쓰레드마다 마지막 루트의 accumulator와 기물별 비트보드를 보관합니다. 다음 수·무르기의 새 루트는 비트보드 차이만 반영해 만듭니다.
- **평가 캐시**: 쓰레드마다 `key → eval`(16K 엔트리). 최종 평가(모드 반영)를 저장합니다.
- **공유 망**: `eval::current_network()`(shared_ptr). 각 쓰레드는 탐색 준비 때 스냅숏을 쥡니다. 망이 바뀌면 Engine이 다음 `go`에서 TT를 비우고 쓰레드별 캐시도 비웁니다. `set_fixed_network`로 엔진마다 다른 망을 고정할 수 있습니다(학습 자기대국, 게이트, 망 비교).

#### 5.2.3 파일 포맷 (`.nnue`, v3)
```
magic "DLS3NNUE" | version u32 (3) | arch_hash u32 | H u32 (128 | 256) | QA u32 | QB u32 | SCALE u32
ft_weights int16[780·H] | ft_bias int16[H] | out_weights int16[2H] | out_bias int32
checksum u32 (앞의 모든 바이트의 CRC-32)
```
- 크기: H256 400,936바이트, H128 200,488바이트. 3.1 이전 형식(v1·v2)은 읽지 않습니다(새로 학습).
- 불러올 때 magic, 버전, 구조 식별값, H/QA/QB, 크기, 체크섬을 검사하고 하나라도 어긋나면 거부합니다(기존 망 유지).
- 저장은 원자적 저장이라 중단돼도 반쯤 쓴 파일이 남지 않습니다.

### 5.3 평가 디스패처 (`evaluate.h`)
| 모드 | 동작 |
|---|---|
| `nnue` (기본) | NNUE만 |
| `hce` | HCE만 |
| `hybrid` | `(1−w)·NNUE + w·HCE` (둘 다 차례 기준 cp), w = `hce_weight`(기본 0.3) |

- 상황(재료, 망 유무 등)에 따라 모드를 자동으로 바꾸지 않습니다. 사용자가 엔진의 판단 근거를 항상 알 수 있게 하려는 의도입니다.
- `nnue`/`hybrid`에 망이 없으면 대화형 CLI는 탐색을 거부하고 "`net <file>`로 망을 지정하거나 `evalmode hce`로 모드를 바꾸세요"를 출력합니다. UCI만 GUI 대국이 깨지지 않게 HCE로 대신 둡니다(§7.3).
- 모드, `hce_weight`, HCE 가중치, `hce_exchange`가 바뀌면 TT와 평가 캐시를 비웁니다(저장된 값이 이전 평가 기준이므로).
- 학습(자기대국, 게이트)의 엔진은 항상 `nnue`로 고정합니다. 학습에서 HCE를 부르는 곳은 `selfplay.h`의 샘플 기록 단계뿐입니다.

---

## 6. 학습

### 6.1 공통
- 실행 폴더 `runs/<name>/`:
```
config.cfg           학습 설정 (kvconfig)
checkpoint.bin       현재 상태 / checkpoint.prev.bin 직전 상태
data/gen_00012.bin   세대별 샘플 (헤더 없는 40바이트 레코드 연속)
nets/gen_00012.nnue  세대별 양자화 망 / nets/best.nnue 현재 최선 망
log.csv              세대별 기록 (아래)
```
- **샘플 포맷 (PackedSample, 40바이트, LE)**. 점수·결과는 모두 그 포지션의 **차례 기준**입니다.

| 필드 | 크기 | 내용 |
|---|---|---|
| occupancy | 8 | 점유 비트보드 |
| pieces | 16 | 니블×32 (점유 비트 순서의 기물 코드) |
| flags | 1 | 차례(1) · 캐슬링(4) · 앙파상 유무(1) · HCE 기록 여부(1) · 시끄러움(1, 3.1) |
| ep_file | 1 | |
| rule50 | 1 | |
| result | 1 | int8, +1/0/−1 |
| plies_to_end | 2 | u16, 게임 끝까지 남은 ply |
| search_score | 2 | int16 cp (FAST: 둔 수의 깊이 1 점수, DEEP: 루트 점수) |
| hce | 2 | int16 cp, hce(s_t) (정답 계산용, 없으면 0) |
| hce_prev_own | 2 | int16 cp, 같은 쪽 직전 포지션 s_{t−2}의 HCE |
| ply | 2 | u16 |
| trap | 2 | int16 cp, FAST 함정 수 추세 (§6.3) |

- 타깃은 저장하지 않고 **구성 요소**를 저장합니다. 학습할 때 설정에 맞춰 타깃을 계산하므로 가중치를 바꿔도 데이터를 다시 만들 필요가 없습니다.
- **게임 경계**: 한 게임의 샘플은 연속으로 저장되고 `plies_to_end`가 1씩 줄어듭니다. 이 값이 줄지 않는 곳이 새 게임의 시작입니다(`game_index`).
- **검증 세트 (게임 단위)**: 최신 세대에서 `val_every`(기본 20, 3.0은 50)번째 게임마다 한 판 전체를 검증 세트로 씁니다. 창에 들어가는 모든 세대에서 같은 번호의 게임은 학습에서 뺍니다. 같은 게임의 이웃 포지션이 학습에 섞이면 검증 loss가 암기를 함께 재기 때문입니다.
- **손실**: 망 출력과 타깃 모두 cp/100 단위의 MSE가 기본입니다(선택: Huber δ=1, 시그모이드 공간 `(sigmoid(y/4) − sigmoid(t/4))²`). 타깃은 ±20(=2000cp)으로 자릅니다.
- **loss 읽는 법**: FAST 타깃에는 대국 결과 항(±10, 남은 수로 감쇠)이 들어 있어, 포지션만 보고는 예측할 수 없는 부분이 큽니다.
  - 처음 보는 게임에 대한 loss(`val_loss`)는 25\~30 근처에서 천천히 줄어드는 것이 정상입니다.
  - `train_loss`는 같은 데이터를 여러 번(창 4세대 × 에폭 수: FAST 기본 1에폭이면 약 4회, 3.0의 2에폭이면 약 8회) 보며 결과를 외운 정도를 포함합니다. LR이 크면 낮게, LR이 줄면 실제 수준 쪽으로 높게 나옵니다. 그래서 `train_loss`의 증가 자체는 기력 저하 신호가 아닙니다.
  - 진척 판단은 `val_loss`와 망끼리의 대국(`test match nnue:A nnue:B`)으로 합니다.
- **증강**: 색 반전은 하지 않습니다. 입력이 `[차례 관점, 상대 관점]`이라 색 반전한 포지션의 입력이 원래와 완전히 같기 때문입니다. 좌우 미러(`mirror_aug`, 기본 끔)는 캐슬링 권리가 없는 샘플에만 확률 0.5로 적용합니다.
- **옵티마이저**: AdamW (최고 lr 4e-4, β 0.9/0.999, wd 1e-5). 3.1에서 1e-3 → 4e-4: 로컬 FAST 780세대에서 학습률이 약 5e-4를 넘는 구간의 망은 best보다 −50 \~ −250 Elo로 약했고(최신 망 자기대국이라 약해진 망의 데이터로 다시 학습), best는 1e-4 \~ 4e-4 구간에서 나왔습니다.
  - 학습률 일정 `lr_schedule`: **`warmcos`(기본, 3.1)** = 주기 반복 warmup + cosine. 주기 `lr_cycle_gens`(600) 안의 위치 x(전환 세대부터 셈)가 `lr_warmup_gens`(120) 미만이면 `lr_min`에서 그 주기의 최고값까지 **반코사인으로 천천히** 올리고(출발과 도착이 완만해 내려가는 cosine과 꺾임 없이 이어짐), 그 뒤 주기 끝까지 cosine으로 `lr_min`(5e-5)까지 내립니다. 다음 주기는 다시 `lr_min` 근처에서 warmup부터 시작합니다(warm restart: 다듬어진 지점에서 학습률을 천천히 올려 로컬 미니마를 빠져나올 기회를 줌). 최고값은 주기마다 `lr_cycle_decay`(0.7)를 곱합니다(4e-4, 2.8e-4, 1.96e-4, …, 하한 `lr_min`).
    - 측정(로컬 FAST): warmup 5세대·주기 200은 재시작이 사실상 계단이라, 재시작 직후 게이트가 최고값 1e-3이면 약 −100 Elo, 5e-4여도 −25 \~ −90 Elo로 졌고 90세대 동안 회복하지 못했습니다. 세대가 아무리 많아도 학습률이 0에 머물지 않습니다(이전 기본 `step`은 GitHub 서버처럼 한 세대가 수 초면 1시간 만에 1e-6 아래로 떨어져 나머지 11시간 동안 학습이 멈췄습니다). 그 밖에 `step` = 세대 단위 스텝 감쇠 `lr · lr_decay^⌊gen / lr_decay_gens⌋` (기본 0.5, 20세대), `cosine` = `lr_min + (lr − lr_min)·(1 + cos(π·min(gen, T)/T))/2`, T = `lr_cosine_gens`(200), `lr_min` 5e-5. 코사인은 바닥이 있어 긴 학습 후반에도 학습률이 너무 작아지지 않습니다.
  - FT는 그 배치에서 활성화된 행만 갱신하는 희소 지연 Adam입니다.
  - 가중치는 `|w| ≤ 1.98`로 자릅니다(양자화 후 int16·int32 범위 보장).
- **결정성과 재현성**:
  - 모든 난수를 `(seed, gen, 번호)`에서 파생합니다: 게임 시드, 에폭 셔플, 미러 증강, 초기 가중치. 그래서 체크포인트에는 진행 위치만 있으면 됩니다.
  - 학습은 배치를 **고정 8조각**으로 나눠 조각별 기울기를 만들고 조각 순서대로 합칩니다. 결과가 쓰레드 수와 무관하게 비트 단위로 같습니다.
  - 같은 바이너리에서는 중단·재개(쓰레드 수 변경 포함) 결과가 중단 없는 실행과 비트 단위로 같습니다. 다른 기기로 옮기면 재개는 되지만 비트 일치는 보장하지 않습니다(컴파일러·FMA 차이).
- **log.csv 열**: `gen, games, samples, train_samples, train_loss, val_loss, val_mae_hce_cp(|망 − HCE|), white_w, draw, white_l, avg_plies, lr, gate, selfplay_s, train_s, gate_s`.
- **시작 망**: 기본 무작위 초기화. `from <net>`이면 양자화 망을 float로 되돌려 시작합니다.

- **자기대국 망**: 두 모드 모두 **최신 학습 가중치**입니다. 이전에는 best로 두었는데, 게이트 불합격이 이어지면 같은 망이 같은 분포의 데이터만 만들어 학습이 정체됐습니다(DEEP 400판 게이트에서 100세대 넘게 best 갱신 없음).
- **게이트 (두 모드 공통)**: `gate_every`(10, 3.1에서 2 → 10: 2세대마다면 DEEP 시간의 약 70%가 게이트였음) 세대마다 새 망(이번 세대 학습 가중치)과 `best.nnue`를 대국시켜 **best(검증된 망) 갱신에만** 씁니다. 새 실행의 첫 best는 시작 망(지정 망 또는 무작위 초기화)입니다. 한 번에 넘지 못한 작은 향상도 세대가 쌓이면 best와의 차이가 커져 다음 게이트에서 넘습니다.
  - 탐색 제한: **그 모드의 자기대국과 같습니다**. FAST는 깊이 1 + QS(`fast_qsearch`), 노드 상한 `fast_max_nodes`. DEEP은 `deep_depth`·`deep_nodes`. 학습과 같은 조건에서 비교하고, FAST 게이트는 800판이 수 초 안팎이라 학습 속도에 거의 영향이 없습니다.
  - 그 밖의 조건: 쓰레드 1, 랜덤 선택·ε-무작위 수 끔(결정적), 게임마다 TT 초기화, 조기 판정(`adjudicate`, §6.4 규칙).
  - 시작 포지션: 쌍마다 Chess960 배치 + 무작위 8수, 색을 바꿔 두 판. 쌍 p의 오프닝은 `(seed, gen, p)`로 정해져 재개해도 같습니다.
  - SPRT(`gate_elo0` 0, `gate_elo1` 15, α = β = 0.05), 최대 `gate_max_games` 800판(두 모드 같음). 판정까지 대략 +50 Elo ≈ 450판, +40 ≈ 590판, +30 ≈ 850판이라 대략 +35 이상의 향상이면 합격합니다. 이전 (0, 10)·400판은 +50 미만을 거의 판정하지 못했습니다.
  - **H1일 때만 합격**입니다. H0이거나 최대 게임까지 미판정이면 불합격입니다(섣부른 교체 방지).
  - 불합격이어도 학습 가중치는 되돌리지 않고 이어서 학습하며, 다음 게이트에서 다시 도전합니다.
  - 쌍을 번호 순서대로 확정하고 판정하므로 결과가 쓰레드 수와 무관하고, 게이트 도중에도 중단·재개할 수 있습니다.

### 6.2 시작 포지션 (`random_pos.h`)
- `random_start_fen`: `start_mix`(기본 0.3) 확률로 **Chess960 배치(960개 중 하나, 518번 = 표준) + 무작위 8수**, 나머지는 **무작위 합법 포지션**입니다. 캐슬링·앙파상·프로모션이 있는 포지션과 기물이 흩어진 포지션을 고루 얻기 위한 구성입니다.
- **무작위 합법 포지션 생성**
  1. 쪽별 기물 구성: `material_profile`
     - `uniform`: 쪽별 폰 0\~8, N·B·R 0\~2, Q 0\~1 독립 추첨
     - `game_like`(기본): 진행도 t \~ U(0,1)를 두 쪽이 공유하고, 표준 기물을 확률 `1 − 0.9t`(폰 `1 − 0.7t`)로 남김
     - `balanced`: `game_like` 중 재료 차 ≤ `max_material_diff`(기본 300cp)
     - 프로모션 기물: 쪽별 확률 `promo_prob`(0.05)로 추가
  2. 배치: 킹 1개씩(인접 금지), 폰은 2\~7랭크, 나머지는 빈 칸에 무작위.
  3. 차례 무작위. 캐슬링 권리는 킹과 룩이 제자리일 때만 확률 `castling_prob`로, 앙파상 없음, 50수 카운터 0.
  - 거부(다시 생성): 차례가 아닌 쪽 킹이 체크, checkers 3개 이상이나 불가능한 더블 체크, 합법수 없음, 기물 불충분, (`balanced`) 재료 차 초과. 포지션을 고를 때 HCE는 쓰지 않습니다.
- 검증: `test random-pos N`.

### 6.3 모드 A — FAST (깊이 1, HCE가 섞인 정답)
- 목적: 빠르게 많은 게임을 두어 HCE의 판단을 NNUE로 옮기는 것(부트스트랩).
- 대국 엔진: NNUE, **깊이 1 + QS**(`fast_qsearch`), 노드 상한 `fast_max_nodes`(20,000, QS 폭주 방지), 쓰레드 1개, 게임 단위 병렬.
  - 자기대국 망은 최신 학습 가중치(§6.1)입니다. 첫 세대는 무작위 초기화 망입니다. 게임 품질은 낮지만 타깃의 HCE 항 덕분에 첫 학습부터 HCE 방향으로 수렴합니다.
- 탐험: 루트의 모든 수에 정확한 점수가 있으므로 `fast_random_margin`(30cp) 안에서 `fast_random_candidates`(4)개 중 랜덤 선택하고, ε-무작위 수(`fast_epsilon` 5%)를 더합니다.
- 게임 길이 상한 `max_plies`(300), 넘으면 무승부.
- 기록: **수를 둔 직후 포지션** s_t마다 하나(종료 포지션 포함). 모든 포지션을 기록합니다.
- **조용한 샘플 위주 학습** (`fast_quiet_only`): 체크 중이거나 정적 평가와 정지 탐색 결과가 크게 다른 포지션은 깊이 1 타깃(HCE 항 포함)이 그 포지션의 실제 가치와 어긋납니다. 망이 이런 "곧 잡힐 기물" 포지션을 외우느라 용량을 쓰지 않게 학습에서 뺍니다. **기본 켬**(SPRT H1, 두 시드).
  - 판정(기록 시): 체크 중이거나, **재료만 보는 정지 탐색**(캡처·퀸 프로모션 중 SEE ≥ 0만, 양쪽 negamax, 서 있기 = 0, 깊이 8)으로 차례 쪽이 얻는 재료 이득이 `quiet_margin`(60cp)보다 크면 시끄러운 샘플(`flags` 비트 7)입니다. 재료만 보므로 HCE 위치 항의 흔들림에는 반응하지 않습니다.
  - 거르기는 학습 때 합니다. 데이터는 모두 남으므로 설정만 바꿔 켜고 끌 수 있습니다. 검증 세트의 게임 번호는 거르기 전에 매겨 홀드아웃은 그대로입니다.
  - 측정: FAST 자기대국 샘플의 약 절반이 시끄러운 샘플이었습니다(무작위 시작 포지션·ε-무작위 수 때문).
- **타깃 (차례 기준, 단위 cp/100)**
```
R      = +10 (s_t의 차례인 쪽 승) / 0 (무) / −10 (패)
G_t    = γ^(plies_to_end) · R                    γ = 0.99
H_t    = hce(s_t) / 100
I_t    = (hce(s_t) − hce(s_{t−2})) / 100          개선 점수 (같은 쪽의 직전 포지션 대비)
T_t    = trap_trend(hce(s_t), hce(s_{t+2}), hce(s_{t+4})) / 100     함정 수 추세
target = w_res·G_t + w_hce·H_t + w_imp·I_t + w_trap·T_t
기본: w_res = 1.0, w_hce = 1.0, w_imp = 0.5, w_trap = 0 (끔)
```
  - s_t, s_{t−2}, s_{t+2}, s_{t+4}는 모두 차례가 같아 HCE를 그대로 빼고 비교합니다.
  - 같은 쪽의 직전 포지션이 없는 처음 두 샘플은 `hce_prev_own = hce(s_t)`(I_t = 0), 뒤로 4 ply가 없는 마지막 샘플들은 `trap = 0`입니다.
  - **함정 수 추세** `trap_trend(h0, h2, h4)`: 의도는 얕은 탐색이 놓치는 "내 평가가 나빴다가 좋아지는(상대 평가는 좋았다가 나빠지는)" 수순을 정답에 반영하는 것입니다.
    ```
    h2 < h0 이고 h4 > h2 (내려갔다 오름):  +min(h0 − h2, h4 − h2)   → 함정을 판 쪽 가점
    h2 > h0 이고 h4 < h2 (올랐다 내려감):  −min(h2 − h0, h2 − h4)   → 함정에 걸린 쪽 감점
    그 밖: 0,   ±300cp 로 자름
    ```
    상대 차례 샘플은 자기 관점의 HCE로 따로 계산되므로, 한쪽의 가점 수순은 다른 쪽에서는 감점 수순으로 나타납니다. 자기대국이 끝난 뒤 게임 전체의 HCE로 계산해 샘플의 `trap`에 기록합니다.
- 기본값: `games_per_gen=500`, `epochs=1`(3.0은 2, 새 FAST 실행에 적용), `window_gens=4`, `batch=512`. DEEP은 `epochs=2`입니다.
- **FAST 종료 → DEEP 자동 전환** (`fast_patience`, 기본 10, 0 = 끔): FAST로 최소 `fast_min_gens`(600, 학습률 주기 한 번)세대를 학습했고 게이트가 연속으로 `fast_patience`번 불합격하면(게이트 10세대마다 → 약 100세대 동안 best 정체) FAST가 수렴했다고 보고, 다음 세대 시작에서 같은 실행을 DEEP으로 바꿉니다. 최소 세대 조건은 학습률이 높은 구간의 흔들림으로 섣불리 끝나는 것을 막고, 학습률이 내려가며 다듬어지는 주기 후반까지 거치게 합니다. FAST는 처음부터 탐색으로 배우면 느리니 **기본기만 알려주는 단계**라 주기 한 번 넘게 끌지 않습니다.
  - 학습 가중치는 FAST best에서 시작하고 Adam 상태는 0으로 둡니다. best는 그대로(DEEP 첫 게이트의 상대).
  - 학습률 스케줄과 HCE 비중 감쇠(`anneal_gens`)는 전환 세대부터 다시 셉니다. 데이터 창도 전환 세대부터(FAST 데이터는 쓰지 않음).
  - `config.cfg`는 `mode = deep`으로 바뀌고, FAST 기본값인 `epochs=1`은 DEEP 기본값 2로 바뀝니다(사용자가 바꾼 값은 그대로).
  - 체크포인트 v6에 연속 불합격 수와 전환 세대를 기록합니다(v5도 읽음). `log.csv` 마지막 열 `mode`로 전환 세대를 볼 수 있습니다.

### 6.4 모드 B — DEEP (얕은 탐색, HCE 비중 선택)
- 목적: 탐색 점수와 대국 결과로 HCE 수준을 넘어서는 것.
- 시작 망: 모드 A의 `best.nnue` 또는 지정한 망(`from`).
- 대국 엔진: NNUE 고정 망(best.nnue, 게이트는 §6.1), `deep_depth`(6) 또는 `deep_nodes`(8000) 중 먼저 닿는 쪽에서 멈춤, 쓰레드 1개, 게임 단위 병렬.
  - 루트 랜덤 선택 `deep_random_margin`(15cp)을 게임 ply(FEN 기준) `deep_random_until_ply`(16) 전까지.
- 조기 판정(`adjudicate`, 기본 켬, **양쪽 수 기준**): 매 수 그 수를 둔 쪽의 루트 점수를 백 기준으로 바꿔 셉니다.
  - 승패: 최근 10 ply(양쪽 각각 5수)가 모두 같은 부호로 `|score| > 1500`
  - 무승부: ply 80 이후, 최근 20 ply(양쪽 각각 10수)가 모두 `|score| < 10`
- 기록: 탐색한 포지션(수를 두기 전)마다 하나. `search_score`는 루트 점수입니다.
  - 필터(기본 켬): 체크 중 포지션과 최선수가 캡처인 포지션(전술적으로 불안정)은 기록하지 않습니다. 게임은 그대로 진행합니다.
  - HCE는 `record_hce = true`이거나 `h0 > 0`일 때만 계산·기록합니다(자기대국 속도).
- **타깃 (차례 기준, cp/100)**
```
S_t    = clip(search_score, ±2000) / 100
G_t    = γ^(plies_to_end) · result · 4        결과를 ±4(=400cp)로 축소, γ = 0.995
H_t    = hce(s_t) / 100
target = (1 − λ − h)·S_t + λ·G_t + h·H_t      λ = 0.3
h: 기본 h0 = 0 (HCE 미사용). h0 > 0 이면 anneal_gens > 0 일 때 세대에 따라 h0 → h_min 선형 감소,
   anneal_gens = 0 이면 h0 고정
```
### 6.5 이어하기 (`checkpoint.h`, `train_loop.h`)
- **checkpoint.bin** (v5) 내용: 매직, 버전, 모드, 설정 해시, 세대 번호와 단계(selfplay/train/gate), 완료 게임 수, 데이터 파일별 확정 샘플 수, 학습 진행 위치(에폭·배치), float 가중치(망 타입 H 포함), Adam m/v(매개변수 수 포함)와 스텝, h 감쇠 상태, RNG 상태, best 망, 게이트 진행(W/D/L, LLR), 체크섬.
- **저장 시점**: 자기대국 게임 `ckpt_every_games`(50)개마다, 학습 배치 `ckpt_every_batches`(2000)개마다, 각 단계 종료 시, `stop` 입력 시.
- **원자적 저장**: 임시 파일에 쓰고 fsync한 뒤 기존 파일을 `.prev`로 바꾸고 이름을 바꿉니다. 로드할 때 체크섬이 틀리면 `.prev`를 씁니다.
- **데이터 일관성**: 데이터는 게임 단위로, 게임 번호 순서대로 덧붙입니다. 재개할 때 확정 샘플 수를 넘는 꼬리는 잘라냅니다. 중단 시 이어지지 않는 게임은 버리고 재개 때 같은 시드로 다시 둡니다.
- **정상 중단**: `stop` → 현재 게임이나 배치를 마치고 저장 후 종료. 강제 종료되면 마지막 체크포인트부터(최대 K게임 또는 N배치 손실).
- **이전 체크포인트**: 3.1 이전 버전(v1\~v4)은 읽지 않습니다. 새 버전에 맞춰 새로 학습합니다.
- **망 타입**: `hidden`은 새 실행에서만 정합니다. 재개할 때 설정과 체크포인트의 H가 다르면 알리고 체크포인트 값을 씁니다. `from <망>`으로 시작할 때도 망의 H와 설정이 같아야 합니다.
- 플랫폼 이동: `runs/<name>`을 통째로 복사하고 `train resume <name>`. `threads`, `workers`, `gens`는 결과에 영향이 없어 재개할 때 바꿀 수 있습니다.

### 6.6 원격 학습 (GitHub Actions, `tools/ci_train.sh`)
- **시작**(수동, workflow_dispatch): 실행 이름·모드·목표 세대(`max_gens`, 기본 3000)·H·`from_run`·추가 설정으로 `train new` 후 학습합니다. 시작한 실행을 "활성 실행"으로 기록합니다.
- **릴리스 준비** (`ci_train.sh prepare`): 학습 전에 릴리스 두 개를 한 번만 만들고, 같은 태그에 빈 릴리스가 여럿이면 지웁니다. 비교 워크플로는 병렬 작업보다 먼저 이 단계를 거쳐 중복 릴리스가 생기지 않습니다.
- **이어하기**: 같은 실행 이름으로 다시 수동 실행하면 상태를 내려받아 목표 세대까지 이어서 학습합니다. 예약 실행은 없습니다(3.2.1에서 제거: 활성 실행이 없을 때도 6시간마다 빌드만 하고 끝나던 작업). `ci_train.sh continue`(활성 실행 이어하기)는 손으로 쓸 때를 위해 남깁니다.
- **워크플로 한 번**: 빌드·`test unit nnue` 후 `hours`(1~12, 기본 12)를 최대 5시간씩 순차 작업으로 나눈다. 각 작업은 빌드 → 학습 → `stop`으로 정상 중단·저장 → 상태와 결과를 릴리스에 올림. 다음 작업은 지정한 실행의 상태를 복원하며, 상태가 없으면 실패하고 목표 세대에 도달하면 학습을 건너뛴다. 쓰레드·워커는 러너의 코어 수.
- **상태 저장**: 릴리스 `train-state`에 `state-<실행>.tar.gz`(체크포인트, 설정, 로그, 최근 `window_gens` 세대 데이터, 최근 3세대 망과 best)와 `active-run.txt`. 그보다 오래된 데이터와 세대 망은 지웁니다(학습에 쓰이지 않음).
- **결과**: 릴리스 `latest-net`에 `<실행>-best.nnue`, `<실행>-log.csv`, `dolus.nnue`. 작업 요약에 log.csv 마지막 줄을 적습니다.
- **학습 설정 비교** (`compare.yml`): 설정 A·B(`k=v k=v`, 비우면 기본)로 두 실행(`<이름>-a`, `<이름>-b`)을 러너 2대에서 동시에 FAST로 같은 시간(기본 12시간) 학습합니다(FAST가 끝나면 위 규칙으로 DEEP). 준비 작업에서 설정 키를 먼저 검사합니다. 작업당 6시간 제한 때문에 3단계(단계당 시간/3)로 나눠 단계 사이에 상태를 저장합니다. 끝나면 두 best를 수당 시간 고정(기본 100 ms, 2000판, 동시 = 코어 수)으로 대결해 Elo ± 95% 구간과 SPRT(0, 10) 참고 판정을 `<이름>-match.txt`로 올립니다. 시간 기준이라 계산 속도 차이(예: H256의 느린 NPS)가 결과에 들어갑니다. 활성 실행과 `dolus.nnue`는 건드리지 않습니다.
- **엔진 기법 SPRT** (`sprt.yml`): 학습 없이 엔진 대 엔진으로 탐색·평가 기법을 검사합니다. 엔진 표기는 `test match`와 같고 `NET`은 릴리스 `latest-net`의 망 파일입니다(예: `NET-rfp` 대 `NET`). 기본 SPRT(−5, 5), 수당 1500 ms. 러너 N대(기본 10, 최대 20)가 오프닝 시드를 달리해(`단계×1000 + 러너 번호`) `test match … stop_after <초>`로 단계 시간만큼 두고(`ci_train.sh sprt-part`), 단계가 끝나면 지금까지의 모든 러너 결과를 합쳐 `test sprt-calc`로 판정합니다(`sprt-combine`, 결과 `<이름>.txt`를 덮어씀). 최대 `hours`(1\~15)를 ceil(hours/5) 단계로 똑같이 나누고, 판정이 나면 다음 단계는 건너뜁니다. 판정은 단계 끝에만 하므로 단계 중간에 경계를 넘어도 그 단계는 끝까지 둡니다.

---

## 7. CLI

입출력은 `std::cin`/`std::cout`(줄 단위)입니다. 분석이나 학습처럼 오래 걸리는 작업 중에는 `util/input.h`의 입력 쓰레드가 `stop`, `status`를 받습니다. 대화형 탐색은 `stop` 한 줄로만 중단되고, 그 밖의 입력은 탐색이 끝난 뒤 실행됩니다.

### 7.1 메인 메뉴 (`dolus>`)
| 명령 | 기능 |
|---|---|
| `play` / `analyze` (`fen <FEN>`) | 대국 세션 / 분석 전용 세션 |
| `train …` | 학습(§7.5) |
| `test …` | 테스트(§8) |
| `bench [depth]` | 벤치마크 |
| `net [file]` | NNUE 망 불러오기 / 현재 망 보기 |
| `uci` | UCI 모드 |
| `set <key> <value>` / `show` / `save` | 설정(§7.4) |
| `help`, `quit` | |

### 7.2 대국/분석 세션 (`play>`)
| 명령 | 기능 |
|---|---|
| `e2e4`, `e7e8q`, `Nf3`, `O-O` | 수 입력 (UCI 좌표 또는 SAN) |
| `new [w|b|both|none] [fen <FEN> | random]` | 새 대국, 엔진 담당 색 (random = 학습 분포 시작 포지션) |
| `go` / `hint` | 엔진이 대신 두기 / 최선수 제안만 |
| `swap`, `undo [n]`, `redo [n]`, `flip`, `resign` | 색 교체, 무르기, 다시 두기, 보드 돌리기, 기권 |
| `analysis on|off` | 분석만 모드 (엔진은 두지 않고 매 수 평가) |
| `analyze [time|depth|nodes <값>]` / `stop` | 분석 (값 없으면 `stop`까지) |
| `limit time|nodes|depth|clock <분> <초>|off|show` | 엔진 제한 |
| `threads`, `hash`, `evalmode nnue|hce|hybrid [w]`, `net <file>` | 엔진 옵션 |
| `random <cp> [until] [K] [uniform|weighted] [T]` | 근사 최선수 랜덤 선택 |
| `stats [live on|off]` | 마지막 탐색 통계 / 실시간 반복 정보 |
| `history` | 엔진이 둔 수별 평가치 이력 |
| `eval` | HCE 카테고리 분해 + 교환 성향 + 현재 모드 평가 + NNUE 단독 |
| `board`, `moves`, `fen`, `pgn [file]`, `movelist`, `clearhash`, `save`, `quit` | |

- **평가치 표시 관점**: 점수는 둔 쪽(그 탐색의 차례) 입장이고 `(백 입장)`/`(흑 입장)`을 붙입니다. 적용 위치는 실시간 반복 정보, 엔진 수 결과 줄과 평가 막대, `stats`의 반복별 점수, `history`, `eval`의 합계입니다. `eval`의 카테고리 표는 백·흑을 따로 보여 주고, HCE 합계 옆에는 백 기준 값도 함께 적습니다.
- **평가 막대**: `[#####.....]` 20칸, 넘긴 관점에서 ±5폰에서 포화합니다.
- **종료 시 수순**: 대국이 끝나면(체크메이트, 스테일메이트, 50수, 기물 불충분, 3회 동형, 기권, 시간 초과) 사유와 번호 붙은 SAN 수순(결과 포함)을 한 번 출력합니다. 시작이 표준이 아니면 시작 FEN도 출력합니다.
- 수당 고정 시간은 그 시간을 끝까지 쓰고, 다음 반복 시작 여부의 soft 판단은 시계를 쓸 때만 적용합니다.

### 7.3 UCI
- 진입: 메뉴에서 `uci`, `./dolus3 uci`, 또는 표준 입력이 터미널이 아닐 때(GUI 실행) 배너·프롬프트 없이 바로 대기합니다.
- `id name Dolus 3.1`, 옵션:
  - `Hash`(1\~4096MB), `Threads`(1\~256), `EvalFile`, `EvalMode`(nnue/hce/hybrid), `HceWeight`(0\~100%)
  - `RandomMargin`, `RandomPlies`, `KeepTT`, `ClearHash`(button), `Move Overhead`(ms, 기본 20)
  - `UCI_Chess960`: 켜면 캐슬 수를 "킹 → 자기 룩 칸"으로 내보냅니다. 입력은 두 표기를 모두 받습니다.
  - 초깃값은 `dolus.cfg`에서 읽고, `setoption`은 그 세션에만 적용합니다(저장하지 않음).
- 명령: `isready`, `ucinewgame`, `position startpos|fen … moves …`, `go`(wtime/btime/winc/binc/movestogo/depth/nodes/movetime/infinite), `stop`, `quit`, 디버그 `d`. `ponder`·`searchmoves`는 무시하고 일반 탐색합니다.
- 탐색은 별도 쓰레드에서 돌고, 탐색 중에도 `isready`, `stop`, `quit`에 응답합니다. 제한 없는 `go`와 `go infinite`는 `stop`까지 탐색하고, 탐색이 먼저 끝나도 `stop` 전에는 `bestmove`를 보내지 않습니다.
- `info depth seldepth score cp|mate [lowerbound|upperbound] nodes nps hashfull time pv` (차례 기준). `bestmove`에 PV 둘째 수를 `ponder`로 붙입니다.
- 망이 없으면 `info string`으로 알리고 HCE로 탐색합니다.
- 종료: 입력 쓰레드가 stdin을 잡은 채 일반 종료하면 stdio 정리에서 멈출 수 있어, 출력을 비운 뒤 `_Exit`로 끝냅니다.

### 7.4 설정 (`dolus.cfg`, `set <키> <값>`)
| 키 | 기본 | 의미 |
|---|---|---|
| `eval_mode` | nnue | nnue / hce / hybrid |
| `hce_weight` | 0.3 | hybrid의 HCE 비중 |
| `threads` | 코어 수/2 | Lazy SMP |
| `hash_mb`, `keep_tt` | 32, true | TT 크기, 대국 간 유지 |
| `net_path` | nets/dolus.nnue | 시작 시 불러올 망 |
| `limit_time_ms`, `limit_nodes`, `limit_depth` | 3000, 0, 0 | 대국 기본 제한 |
| `clock_min`, `clock_inc_sec` | 0, 0 | 시계 대국 (0 = 끔) |
| `live_stats` | true | 실시간 반복 정보 |
| `random_margin`, `random_until_ply`, `random_candidates`, `random_mode`, `random_temp` | 0, 0, 4, uniform, 1 | 근사 최선수 랜덤 선택 |
| `prune_rfp`, `prune_lmp`, `prune_futility` | true | 가지치기 (§4.2) |
| `prune_iir`, `prune_see` | true (3.1) | 가지치기 (§4.2) |
| `hce_exchange` | true (3.3) | HCE 교환 성향, 대국 성향 (§5.1.4) |

### 7.5 학습 명령 (`train …`)
| 명령 | 기능 |
|---|---|
| `train new <name> fast|deep [from <net>]` | 실행 폴더와 기본 설정 생성 |
| `train config <name> [key value]` | 설정 보기/수정 |
| `train start|resume <name> [threads n] [workers n] [gens n]` | 시작 (체크포인트가 있으면 이어서) |
| (실행 중) `stop` / `status` | 정상 중단 / 진행 상황 |
| `train status <name>` | 세대, 게임 수, 샘플 수, 최근 loss, 게이트 결과 |
| `train export <name> <file>` | 망 내보내기 |
| `train list` | 실행 목록 |

---

## 8. 테스트 체계 (`test …`)

| 명령 | 내용 | 통과 기준 |
|---|---|---|
| `test perft <d>` / `test divide <d>` | 현재 포지션 perft | — |
| `test perft-suite [file]` | `data/perft_suite.epd`, Chess960 `data/perft960.epd`(96개) | 모든 노드 수 일치 |
| `test unit [group]` | 단위 테스트 | 전부 PASS |
| `test random-pos <n> [프로필] [seed]` | 무작위 포지션 검증 | 0 실패 |
| `test bench [깊이]` | `data/bench.epd` 12개, 깊이 9, HCE, 포지션마다 TT·히스토리 초기화 | 노드 서명 = `BenchSignature` |
| `test bench-nnue [깊이]` | 같은 벤치를 NNUE로 (고정 시드 시험 망) | 노드 서명 = `NnueBenchSignature` |
| `test nnue-gen <file> [seed]` | 무작위 시험 망 파일 생성 | — |
| `test match <A> <B> [games N] [time ms] [nodes N] [conc N] [sprt elo0 elo1] [960 on] [adj on] [seed N] [stop_after 초]` | 엔진 대국 + SPRT. A, B = 프리셋(`v1`, `v2`, `v3`, `v4`, `hce_m4`) 또는 `nnue:<망>.nnue`, 뒤에 `+기법`/`-기법` | 무작위 8수 오프닝(960이면 Chess960 배치에서)을 색 바꿔 2판, 삼항 근사 LLR |
| `test sprt-calc <W> <D> <L> <elo0> <elo1>` | 승·무·패 합계로 Elo ± 95% 구간과 SPRT 판정 | 여러 러너로 나눠 둔 결과를 합칠 때. 마지막 줄 `decision=1/0/-1` |
| `test uci` | UCI 시나리오 11개 | 기대 출력 일치 |
| `test all` | perft 스위트 + perft960(깊이 4) + random-pos 2000 + unit + 벤치 서명 2종 + UCI | 전부 통과 |

- 벤치 서명(깊이 9): HCE 234,064, NNUE 187,998 (3.1, iir·see 켬). 탐색·평가의 기본 동작을 바꾸면 서명을 갱신합니다. 기본 끔 스위치는 서명에 영향이 없어야 합니다.
- **단위 테스트 그룹**

| 그룹 | 검사 내용 |
|---|---|
| `core` | FEN 왕복, do/undo 완전 복원, 증분 Zobrist == 재계산, `gives_check`, 합법성 검사 대 생성기, SEE |
| `movegen` | CAPTURES ∪ QUIETS == NON_EVASIONS, EVASIONS == LEGAL(체크 중), QUIET_CHECKS |
| `rules` | 50수, 기물 불충분, 3회 동형, 스테일메이트, 체크메이트 |
| `notation`, `game` | SAN 왕복·모호성, PGN, 무르기/다시두기, 수순 |
| `eval` | HCE 색 대칭, 교환 성향(대칭, 교환할수록 가점, 스위치), 분해 합, 폰 캐시, 상식 검사, 망 없음 거부 |
| `nnue` | CRC·LE·원자적 저장, 특징 인덱스, 증분 == 재계산, 루트 캐시, 색 대칭, 정수 ≈ float, 파일 거부, 탐색 연동 |
| `search` | 메이트 탐지, 제한 준수, 수순 재생, MovePicker, 히스토리, SPRT 방향, 기법 스위치 프리셋 |
| `smp` | 다중 쓰레드 탐색, 랜덤 선택 |
| `train` | 무작위 포지션, 샘플 왕복, 게임 경계, 역전파 == 수치 미분, FAST 타깃(함정 수 추세 포함)·쓰레드 수 무관, 체크포인트, 자기대국 재현성·정합, 조기 판정, 모드 A/B 중단→재개 비트 일치 |
| `perft` | 스위트 깊이 3 |

- **개발 규칙**: 탐색이나 평가를 바꾸면 `test all`을 실행합니다. 기력에 영향을 주는 기능은 스위치를 두고 `test match … sprt 0 10`으로 비교해, **H1(통과)일 때만 기본으로 켭니다**. 미판정은 불합격으로 봅니다. 기본 조건은 HCE, 수당 20ms, 동시 4판, 조기 판정 켬, 최대 800판입니다.

---

## 9. 빌드와 환경

- C++17, `-O3 -pthread -DNDEBUG`. 디버그는 `make debug`(`-O1 -g -fsanitize=address,undefined`), 문법 검사는 `make check`.
- SIMD: `__ARM_NEON`이면 NEON, `__AVX2__`이면 AVX2, 그 외 스칼라. 세 경로 모두 같은 벤치 서명이어야 합니다.
- **Cxxdroid**: `src/main.cpp`를 열고 플래그 `-O3 -std=c++17 -pthread`로 실행합니다.
- **Linux/Colab**: `make` → `./dolus3`.
- 헬퍼 쓰레드 스택은 플랫폼 기본값(안드로이드 약 1MB)을 씁니다. 탐색 1 ply당 약 3KB × 128이라 충분합니다.

---

## 10. 앞으로 개발할 사항

### 10.1 정밀 검사 후보 (GitHub Actions)
켜지 않은 기능과, 켜져 있지만 근거가 짧은 학습·HCE·옛 탐색에서 나온 기능입니다. 탐색·평가는 `sprt`(학습 없음, 수당 1500 ms, 러너 여러 대로 최대 15시간), 학습 설정은 `compare`(설정별 학습 시간 + 대결, 반나절 이상)로 검사합니다. 망은 cmp3 H256 best처럼 오래 학습한 망을 씁니다.

| 분류 | 기능 (현재) | 근거·의문 | 방법 (A 대 B) |
|---|---|---|---|
| 탐색, 켬 | `lmr` | **검사 끝: 켜 둠.** sprt1(cmp3 H256 best, 수당 100 ms): `NET-lmr` 대 `NET` +74 =82 −143, −81.6 ± 34.2 Elo, H0 | — |
| 탐색, 켬 | `nmp`, `asp`, `history`, `checkext` | M3\~M5에서 HCE로 함께 넣고 하나씩 따로 잰 적 없음 | `sprt`: `NET-nmp` 대 `NET` 등, SPRT(−5, 5) |
| 탐색, 켬 | `rfp` | **검사 끝: 켜 둠.** `NET-rfp` 대 `NET` (수당 1500 ms) +1114 =1267 −1505 (3886판), −35.1 ± 9.0 Elo, H0 | — |
| 탐색, 켬 | `lmp` | **검사 끝: 켜 둠.** sprt3: `NET-lmp` 대 `NET` +923 =1247 −1682 (3852판), −69.4 ± 9.1 Elo, H0 | — |
| 탐색, 켬 | `futility` | **검사 끝: 켜 둠.** sprt4: `NET-futility` 대 `NET` +1154 =1284 −1352 (3790판), −18.2 ± 9.0 Elo, H0 | — |
| 탐색, 켬 | `iir` | **검사 끝: 켜 둠.** sprt5(수당 1500 ms): `NET-iir` 대 `NET` +1211 =1276 −1363 (3850판), −13.7 ± 9.0 Elo, H0 | — |
| 탐색, 켬 | `see` | **검사 끝: 켜 둠.** `NET-see` 대 `NET` (수당 1500 ms) +1195 =1307 −1316 (3818판), −11.0 ± 8.9 Elo, H0 | — |
| HCE, **켬 (3.3)** | `exch` (교환 성향) | **검사 끝: 켬.** sprt2(HCE, 수당 1500 ms): `v4+exch` 대 `v4` +2614 =2476 −2492 (7582판), +5.6 ± 6.4 Elo, H1. 이득은 작음(95% 구간 −0.8 \~ +12.0) | — |
| 학습, 끔 | `w_trap` (함정 수 추세 정답) | 60세대에서 −5 미판정 | `compare`: B = `w_trap=0.5` |
| 학습, 끔 | `mirror_aug` (좌우 반전) | 측정 없음 | `compare`: B = `mirror_aug=1` |
| 학습, 끔 | `h0`·`anneal_gens` (DEEP 정답의 HCE 비중) | 측정 없음 | `compare`: B = `h0=0.2 anneal_gens=600` |
| 학습, 끔 | `loss=huber` / `sigmoid` | sigmoid는 같은 학습률에서 H0 | `compare`: B = `loss=huber` |
| 학습, 켬 | `fast_quiet_only` | 짧은 학습 SPRT H1 | `compare`: B = `fast_quiet_only=0` |
| 학습, 켬 | `filter_check`, `filter_capture`, `adjudicate` | 측정 없음 | `compare`: B = `filter_capture=0` 등 |
| 학습 값 | DEEP `epochs` 2, `window_gens` 4, `lambda` 0.3, `deep_depth` 6·`deep_nodes` 8000, `games_per_gen` 500 | 원안 값 그대로 | `compare`: 한 값씩 |
| 학습 값 | DEEP 최고 학습률 | DEEP 1\~3번째 주기에서 망이 best보다 약함 | `compare`: B = `lr=0.0002` (DEEP 단계에도 적용됨) |

### 10.2 그 밖

| 항목 | 내용 | 비고 |
|---|---|---|
| 기기 검증 | 휴대폰에서 `test all`(특히 NEON int32/int64 경로 일치), `std::thread` 동작, 실제 GUI 앱 연결 | NEON은 교차 컴파일만 확인됨 |
| 수지상 가지 (다시 시도) | 출력 뉴런에 비선형 가지를 붙여 본체가 틀린 만큼(잔차)을 배우게 해 작은 망으로 큰 망만큼 강하게 하려는 구조. 3.1 구현은 가지마다 2H 내적이라 H128+가지 8이 H256보다 느려 시간 기준에서 불리했고(대 H256 −8.5 미판정, 대 H128 H0) 코드를 지웠습니다. 다시 할 때는 SCReLU 값을 한 번만 계산해 가지들을 행렬곱으로 묶고(int8), 가지 입력을 은닉 일부로 줄이는 식으로 비용을 먼저 낮춥니다 | 3.1에서 삭제 |
| 망 깊이 | FT 뒤에 작은 은닉층(예: 2H→16→32→1, int8 행렬곱)을 두는 구조 | 표현력은 늘지만 평가마다 행렬곱이 들고 학습 데이터가 더 필요. 시간 기준 SPRT로 판단 |
| 출력 버킷 | 기물 수로 출력층 가중치 세트를 고르는 구조 | 3.1 60세대에서 H0으로 삭제. 긴 학습에서 다시 볼 수 있음 |
| 학습률 일정 | 코사인(H0)·스텝 외에 더 긴 학습에서 바닥 학습률 비교 | 140세대 스텝 감쇠는 1.6e-5까지 내려감 |
| 시그모이드 손실 | 출력 스케일·학습률을 맞춘 뒤 재측정 | 같은 학습률에서는 기울기가 작아 H0 |
| Texel 튜닝 | HCE 가중치 자동 조정 (`nets/hce.cfg`) | 교환 성향 계수 포함 |
| NNUE 확장 | 킹 버킷(HalfKA) | 파일 버전 필드로 구분 |
| 시간 관리 | 최선수 안정성·점수 변화에 따른 soft 시간 조정 | |
| 검색 기능 | UCI `searchmoves`, `ponder` 지원 | 지금은 무시 |
