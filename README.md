# Dolus 3

모바일(Cxxdroid)에서 빌드·대국·학습이 가능한 UCI 체스 엔진입니다.
NNUE와 수작업 평가(HCE)를 함께 쓰고, 탐색은 Lazy SMP를 사용합니다.

- 기획서: [docs/DESIGN.md](docs/DESIGN.md)
- 변경 기록: [docs/CHANGELOG.md](docs/CHANGELOG.md)
- 현재 버전: **3.2.0** (메이저.일반.마이너, `src/util/version.h` 한 곳에서 정함)
  - 탐색: PVS·Aspiration·NMP(검증)·LMR·히스토리·단계식 수 정렬·체크 연장, 가지치기(RFP·LMP·Futility·IIR·SEE), Lazy SMP, 근사 최선수 랜덤 선택
  - 평가: NNUE(증분·지연 갱신, 양자화 int16, AVX2/NEON, 망 타입 H256(기본)·H128 선택), HCE(9개 카테고리, 교환 성향 기본 켬), hybrid
  - 학습(FAST): 조용한 샘플 위주 학습, 에폭 1, warmup + cosine 주기 학습률
  - 학습: 모드 A(FAST, 깊이 1 + HCE 정답), 모드 B(DEEP, 얕은 탐색), 두 모드 모두 게이트 SPRT(자기대국과 같은 탐색 제한)로 best 교체, 중단·재개 비트 일치, Chess960 시작 배치
  - 대국: 대화형 CLI(평가치는 둔 쪽 입장으로 표시), UCI(UCI_Chess960), 종료 시 수순 출력
- 평가값은 엔진 내부에서 차례 기준이고, 대국 화면에는 둔 쪽 입장(`(백 입장)`/`(흑 입장)`)으로 표시합니다.

## 실행
```
./dolus3                          # 대화형. NNUE 망이 생길 때까지 먼저 `set eval_mode hce`, `save`
                                  #   → play / analyze / analyze fen <FEN>
                                  #   세션 안: help, e4/Nf3/e2e4, go, hint, undo, flip, resign,
                                  #            limit time 3000, eval, stats, pgn, stop(분석 중단)
./dolus3 review 기보.pgn          # 기보 평가: 모든 포지션을 깊이 20으로 평가, 수마다 기호(?? ? ?! !? !! ! >)
                                  #   → 기보.review.json(웹 화면용), 기보.review.pgn. 옵션 depth N threads N net 파일 out 이름
                                  #   기준: docs/REVIEW.md
./dolus3 test all                 # perft 스위트(표준·Chess960) + 단위 테스트 + 벤치 서명 (HCE·NNUE)
./dolus3 bench                    # 벤치 (깊이 9, 노드 서명·NPS)
./dolus3 test bench-nnue          # NNUE 경로 벤치 (무작위 시험 망)
./dolus3 test nnue-gen nets/test.nnue   # 무작위 시험 망 파일 생성 → 대화형에서 `net nets/test.nnue`
./dolus3 train new a1 fast        # 학습 실행 만들기 (runs/a1/config.cfg)
./dolus3 train config a1 games_per_gen 500
./dolus3 train config a1 hidden 128   # 망 타입 H128 (기본 256, 학습 시작 전에만)
./dolus3 train start a1 threads 4 # 학습 (실행 중 stop / status). 다시 start/resume 하면 이어서
                                  #   loss 읽는 법은 기획서 §6.1 (train_loss 증가는 기력 저하 신호가 아님)
./dolus3 train status a1          # 진행 상황, log.csv 마지막 행
./dolus3 train new b1 deep from runs/a1/nets/best.nnue   # 모드 B: 모드 A 망에서 시작
./dolus3 train start b1 threads 4 # 자기대국(최신 망) → 학습 → (10세대마다) 게이트, 합격한 망만 runs/b1/nets/best.nnue
./dolus3 test match nnue:runs/b1/nets/best.nnue nnue:runs/a1/nets/best.nnue games 400 nodes 5000 conc 4 960 on sprt 0 10
./dolus3 test match v2 v1 games 400 time 50 conc 4 sprt 0 10   # 탐색 v2 대 v1 SPRT
./dolus3 uci                      # UCI 모드 (GUI 엔진 등록 시 실행 파일만 지정하면 자동으로 UCI 로 동작)
./dolus3 test uci                 # UCI 자기 시험
./dolus3 test match v4-see v4 games 800 time 20 conc 4 adj on sprt 0 10  # 기법 SPRT (+/-rfp, iir, see, exch …)
./dolus3 test perft 5             # 시작 포지션 perft
./dolus3 test divide 3 <FEN>      # 수별 perft
./dolus3                          # 대화형: help, test ..., quit
```

## GUI 연결 (UCI)
- Cute Chess, Arena, 모바일 체스 GUI 등에 실행 파일(`dolus3`)을 UCI 엔진으로 등록합니다. 별도 인자는 필요 없습니다(표준 입력이 터미널이 아니면 배너 없이 시작하고 `uci`에 응답).
- 망: GUI 옵션 `EvalFile`에 `.nnue` 경로를 지정합니다(기본값은 `dolus.cfg`의 `net_path`). 망이 없으면 `info string` 경고 후 HCE로 둡니다.
- Chess960은 GUI가 `UCI_Chess960`을 켜면 캐슬을 "킹 → 룩 칸"으로 주고받습니다.

## 원격 학습 (GitHub Actions)
- 저장소를 공개로 바꾸면(Settings → General → Change visibility) Actions를 무료로 씁니다.
- 시작: Actions → `train` → Run workflow. 입력은 실행 이름, 모드(fast/deep), 목표 세대, 망 타입(128/256), 이어받을 실행(`from_run`, 그 실행의 best로 시작), 추가 설정(`키=값 …`).
- `hours`(1~12, 기본 12)만큼 학습합니다. 최대 5시간씩 순차 작업으로 나누고 각 작업은 `stop`으로 저장한 뒤 같은 실행의 상태를 이어받습니다(12시간이면 5+5+2시간). 목표 세대에 도달하면 남은 학습을 건너뜁니다. 빌드·저장 시간은 별도입니다. 예약 실행은 없으니, 더 학습하려면 같은 실행 이름으로 다시 Run workflow 하세요.
- 결과: Releases의 `latest-net`에 `<실행>-best.nnue`, `<실행>-log.csv`, `dolus.nnue`(가장 최근 best)가 올라갑니다. 이어하기 상태는 `train-state` 릴리스에 둡니다.
- FAST는 기본기를 알려주는 단계로, 최소 600세대(학습률 주기 한 번) 학습 뒤 게이트가 10번 연속 불합격하면(약 100세대 동안 best 정체) 같은 실행에서 DEEP으로 자동 전환합니다(`fast_min_gens`, `fast_patience`, 0 = 끔).
- 학습률은 600세대 주기로 반복합니다: 120세대 동안 5e-5에서 최고값까지 반코사인으로 천천히 올리고, 남은 480세대 동안 cosine으로 5e-5까지 내립니다. 최고값은 4e-4에서 시작해 주기마다 × 0.7(4e-4, 2.8e-4, …)입니다(`lr_schedule=warmcos`, `lr_cycle_gens`, `lr_warmup_gens`, `lr_cycle_decay`). 목표 세대 기본은 3000입니다.
- **학습 설정 비교** (학습 기능 정밀 검사): Actions → `compare` → Run workflow. 설정 A·B(`키=값 …`, 비우면 기본)로 두 실행을 동시에 각 `hours`시간 학습한 뒤 두 best를 수당 100 ms로 2000판 대결합니다.
  - 예: A 비움, B = `w_trap=0.5` / 망 타입 비교는 A = `hidden=128`, B = `hidden=256`
  - 결과: 실행 요약과 `latest-net`의 `<이름>-match.txt`(Elo ± 95% 구간, A = 설정 A). 망은 `<이름>-a-best.nnue`, `<이름>-b-best.nnue`.
- **엔진 기법 SPRT** (탐색·평가 기능 정밀 검사, 학습 없음): Actions → `sprt` → Run workflow.
  - 엔진 A·B: `NET`(= `net` 입력의 망, 릴리스 `latest-net`의 파일) 또는 HCE 프리셋 `v4` 등, 뒤에 `+기법`/`-기법`(asp, nmp, lmr, history, checkext, rfp, iir, lmp, futility, see, exch)
  - 예: A = `NET-rfp`, B = `NET` → RFP를 끄면 나빠지는지(H0 = 끈 쪽이 강하지 않음 → 켜 둠). 기본 SPRT(−5, 5), 수당 1500 ms.
  - 러너 `runners`대(기본 10, 최대 20)가 동시에 두고(러너마다 오프닝 시드가 다름), 최대 `hours`시간(기본 15)을 5시간 이하 단계로 나눠 단계마다 결과를 합쳐 판정합니다. 판정이 나면 다음 단계는 건너뜁니다.
  - 결과는 실행 요약(단계마다)과 `latest-net`의 `<이름>.txt`(누적 합계, 러너별 기록)
  - 손으로 합치기: `./dolus3 test sprt-calc <승> <무> <패> -5 5`
  - 검사 후보 목록: [기획서 §10.1](docs/DESIGN.md)
- 스크립트: `tools/ci_train.sh`, 워크플로: `.github/workflows/train.yml`, `compare.yml`, `sprt.yml`.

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
