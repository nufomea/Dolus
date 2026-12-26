# Dolus 3 추정 레이팅 (Stockfish 16 상대)

**결론: 수당 1초, 쓰레드 1개에서 Dolus 3.3.0(`cmp3-h256` 망)의 추정 레이팅은 약 2850 ± 90 (95% 구간)입니다.**
Stockfish의 기력 제한(`UCI_Elo`) 단계를 기준점으로 삼아 112판을 둔 결과이고, 기준점이 수당 1초에 맞춰진 값이 아니라서 대략적인 위치로만 봅니다.

측정일: 2026-12-26.

## 1. 기준

| 항목 | 값 |
|---|---|
| Dolus | 3.3.0 (`main` a35d425), 망 `cmp3-h256.nnue` (400,936 바이트, sha256 앞 16자리 `e2bf01908138df2c`), 근사 최선수 랜덤 선택 끔 (`RandomMargin 0`) |
| Stockfish | 16 (Ubuntu 패키지 `16-1build1`, 일반용 SSE2 빌드), 기력 제한 `UCI_LimitStrength true` + `UCI_Elo` 단계별, 제한 없음 |
| 시간 | 둘 다 수당 1초 고정 (`st=1`) |
| 쓰레드·해시 | 둘 다 쓰레드 1개, 해시 64MB |
| 동시 대국 | 4판 (코어 4개에 엔진마다 쓰레드 1개) |
| 오프닝 | Stockfish 공식 오프닝 모음 `8moves_v3.pgn`에서 무작위로 고르고, 같은 오프닝을 흑백을 바꿔 두 번 둠 (엔진은 최선수만 두므로 같은 판이 반복되지 않게 함) |
| 대국 프로그램 | fastchess (c8c9f16), 오프닝 시드는 단계별로 1~4 |
| 기계 | Intel Xeon 2.1GHz 4코어 (AVX2·AVX-512 지원), 메모리 15GB, 클라우드 컨테이너 |

## 2. 결과
승-무-패는 Dolus 기준입니다. 모든 판이 정상 종료했고 시간패·이상 종료는 없었습니다.

| 상대 | 판 수 | 승-무-패 | 점수율 | 그 단계만으로 본 Dolus Elo |
|---|---|---|---|---|
| Stockfish `UCI_Elo` 2700 | 8 | 6-1-1 | 81% | 약 2955 |
| Stockfish `UCI_Elo` 3000 | 40 | 8-9-23 | 31% | 약 2863 (±81) |
| Stockfish `UCI_Elo` 3190 (최대) | 40 | 0-7-33 | 9% | 약 2783 (±168) |
| Stockfish 제한 없음 | 24 | 0-0-24 | 0% | 계산 불가 |

- 2700은 상대 수준을 고르려고 먼저 둔 시험 대국입니다.
- **추정 방법:** 기력 제한이 있는 세 단계(88판)의 점수를 Elo 기대 점수식으로 한꺼번에 맞추는 최대우도 추정입니다. 무승부는 0.5점으로 셌습니다. 그 결과가 2851 ± 90입니다.
- 제한 없는 Stockfish 상대 전패는 Dolus가 그보다 훨씬 약하다는 것만 알려 줍니다.

### 2.1 속도와 탐색 깊이
NPS는 대국과 따로, 같은 조건(쓰레드 1개, 수당 1초, `data/bench.epd`의 12개 포지션 평균)에서 쟀습니다.

| | NPS | 1초 안에 도달한 깊이 |
|---|---|---|
| Dolus | 약 284만 | 20.0 |
| Stockfish 16 | 약 79만 | 38.2 |

대국 중 평균 탐색 깊이 (오프닝 이후):

| 상대 | Dolus | Stockfish | 평균 반수 |
|---|---|---|---|
| `UCI_Elo` 2700 | 19.2 | 32.5 | 103 |
| `UCI_Elo` 3000 | 22.7 | 33.5 | 197 |
| `UCI_Elo` 3190 | 21.4 | 36.7 | 154 |
| 제한 없음 | 19.1 | 38.7 | 117 |

- Dolus는 초당 노드를 약 3.6배 많이 보지만, Stockfish는 가지치기가 훨씬 강해 같은 시간에 15~18수 더 깊이 봅니다.
- Stockfish는 기력을 제한해도 깊이 탐색합니다. 일부러 약한 수를 고르는 방식이라서입니다.

## 3. 주의할 점 (가설과 한계)
- **기준점의 시간 조건:** Stockfish의 `UCI_Elo`는 CCRL 레이팅에 맞춰져 있지만 수당 1초에 맞춰진 값이 아닙니다. 이 결과는 CCRL 기준의 대략적인 위치입니다.
- **단계별 추정치의 추세:** 상대가 강할수록 단계별 추정치가 낮아졌습니다(2955 → 2863 → 2783). 기력 제한 단계의 간격이 실제 기력 차이와 정확히 맞지 않는다는 뜻으로 보이며, 실제 값은 2800 근처일 수 있습니다. 확인하지는 않았습니다.
- **Stockfish 빌드:** 설치한 Stockfish는 AVX2를 쓰지 않는 일반용 빌드라 최적화 빌드보다 느립니다. 특히 제한 없는 Stockfish는 실제보다 약하게 뒀을 수 있습니다.
- **판 수:** 112판뿐이고 오프닝 시드도 단계마다 하나입니다. 최종 결론이 아니라 대략적인 측정입니다.
- **휴대폰과의 차이:** 이번 Dolus는 쓰레드 1개로 약 284만 NPS였습니다. 휴대폰(쓰레드 8개, 약 150만 NPS)보다 약 1.9배 빠르므로, 휴대폰에서 같은 시간을 쓰면 이보다 조금 낮을 것입니다.

## 4. 다시 재는 방법
```
# Stockfish 16 (Ubuntu): apt-get install stockfish   → /usr/games/stockfish
# fastchess: git clone https://github.com/Disservin/fastchess && make
# 오프닝: official-stockfish/books 의 8moves_v3.pgn.zip
fastchess -engine cmd=./dolus3 args=uci name=Dolus option.EvalFile=cmp3-h256.nnue option.Threads=1 option.Hash=64 option.RandomMargin=0 \
  -engine cmd=/usr/games/stockfish name=SF3000 option.UCI_LimitStrength=true option.UCI_Elo=3000 option.Threads=1 option.Hash=64 \
  -each st=1 timemargin=300 -openings file=8moves_v3.pgn format=pgn order=random -srand 2 \
  -games 2 -rounds 20 -repeat -concurrency 4 -recover -pgnout file=sf3000.pgn
```
