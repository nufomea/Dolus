#!/usr/bin/env bash
# Dolus 4 예비 — GitHub Actions 시간 기반 학습
#
# zero-net 릴리스: <run>-state.tar.gz (이어하기 상태·사전학습 자료), <run>.d4 (최신 망),
# <run>-best.d4 (평가 최고 망), <run>-log.csv/-eval.csv/-pretrain.csv/-wdl.csv/-validation.csv 및 평가/해석 결과.
# 사용: ci_zero.sh prepare
#       ci_zero.sh stage <run> <"k=v k=v"> <limit_sec> <puzzle_minutes> <puzzle_asset>
#       ci_zero.sh resume <run> <limit_sec>  (상태가 없으면 실패; 새 실행을 만들지 않음)
#       ci_zero.sh report <run> <nnue_asset> <games> <time_ms>
set -euo pipefail
TAG=zero-net
DESC="Dolus 4 예비 학습 결과와 이어하기 상태 (자동 관리)"
THREADS=$(nproc)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

die() { echo "$*" >&2; exit 1; }
# foo-best.d4 가 foo-best 라는 별도 실행의 최신 망 파일과 겹치지 않도록 접미사를 예약한다.
check_run() {
    [[ "$1" =~ ^[A-Za-z0-9_-]+$ && "$1" != *-best ]] || die "실행 이름은 영문·숫자·_·- 만 (-best 접미사 제외)"
}
check_limit() { [[ "$1" =~ ^[1-9][0-9]{0,4}$ && "$1" -le 18000 ]] || die "학습 단계는 1~18000초"; }
check_minutes() { [[ "$1" =~ ^(0|[1-9][0-9]{0,3})$ && "$1" -le 900 ]] || die "사전학습 시간은 0~900분"; }
check_puzzle_asset() { [[ -z "$1" || "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*\.tsv$ ]] || die "퍼즐 자산 이름은 영문·숫자로 시작하는 .tsv 파일명"; }
summary() { if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat >> "$GITHUB_STEP_SUMMARY"; else cat > /dev/null; fi; }
assets() {
    gh release view "$TAG" --json assets --jq '.assets[].name' || die "릴리스 $TAG 를 읽지 못했습니다"
}
# 상태가 있다는 사실과 정상 다운로드/유효성을 분리한다. 실패를 새 실행으로 처리하면 이전 결과를 덮어쓴다.
fetch() {  # $1 실행 → runs/<run>. 상태가 없을 때만 1 (그 밖의 오류는 종료)
    local names
    names=$(assets) || die "릴리스 $TAG 를 읽지 못했습니다"
    if ! grep -Fxq -- "$1-state.tar.gz" <<< "$names"; then
        # 상태가 없어도 일부 릴리스 자산이 남은 실행 이름은 새 실행에 재사용하지 않는다.
        local suffix
        for suffix in .d4 -best.d4 -log.csv -eval.csv -pretrain.csv -wdl.csv -validation.csv -stats.txt -stats.csv -vs3.txt; do
            if grep -Fxq -- "$1$suffix" <<< "$names"; then
                die "상태 없는 기존 결과가 있습니다: $1 (새 이름을 사용하세요)"
            fi
        done
        return 1
    fi
    gh release download "$TAG" -p "$1-state.tar.gz" -O "$WORK/s.tgz" || die "상태 내려받기 실패"
    [[ ! -e "runs/$1" ]] || die "작업 디렉터리에 같은 실행이 이미 있습니다: $1"
    { mkdir -p runs && tar -xzf "$WORK/s.tgz" -C runs; } || die "상태 압축 풀기 실패"
    # 구버전/손상된 상태는 그대로 두고 새 실행 이름을 요구한다.
    ./dolus3 zero status "$1" >/dev/null || die "상태를 열지 못했습니다: $1 (구버전이면 새 실행 이름을 사용하세요)"
}

publish() {
    local run=$1 k
    [[ -s "runs/$run/net.d4" && -s "runs/$run/best.d4" ]] || die "최신 또는 최고 망이 누락되었습니다"
    # 사전학습 자료·진행 시간·Adam/재생 버퍼 상태까지 통째로 보존한다.
    tar -czf "$WORK/$run-state.tar.gz" -C runs --exclude='nets/*' "$run"
    cp "runs/$run/net.d4" "$WORK/$run.d4"
    cp "runs/$run/best.d4" "$WORK/$run-best.d4"
    local files=("$WORK/$run-state.tar.gz" "$WORK/$run.d4" "$WORK/$run-best.d4")
    for k in log eval pretrain wdl validation; do
        if [ -e "runs/$run/$k.csv" ]; then
            cp "runs/$run/$k.csv" "$WORK/$run-$k.csv"
            files+=("$WORK/$run-$k.csv")
        fi
    done
    gh release upload "$TAG" "${files[@]}" --clobber
    { echo "### $run"; echo '~~~'; ./dolus3 zero status "$run"; tail -n 6 "runs/$run/eval.csv" 2>/dev/null || true; echo '~~~'; } | summary
}

case "${1:-}" in
protocol)
    echo 5
    ;;
prepare)
    gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "$TAG" --notes "$DESC" --latest=false
    ;;
stage)
    [[ $# -eq 6 ]] || die "stage <run> <설정> <초> <퍼즐 사전학습 분> <퍼즐 자산>"
    run=$2 cfg=$3 limit=$4 puzzle_minutes=$5 puzzle_asset=$6
    check_run "$run"; check_limit "$limit"; check_minutes "$puzzle_minutes"; check_puzzle_asset "$puzzle_asset"
    read -r -a kv <<< "$cfg"
    for opt in "${kv[@]}"; do
        case "$opt" in
        puzzle_pretrain_minutes=*) die "사전학습 시간은 workflow의 사전학습 분 입력란에서 지정하세요";;
        puzzle_import=*) die "외부 퍼즐은 workflow의 puzzle_asset 입력란에서 지정하세요";;
        esac
    done
    if fetch "$run"; then
        [[ -z "$puzzle_asset" ]] || die "기존 실행은 저장된 퍼즐을 사용합니다. puzzle_asset 입력을 비우세요"
        # 분 입력은 최초 실행에만 적용한다. 같은 이름으로 이어갈 때 이미 지나간 사전학습을 재시작하지 않는다.
        if [ "${#kv[@]}" -gt 0 ]; then ./dolus3 zero config "$run" "${kv[@]}"; fi
    else
        [[ ! -e "runs/$run" ]] || die "작업 디렉터리에 같은 실행이 이미 있습니다: $run"
        if [[ -n "$puzzle_asset" ]]; then
            # 전용 릴리스에서만 내려받고 원본을 상태와 함께 보존한다. 데이터 생성이 중간에
            # 멈추더라도 이후 작업에서는 같은 TSV를 사용하며 릴리스에 다시 접근하지 않는다.
            gh release download zero-data -p "$puzzle_asset" -O "$WORK/puzzles.tsv" || die "퍼즐 자산 내려받기 실패: $puzzle_asset"
            [[ -s "$WORK/puzzles.tsv" ]] || die "퍼즐 자산이 비어 있습니다"
            mkdir -p "runs/$run"
            cp "$WORK/puzzles.tsv" "runs/$run/puzzles.tsv"
            kv+=("puzzle_import=runs/$run/puzzles.tsv")
        fi
        ./dolus3 zero new "$run" "${kv[@]}" "puzzle_pretrain_minutes=$puzzle_minutes"
    fi
    ./dolus3 zero train "$run" sec "$limit" threads "$THREADS" < /dev/null
    publish "$run"
    ;;
resume)
    [[ $# -eq 3 ]] || die "resume <run> <초>"
    run=$2 limit=$3
    check_run "$run"; check_limit "$limit"
    fetch "$run" || die "이어갈 상태가 없습니다: $run"
    ./dolus3 zero train "$run" sec "$limit" threads "$THREADS" < /dev/null
    publish "$run"
    ;;
report)
    [[ $# -eq 5 ]] || die "report <run> <nnue> <판수> <ms>"
    run=$2 nnue=$3 games=$4 ms=$5
    check_run "$run"
    [[ "$nnue" =~ ^[A-Za-z0-9_.-]+\.nnue$ && "$games" =~ ^[1-9][0-9]*$ && "$ms" =~ ^[1-9][0-9]*$ ]] || die "입력 오류"
    fetch "$run" || die "실행이 없습니다: $run"
    [[ -s "runs/$run/best.d4" ]] || die "최고 망이 누락되었습니다"
    gh release download latest-net -p "$nnue" -O "$WORK/net.nnue"
    net="runs/$run/best.d4"
    ./dolus3 zero stats "$net" 100 "$WORK/$run-stats.csv" | tee "$WORK/$run-stats.txt"
    echo "평가 기준: $run-best.d4 (최신 망은 $run.d4 로 별도 보존)" | tee "$WORK/$run-vs3.txt"
    # MCTS 탐색 횟수는 실행 설정을 사용한다. Dolus3 제한은 별도 측정 조건.
    sims=$(./dolus3 zero config "$run" | awk '$1=="search_simulations" {print $2}')
    [[ "$sims" =~ ^[1-9][0-9]*$ ]] || die "MCTS 탐색 횟수를 읽을 수 없습니다"
    echo "Dolus4 MCTS: 수당 최대 $sims 회" | tee -a "$WORK/$run-vs3.txt"
    for lim in d1 d2 d3 d4 "t$ms"; do
        ./dolus3 zero match "zero:$net@n$sims" "nnue:$WORK/net.nnue@$lim" games "$games" conc "$THREADS" \
            | grep '^결과' | sed "s/^/Dolus 3 ($nnue) @$lim 상대 /" | tee -a "$WORK/$run-vs3.txt"
    done
    gh release upload "$TAG" "$WORK/$run-stats.csv" "$WORK/$run-stats.txt" "$WORK/$run-vs3.txt" --clobber
    { echo "### $run: 최고 망 Dolus 3 상대 전적과 정보 중요도"; echo '~~~'; cat "$WORK/$run-vs3.txt" "$WORK/$run-stats.txt"; echo '~~~'; } | summary
    ;;
*)
    die "사용: ci_zero.sh prepare | stage <run> <설정> <초> <퍼즐 사전학습 분> <퍼즐 자산> | resume <run> <초> | report <run> <nnue> <판수> <ms>"
    ;;
esac
