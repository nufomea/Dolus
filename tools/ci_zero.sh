#!/usr/bin/env bash
# Dolus TAE — GitHub Actions 시간 기반 학습
#
# tae-net 릴리스: <run>-state.tar.gz (이어하기 상태·퍼즐·분리 학습 자료), <run>.d4 (최신 망),
# <run>-best.d4 (평가 최고 망), <run>-log.csv/-eval.csv/-search.csv/-wdl.csv 및 평가/해석 결과.
# 사용: ci_zero.sh prepare
#       ci_zero.sh stage <run> <"k=v k=v"> <limit_sec> <puzzle_asset>
#       ci_zero.sh resume <run> <limit_sec>  (상태가 없으면 실패; 새 실행을 만들지 않음)
#       ci_zero.sh report <run> <nnue_asset> <games> <time_ms>
set -euo pipefail
TAG=tae-net
DESC="Dolus TAE 학습 결과와 이어하기 상태 (자동 관리)"
THREADS=$(nproc)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

die() { echo "$*" >&2; exit 1; }
# foo-best.d4 가 foo-best 라는 별도 실행의 최신 망 파일과 겹치지 않도록 접미사를 예약한다.
check_run() {
    [[ "$1" =~ ^[A-Za-z0-9_-]+$ && "$1" != *-best ]] || die "실행 이름은 영문·숫자·_·- 만 (-best 접미사 제외)"
}
check_limit() { [[ "$1" =~ ^[1-9][0-9]{0,4}$ && "$1" -le 18000 ]] || die "학습 단계는 1~18000초"; }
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
        for suffix in .d4 -best.d4 -log.csv -eval.csv -search.csv -search_trace.csv -search_validation.csv -pvs.csv -pvs4.csv -signals.csv -correction.csv -wdl.csv -validation.csv -stats.txt -stats.csv -vs3.txt -puct.txt; do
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
    printf '%s %s %s\n' "$(git rev-parse HEAD 2>/dev/null || echo local)" "${GITHUB_RUN_ID:-local}" "${GITHUB_RUN_ATTEMPT:-1}" >> "runs/$run/revisions.log"
    # 퍼즐·분리 학습 자료·진행 시간·Adam/재생 버퍼 상태까지 통째로 보존한다.
    tar -czf "$WORK/$run-state.tar.gz" -C runs --exclude='nets/*' "$run"
    cp "runs/$run/net.d4" "$WORK/$run.d4"
    cp "runs/$run/best.d4" "$WORK/$run-best.d4"
    local files=("$WORK/$run-state.tar.gz" "$WORK/$run.d4" "$WORK/$run-best.d4")
    for k in log eval search search_trace search_validation pvs pvs4 signals wdl; do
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
    echo 12
    ;;
plan)
    check_run "$IN_RUN"
    for hours in "$EVAL_HOURS" "$SEARCH_HOURS"; do
        [[ "$hours" =~ ^([0-9]|1[0-5])$ ]] || die "단계별 시간은 0~15"
    done
    (( EVAL_HOURS + SEARCH_HOURS > 0 && EVAL_HOURS + SEARCH_HOURS <= 15 )) || die "합계는 1~15시간"
    if (( EVAL_HOURS == 0 )); then
        [[ "$EVAL_ASSET" =~ ^[A-Za-z0-9_-]+\.d4$ ]] || die "탐색 전용 실행에 평가망 .d4 자산을 지정하세요"
    else
        [[ -z "$EVAL_ASSET" ]] || die "평가 학습을 함께 실행하면 자동으로 해당 망을 사용합니다"
    fi
    [[ "$IN_CFG" != *eval_source=* ]] || die "평가망은 eval_asset으로 지정하세요"
    echo "stages=$(( (EVAL_HOURS+4)/5 + (SEARCH_HOURS+4)/5 ))"
    ;;
timed)
    # 각 학습의 첫 구간만 새 실행을 만들 수 있다. 후속 구간은 저장된 상태가 필수다.
    slot=$2
    split=$(( (EVAL_HOURS+4)/5 ))
    if (( slot <= split )); then
        run="$IN_RUN-eval"; hours=$EVAL_HOURS; asset=""; puzzle=""
    else
        slot=$((slot-split))
        run=$IN_RUN; hours=$SEARCH_HOURS; asset=${EVAL_ASSET:-$IN_RUN-eval.d4}; puzzle=$IN_PUZZLE_ASSET
    fi
    left=$((hours - 5*(slot-1)))
    limit=$(( (left > 5 ? 5 : left) * 3600 ))
    if (( slot == 1 )); then
        "$0" stage "$run" "$IN_CFG" "$limit" "$puzzle" "$asset"
    else
        "$0" resume "$run" "$limit"
    fi
    ;;
prepare)
    gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "$TAG" --notes "$DESC" --latest=false
    if (( EVAL_HOURS > 0 && SEARCH_HOURS > 0 )); then
        names=$(assets)
        if grep -Fxq -- "$IN_RUN-state.tar.gz" <<< "$names"; then die "기존 탐색망이 있습니다. 새 이름을 지정하세요"; fi
    fi
    ;;
stage)
    [[ $# -eq 6 ]] || die "stage <run> <설정> <초> <퍼즐 자산> <평가망>"
    run=$2 cfg=$3 limit=$4 puzzle_asset=$5 asset=$6
    check_run "$run"; check_limit "$limit"; check_puzzle_asset "$puzzle_asset"
    read -r -a kv <<< "$cfg"
    puzzles=0
    for opt in "${kv[@]}"; do
        case "$opt" in
        eval_source=*) die "eval_asset을 사용하세요";;
        puzzles=*) puzzles=${opt#*=};;
        puzzle_pretrain_minutes=*) die "TAE에는 별도 사전학습이 없습니다. buffer/epochs/search_steps를 지정하세요";;
        puzzle_import=*) die "외부 퍼즐은 workflow의 puzzle_asset 입력란에서 지정하세요";;
        esac
    done
    if fetch "$run"; then
        [[ -z "$asset" || "${EVAL_HOURS:-0}" == 0 ]] || die "새 평가망에는 새 탐색 실행 이름을 사용하세요"
        expected=""
        if [[ -n "$asset" ]]; then expected="runs/$run/source-$asset"; fi
        kv+=("eval_source=$expected")
        [[ -z "$puzzle_asset" ]] || die "기존 실행은 저장된 퍼즐을 사용합니다. puzzle_asset 입력을 비우세요"
        # 같은 이름의 실행은 저장된 사이클과 단계·옵티마이저부터 재개한다.
        if [ "${#kv[@]}" -gt 0 ]; then ./dolus3 zero config "$run" "${kv[@]}"; fi
    else
        [[ ! -e "runs/$run" ]] || die "작업 디렉터리에 같은 실행이 이미 있습니다: $run"
        if [[ -n "$puzzle_asset" ]]; then
            [[ "$puzzles" =~ ^(1|true|on)$ ]] || die "외부 퍼즐에는 puzzles=1 설정이 필요합니다"
            # 전용 릴리스에서만 내려받고 원본을 상태와 함께 보존한다. 데이터 생성이 중간에
            # 멈추더라도 이후 작업에서는 같은 TSV를 사용하며 릴리스에 다시 접근하지 않는다.
            gh release download zero-data -p "$puzzle_asset" -O "$WORK/puzzles.tsv" || die "퍼즐 자산 내려받기 실패: $puzzle_asset"
            [[ -s "$WORK/puzzles.tsv" ]] || die "퍼즐 자산이 비어 있습니다"
            mkdir -p "runs/$run"
            cp "$WORK/puzzles.tsv" "runs/$run/puzzles.tsv"
            kv+=("puzzle_import=runs/$run/puzzles.tsv")
        fi
        if [[ -n "$asset" ]]; then
            [[ "$asset" =~ ^[A-Za-z0-9_-]+\.d4$ && "$asset" != "$run.d4" ]] || die "평가망 자산 이름 오류"
            mkdir -p "runs/$run"
            gh release download "$TAG" -p "$asset" -O "runs/$run/source-$asset"
            kv+=("eval_source=runs/$run/source-$asset")
        fi
        ./dolus3 zero new "$run" "${kv[@]}"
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
    [[ ( -z "$nnue" || "$nnue" =~ ^[A-Za-z0-9_.-]+\.nnue$ ) && "$games" =~ ^[1-9][0-9]*$ && "$ms" =~ ^[1-9][0-9]*$ ]] || die "입력 오류"
    fetch "$run" || die "실행이 없습니다: $run"
    [[ -s "runs/$run/best.d4" ]] || die "최고 망이 누락되었습니다"
    net="runs/$run/best.d4"
    report="$WORK/$run-puct.txt"
    echo "기준망 $run-best.d4, 최신 망 $run.d4" | tee "$report"
    config=$(./dolus3 zero config "$run")
    budget=""
    for field in nodes depth time_ms; do
        v=$(awk -v k="search_$field" '$1==k {print $2}' <<< "$config")
        [[ "$v" =~ ^[0-9]+$ ]] || die "탐색 한도를 읽지 못했습니다"
        if [[ "$v" -gt 0 ]]; then
            case "$field" in nodes) budget+="@n$v";; depth) budget+="@d$v";; time_ms) budget+="@t$v";; esac
        fi
    done
    [[ -n "$budget" ]] || die "탐색 한도가 없습니다"
    echo "Dolus TAE: 수당 제한 $budget (같은 평가망 PUCT 비교 포함)" | tee -a "$report"
    ./dolus3 zero match "zero:$net$budget" "zero:$net$budget@p" games "$games" conc "$THREADS" \
        | grep '^결과' | sed "s/^/TAE 대 동일 평가망 PUCT $budget /" | tee -a "$report"
    latest="runs/$run/net.d4"
    ./dolus3 zero match "zero:$latest$budget" "zero:$latest$budget@p" games "$games" conc "$THREADS" \
        | grep '^결과' | sed "s/^/최신 TAE 대 동일 평가망 PUCT $budget /" | tee -a "$report"
    gh release upload "$TAG" "$report" --clobber
    { echo "### $run 동일 평가망 PUCT 비교"; cat "$report"; } | summary
    [[ -n "$nnue" ]] || exit 0
    gh release download latest-net -p "$nnue" -O "$WORK/net.nnue"
    ./dolus3 zero stats "$net" 100 "$WORK/$run-stats.csv" | tee "$WORK/$run-stats.txt"
    cp "$report" "$WORK/$run-vs3.txt"
    for lim in d1 d2 d3 d4; do
        ./dolus3 zero match "zero:$net$budget" "nnue:$WORK/net.nnue@$lim" games "$games" conc "$THREADS" \
            | grep '^결과' | sed "s/^/Dolus 3 ($nnue) @$lim 상대 /" | tee -a "$WORK/$run-vs3.txt"
    done
    ./dolus3 zero match "zero:$net@t$ms" "nnue:$WORK/net.nnue@t$ms" games "$games" conc "$THREADS" \
        | grep '^결과' | sed "s/^/Dolus 3 ($nnue) 동일 수당 ${ms}ms 상대 /" | tee -a "$WORK/$run-vs3.txt"
    gh release upload "$TAG" "$WORK/$run-stats.csv" "$WORK/$run-stats.txt" "$WORK/$run-vs3.txt" --clobber
    { echo "### $run: 최고 망 Dolus 3 상대 전적과 정보 중요도"; echo '~~~'; cat "$WORK/$run-vs3.txt" "$WORK/$run-stats.txt"; echo '~~~'; } | summary
    ;;
*)
    die "사용: ci_zero.sh prepare | stage <run> <설정> <초> <퍼즐 자산> | resume <run> <초> | report <run> <nnue> <판수> <ms>"
    ;;
esac
