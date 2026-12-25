#!/usr/bin/env bash
# Dolus 4 예비 — GitHub Actions 학습 (main 의 .github/workflows/train4.yml 이 dolus4 브랜치를 받아 부른다)
#
# 릴리스 'zero-net': <run>-state.tar.gz (이어하기 상태), <run>.d4 (최신 망), <run>-log.csv, <run>-eval.csv, <run>-pretrain.csv, <run>-wdl.csv, <run>-stats.txt/.csv (토큰 중요도)
# 사용: ci_zero.sh prepare
#       ci_zero.sh stage <run> <"k=v k=v"> <limit_sec>    (없으면 새로 만들고, 있으면 이어서. 이어할 때 설정은 바꿀 수 있는 키만)
#       ci_zero.sh report <run> <nnue_asset> <games> <time_ms>   (중요도 통계 + Dolus 3 과 대국)
set -euo pipefail
TAG=zero-net
DESC="Dolus 4 예비 학습 결과와 이어하기 상태 (자동 관리)"
THREADS=$(nproc)
WORK=$(mktemp -d)

check_run() { [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "실행 이름은 영문·숫자·_·- 만"; exit 1; }; }
summary() { if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then cat >> "$GITHUB_STEP_SUMMARY"; else cat > /dev/null; fi; }
# 상태 파일이 있는데 받지 못한 경우를 "새 실행"으로 착각해 덮어쓰지 않도록 목록으로 먼저 확인한다
fetch() {  # $1 실행 → runs/<run>. 없으면 1
    local names
    names=$(gh release view "$TAG" --json assets --jq '.assets[].name') || { echo "릴리스 $TAG 를 읽지 못했습니다"; exit 1; }
    grep -qx "$1-state.tar.gz" <<< "$names" || return 1
    gh release download "$TAG" -p "$1-state.tar.gz" -O "$WORK/s.tgz" || { echo "상태 내려받기 실패"; exit 1; }
    { mkdir -p runs && tar -xzf "$WORK/s.tgz" -C runs; } || { echo "상태 압축 풀기 실패"; exit 1; }
}

case "${1:-}" in
prepare)
    gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "$TAG" --notes "$DESC" --latest=false
    ;;
stage)
    run=$2 cfg=$3 limit=$4
    check_run "$run"
    set -f; read -r -a kv <<< "$cfg"; set +f
    if fetch "$run"; then
        [ ${#kv[@]} -eq 0 ] || ./dolus3 zero config "$run" "${kv[@]}" > /dev/null || { ./dolus3 zero config "$run" "${kv[@]}"; exit 1; }
    else
        ./dolus3 zero new "$run" "${kv[@]}"
    fi
    ./dolus3 zero train "$run" sec "$limit" threads "$THREADS" < /dev/null
    tar -czf "$WORK/$run-state.tar.gz" -C runs --exclude='nets/*' "$run"
    cp "runs/$run/net.d4" "$WORK/$run.d4"
    files=("$WORK/$run-state.tar.gz" "$WORK/$run.d4")
    for k in log eval pretrain wdl; do
        if [ -e "runs/$run/$k.csv" ]; then cp "runs/$run/$k.csv" "$WORK/$run-$k.csv"; files+=("$WORK/$run-$k.csv"); fi
    done
    gh release upload "$TAG" "${files[@]}" --clobber
    { echo "### $run"; echo '```'; ./dolus3 zero status "$run"; tail -n 6 "runs/$run/eval.csv" 2>/dev/null || true; echo '```'; } | summary
    ;;
report)
    run=$2 nnue=$3 games=$4 ms=$5
    check_run "$run"
    [[ "$nnue" =~ ^[A-Za-z0-9_.-]+\.nnue$ && "$games" =~ ^[0-9]+$ && "$ms" =~ ^[0-9]+$ ]] || { echo "입력 오류"; exit 1; }
    fetch "$run" || { echo "실행이 없습니다: $run"; exit 1; }
    gh release download latest-net -p "$nnue" -O "$WORK/net.nnue"
    ./dolus3 zero stats "$run" 1000 "$WORK/$run-stats.csv" | tee "$WORK/$run-stats.txt"
    # 성공 기준은 마지막 줄(정상 탐색). 앞의 얕은 깊이는 어디까지 왔는지 보는 눈금
    for lim in d1 d2 d3 d4 "t$ms"; do
        ./dolus3 zero match "zero:runs/$run/net.d4" "nnue:$WORK/net.nnue@$lim" games "$games" conc "$THREADS" \
            | grep '^결과' | sed "s/^/Dolus 3 ($nnue) @$lim 상대 /" | tee -a "$WORK/$run-vs3.txt"
    done
    gh release upload "$TAG" "$WORK/$run-stats.csv" "$WORK/$run-stats.txt" "$WORK/$run-vs3.txt" --clobber
    { echo "### $run: Dolus 3 상대 전적과 정보 중요도"; echo '```'; cat "$WORK/$run-vs3.txt" "$WORK/$run-stats.txt"; echo '```'; } | summary
    ;;
*)
    echo "사용: ci_zero.sh prepare | stage <run> <설정> <초> | report <run> <nnue> <판수> <ms>"
    exit 1
    ;;
esac
