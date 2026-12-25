#!/usr/bin/env bash
# Dolus — GitHub Actions 원격 학습 (.github/workflows/train.yml 이 부른다)
#
# 상태 보관: 릴리스 'train-state'  — state-<run>.tar.gz (체크포인트·설정·log·최근 데이터·best), active-run.txt
# 결과 공개: 릴리스 'latest-net'   — <run>-best.nnue, <run>-log.csv, dolus.nnue (마지막으로 학습한 실행의 best)
#
# 사용: ci_train.sh start <run> <fast|deep> <max_gens> <hidden> <from_run> <extra "k=v k=v"> <limit_sec>
#       ci_train.sh resume <run> <limit_sec>    (지정한 실행의 저장 상태가 있어야 이어서 학습)
#       ci_train.sh continue <limit_sec>          (active-run.txt 의 실행을 이어서. 워크플로 예약 실행은 없앴고 수동용)
#       ci_train.sh stage <run> <config "k=v k=v"> <limit_sec>   (비교 실험: 없으면 FAST 로 만들고 설정 적용, 있으면 이어서. 활성 실행·dolus.nnue 는 건드리지 않음)
#       ci_train.sh sprt-part <A> <B> <net_asset> <time_ms> <seed> <stop_sec> <out_file>   (엔진 기법 검사, 러너 하나의 몫)
#       ci_train.sh sprt-combine <name> <A> <B> <net_asset> <time_ms> <elo0> <elo1> <parts_dir> <stage> <stages>   (러너 결과 합쳐 판정)
#       ci_train.sh match <runA> <runB> <games> <time_ms> <out_name>   (두 실행의 best 대결, 기록을 latest-net 에 올림)
#       ci_train.sh prepare        (릴리스 두 개를 한 번만 만들고, 같은 태그의 빈 중복 릴리스를 지운다. 병렬 작업 전에 한 번)
set -euo pipefail

STATE_TAG=train-state
NET_TAG=latest-net
THREADS=$(nproc)
WORK=$(mktemp -d)

ensure_release() {  # $1 태그, $2 설명
    # 병렬 작업이 동시에 만들 수 있어 실패하면 한 번 더 확인
    gh release view "$1" >/dev/null 2>&1 || gh release create "$1" --title "$1" --notes "$2" --latest=false \
        || gh release view "$1" >/dev/null
}

fetch_state() {  # $1 실행 이름 → runs/<run>/ 복원. 없으면 1
    rm -f "$WORK/state.tar.gz"
    gh release download "$STATE_TAG" -p "state-$1.tar.gz" -O "$WORK/state.tar.gz" 2>/dev/null || return 1
    mkdir -p runs
    tar -xzf "$WORK/state.tar.gz" -C runs
}

current_gen() {  # 체크포인트의 현재 세대 (train status 출력)
    ./dolus3 train status "$1" | sed -n 's/^ *세대 \([0-9]*\),.*/\1/p' | head -1
}

target_gens() { sed -n 's/^max_gens *= *\([0-9]*\).*/\1/p' "runs/$1/config.cfg" | head -1; }
window_gens() { sed -n 's/^window_gens *= *\([0-9]*\).*/\1/p' "runs/$1/config.cfg" | head -1; }

save_state() {  # $1 실행 이름: 재개에 필요한 것만 묶어 올리고, 결과 망을 공개한다 (NO_LATEST=1 이면 dolus.nnue 는 그대로)
    local run=$1 dir=runs/$1 gen win keep f g
    gen=$(current_gen "$run"); gen=${gen:-0}
    win=$(window_gens "$run"); win=${win:-4}
    keep=$(( gen - win ))   # 이 세대 미만 데이터는 다음 학습 창에 들어가지 않는다
    for f in "$dir"/data/gen_*.bin; do
        [ -e "$f" ] || continue
        g=$(basename "$f" .bin); g=$((10#${g#gen_}))
        [ "$g" -lt "$keep" ] && rm -f "$f"
    done
    for f in "$dir"/nets/gen_*.nnue; do   # 세대 망은 최근 3개만
        [ -e "$f" ] || continue
        g=$(basename "$f" .nnue); g=$((10#${g#gen_}))
        [ "$g" -lt $(( gen - 3 )) ] && rm -f "$f"
    done
    tar -czf "$WORK/state-$run.tar.gz" -C runs "$run"
    ensure_release "$STATE_TAG" "$STATE_DESC"
    gh release upload "$STATE_TAG" "$WORK/state-$run.tar.gz" --clobber
    ensure_release "$NET_TAG" "$NET_DESC"
    cp "$dir/nets/best.nnue" "$WORK/$run-best.nnue"
    cp "$dir/nets/best.nnue" "$WORK/dolus.nnue"
    cp "$dir/log.csv" "$WORK/$run-log.csv" 2>/dev/null || true
    if [ "${NO_LATEST:-0}" = 1 ]; then
        gh release upload "$NET_TAG" "$WORK/$run-best.nnue" --clobber
    else
        gh release upload "$NET_TAG" "$WORK/$run-best.nnue" "$WORK/dolus.nnue" --clobber
    fi
    [ -e "$WORK/$run-log.csv" ] && gh release upload "$NET_TAG" "$WORK/$run-log.csv" --clobber
    echo "상태 저장: 세대 $gen, $(du -h "$WORK/state-$run.tar.gz" | cut -f1)"
}

STATE_DESC="원격 학습 상태 (자동 관리, 직접 지우지 마세요)"
NET_DESC="원격 학습 결과 망. dolus.nnue = 마지막으로 학습한 실행의 best"

dedupe_release() {  # $1 태그: 같은 태그의 릴리스가 여럿이면 파일이 가장 많은 것만 남기고 빈 것을 지운다
    local tag=$1 rows keep id n
    rows=$(gh api "repos/$GH_REPO/releases?per_page=100" --jq ".[] | select(.tag_name == \"$tag\") | \"\(.id) \(.assets | length)\"" | sort -k2,2nr -k1,1n)
    [ "$(printf '%s\n' "$rows" | grep -c .)" -gt 1 ] || return 0
    keep=$(printf '%s\n' "$rows" | head -1 | cut -d' ' -f1)
    while read -r id n; do
        [ -n "$id" ] && [ "$id" != "$keep" ] || continue
        if [ "$n" = 0 ]; then
            gh api -X DELETE "repos/$GH_REPO/releases/$id" && echo "빈 중복 릴리스 삭제: $tag ($id)"
        else
            echo "주의: 태그 $tag 에 파일이 있는 릴리스가 여럿입니다 ($id, 파일 $n개). 직접 확인하세요."
        fi
    done <<< "$rows"
}

set_active() {
    echo "$1" > "$WORK/active-run.txt"
    ensure_release "$STATE_TAG" "$STATE_DESC"
    gh release upload "$STATE_TAG" "$WORK/active-run.txt" --clobber
}

train() {  # $1 실행 이름, $2 제한 초. 시간이 되면 stop 을 보내 진행 중인 게임·배치를 마치고 저장
    local run=$1 limit=$2
    ./dolus3 train start "$run" threads "$THREADS" workers "$THREADS" < <(sleep "$limit"; echo stop)
}

summary() {  # GitHub 실행 요약에 진행 상황
    [ -n "${GITHUB_STEP_SUMMARY:-}" ] || return 0
    {
        echo "### Dolus 학습: $1"
        echo '```'
        ./dolus3 train status "$1"
        echo '```'
        echo "결과 망: 릴리스 \`$NET_TAG\` 의 \`$1-best.nnue\` (또는 \`dolus.nnue\`)"
    } >> "$GITHUB_STEP_SUMMARY"
}

cmd=${1:-}
case "$cmd" in
prepare)
    ensure_release "$STATE_TAG" "$STATE_DESC"
    ensure_release "$NET_TAG" "$NET_DESC"
    dedupe_release "$STATE_TAG"
    dedupe_release "$NET_TAG"
    ;;
start)
    run=$2 mode=$3 gens=$4 hidden=$5 from=${6:-} extra=${7:-} limit=$8
    [[ "$gens" =~ ^[0-9]+$ ]] || { echo "목표 세대는 숫자: $gens"; exit 1; }
    [[ -z "$from" || "$from" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "from 실행 이름 오류: $from"; exit 1; }
    [[ "$run" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "실행 이름은 영문·숫자·_·- 만: $run"; exit 1; }
    if fetch_state "$run"; then
        echo "이미 있는 실행 '$run' 을 이어서 학습합니다 (새로 시작하려면 다른 이름)."
    else
        fromArg=()
        if [ -n "$from" ]; then
            fetch_state "$from" || { echo "from 실행 '$from' 의 상태가 없습니다"; exit 1; }
            fromArg=(from "runs/$from/nets/best.nnue")
        fi
        ./dolus3 train new "$run" "$mode" "${fromArg[@]}"
        ./dolus3 train config "$run" hidden "$hidden"
        ./dolus3 train config "$run" max_gens "$gens"
        for kv in $extra; do ./dolus3 train config "$run" "${kv%%=*}" "${kv#*=}"; done
    fi
    [ "$gens" -gt 0 ] && ./dolus3 train config "$run" max_gens "$gens"
    set_active "$run"
    train "$run" "$limit" || true
    save_state "$run"
    summary "$run"
    ;;
continue|resume)
    if [ "$cmd" = resume ]; then
        run=$2 limit=$3
        [[ "$run" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "실행 이름 오류: $run"; exit 1; }
        [[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "학습 제한 시간 오류: $limit"; exit 1; }
    else
        limit=$2
        gh release download "$STATE_TAG" -p active-run.txt -O "$WORK/active-run.txt" 2>/dev/null || { echo "진행 중인 실행 없음"; exit 0; }
        run=$(tr -d '[:space:]' < "$WORK/active-run.txt")
        [ -n "$run" ] || { echo "진행 중인 실행 없음"; exit 0; }
    fi
    fetch_state "$run" || { echo "상태 파일 없음: $run"; exit 1; }
    gen=$(current_gen "$run"); target=$(target_gens "$run")
    if [ "${target:-0}" -gt 0 ] && [ "${gen:-0}" -ge "$target" ]; then
        echo "실행 '$run' 은 목표 세대($target)에 도달했습니다. 새 실행은 Actions 에서 수동으로 시작하세요."
        summary "$run"
        exit 0
    fi
    train "$run" "$limit" || true
    save_state "$run"
    summary "$run"
    ;;
stage)
    run=$2 config=${3:-} limit=$4
    [[ "$run" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "실행 이름은 영문·숫자·_·- 만: $run"; exit 1; }
    if fetch_state "$run"; then
        echo "실행 '$run' 을 이어서 학습합니다 (세대 $(current_gen "$run"))."
    else
        ./dolus3 train new "$run" fast
        ./dolus3 train config "$run" max_gens 0
        for kv in $config; do
            [[ "$kv" == *=* ]] || { echo "설정은 키=값: $kv"; exit 1; }
            ./dolus3 train config "$run" "${kv%%=*}" "${kv#*=}"
        done
        echo "설정: ${config:-(기본)}"
    fi
    train "$run" "$limit" || true
    NO_LATEST=1 save_state "$run"
    summary "$run"
    ;;
match)
    a=$2 b=$3 games=$4 ms=$5 outName=$6
    [[ "$games" =~ ^[0-9]+$ && "$ms" =~ ^[0-9]+$ ]] || { echo "판 수·시간은 숫자"; exit 1; }
    for r in "$a" "$b"; do
        gh release download "$NET_TAG" -p "$r-best.nnue" -O "$WORK/$r-best.nnue"
        gh release download "$NET_TAG" -p "$r-log.csv" -O "$WORK/$r-log.csv" 2>/dev/null || true
    done
    log="$WORK/$outName.txt"
    {
        echo "# $a 대 $b: ${games}판, 수당 ${ms} ms, 동시 $THREADS"
        for r in "$a" "$b"; do
            [ -e "$WORK/$r-log.csv" ] && echo "# $r 마지막 세대: $(tail -1 "$WORK/$r-log.csv")"
        done
    } > "$log"
    ./dolus3 test match "nnue:$WORK/$a-best.nnue" "nnue:$WORK/$b-best.nnue" games "$games" time "$ms" conc "$THREADS" | tee -a "$log"
    ensure_release "$NET_TAG" "$NET_DESC"
    gh release upload "$NET_TAG" "$log" --clobber
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            echo "### $a 대 $b (A = $a)"
            echo '```'
            grep -E '^#|^결과|^Elo|^SPRT' "$log"
            echo '```'
            echo "전체 기록: 릴리스 \`$NET_TAG\` 의 \`$outName.txt\`"
        } >> "$GITHUB_STEP_SUMMARY"
    fi
    ;;
sprt-part)   # 러너 하나의 몫: 시간이 될 때까지 두고 결과 파일을 남긴다 (합치기는 sprt-combine)
    ea=$2 eb=$3 net=$4 ms=$5 seed=$6 stopSec=$7 out=$8
    for v in "$ea" "$eb"; do [[ "$v" =~ ^[A-Za-z0-9_.:+-]+$ ]] || { echo "엔진 표기 오류: $v"; exit 1; }; done
    [[ "$ms" =~ ^[0-9]+$ && "$seed" =~ ^[0-9]+$ && "$stopSec" =~ ^[0-9]+$ ]] || { echo "숫자 입력 오류"; exit 1; }
    if [[ "$ea$eb" == *NET* ]]; then   # NET = latest-net 릴리스의 망 (예: NET-see 대 NET)
        [[ "$net" =~ ^[A-Za-z0-9_.-]+\.nnue$ ]] || { echo "망 파일 이름 오류: $net"; exit 1; }
        gh release download "$NET_TAG" -p "$net" -O "$WORK/net.nnue" || { echo "릴리스 $NET_TAG 에 $net 이 없습니다"; exit 1; }
        ea=${ea//NET/nnue:$WORK/net.nnue}
        eb=${eb//NET/nnue:$WORK/net.nnue}
    fi
    ./dolus3 test match "$ea" "$eb" games 1000000 time "$ms" conc "$THREADS" seed "$seed" stop_after "$stopSec" > "$WORK/part.txt"
    grep -E '^결과' "$WORK/part.txt" | tail -1 | sed "s/^/seed $seed /" > "$out"
    cat "$out"
    ;;
sprt-combine)   # 지금까지의 러너 결과(parts_dir/*.txt)를 합쳐 판정, 릴리스에 <name>.txt 로 올린다. decision 을 GITHUB_OUTPUT 에
    name=$2 ea=$3 eb=$4 net=$5 ms=$6 e0=$7 e1=$8 dir=$9 stage=${10} stages=${11}
    W=0 D=0 L=0 n=0
    for f in "$dir"/*.txt; do
        [ -e "$f" ] || continue
        read -r w d l < <(sed -n 's/.*결과: +\([0-9]*\) =\([0-9]*\) -\([0-9]*\).*/\1 \2 \3/p' "$f" | tail -1)
        [ -n "${w:-}" ] || continue
        W=$((W + w)) D=$((D + d)) L=$((L + l)) n=$((n + 1))
    done
    log="$WORK/$name.txt"
    calc=$(./dolus3 test sprt-calc "$W" "$D" "$L" "$e0" "$e1")
    dec=$(printf '%s\n' "$calc" | sed -n 's/^decision=//p')
    {
        echo "# $ea 대 $eb (A = $ea, 망 $net): 수당 ${ms} ms, SPRT($e0, $e1), 단계 $stage/$stages, 러너 결과 $n개"
        printf '%s\n' "$calc" | grep -v '^decision='
        echo "## 러너별"
        cat "$dir"/*.txt 2>/dev/null
    } > "$log"
    cat "$log"
    ensure_release "$NET_TAG" "$NET_DESC"
    gh release upload "$NET_TAG" "$log" --clobber
    [ -n "${GITHUB_OUTPUT:-}" ] && echo "decision=$dec" >> "$GITHUB_OUTPUT"
    if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        {
            echo "### $ea 대 $eb (단계 $stage/$stages)"
            echo '```'
            grep -E '^#|^결과|^Elo' "$log"
            echo '```'
            echo "전체 기록: 릴리스 \`$NET_TAG\` 의 \`$name.txt\`"
        } >> "$GITHUB_STEP_SUMMARY"
    fi
    ;;
*)
    echo "사용: ci_train.sh start <run> <fast|deep> <max_gens> <hidden> <from_run> <extra> <limit_sec> | resume <run> <limit_sec> | continue <limit_sec>"
    exit 1
    ;;
esac
