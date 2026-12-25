#!/usr/bin/env python3
"""Dolus4 사전학습 퍼즐 후보 TSV를 로컬 테이블베이스/퍼즐 파일에서 만든다.

선택 의존성: python -m pip install python-chess (압축 CSV는 zstd 명령 필요).
Syzygy WDL의 DTZ는 메이트 거리가 아니므로 DTM으로 변환하지 않는다.
Gaviota DTM은 WDL과 50수 규칙에 맞는 경우만 기록한다.
Lichess의 PV 자체는 증명이 아니므로 C++에서 다시 증명할 'mate' 후보만 기록한다.
"""
import argparse
import contextlib
import csv
import random
import subprocess
import sys
from pathlib import Path

import chess
import chess.gaviota
import chess.syzygy


def tablebase_rows(args, rng):
    """테이블베이스에 실제 존재하는 재료 구성을 고르게 샘플링한다."""
    directory = Path(args.syzygy)
    files = sorted(directory.glob("*.rtbw"))
    materials = [p.stem for p in files if p.stem.count("v") == 1 and 3 <= len(p.stem) - 1 <= args.max_pieces]
    if not materials:
        raise ValueError("No matching .rtbw files")
    target = {1: (args.tablebase_count + 2) // 3, 0: args.tablebase_count // 3,
              -1: (args.tablebase_count + 1) // 3}
    seen = set()
    with contextlib.ExitStack() as stack:
        syzygy = stack.enter_context(chess.syzygy.open_tablebase(str(directory), load_dtz=False))
        gaviota = stack.enter_context(chess.gaviota.open_tablebase(args.gaviota)) if args.gaviota else None
        for _ in range(max(10000, args.tablebase_count * 1000)):
            if not any(target.values()):
                return
            material = rng.choice(materials)
            white, black = material.split("v")
            # 킹 두 개를 포함한 배치를 시도. 불법/종국/테이블 부족 위치는 제외.
            b = chess.Board.empty()
            squares = rng.sample(range(64), len(white) + len(black))
            for i, c in enumerate(white + black):
                b.set_piece_at(squares[i], chess.Piece.from_symbol(c if i < len(white) else c.lower()))
            b.turn = rng.choice([chess.WHITE, chess.BLACK])
            if not b.is_valid() or b.is_game_over(claim_draw=True):
                continue
            fen = b.fen()
            key = min(fen, b.mirror().fen())
            if key in seen:
                continue
            wdl = syzygy.get_wdl(b)
            if wdl is None:
                continue
            # 50수 규칙을 반영한 WDL (반수 카운터는 0). cursed-win/blessed-loss는 무승부.
            result = 1 if wdl == 2 else -1 if wdl == -2 else 0
            if target[result] <= 0:
                continue
            dtm = None
            if gaviota is not None and len(squares) <= 5 and result:
                dtm = gaviota.get_dtm(b)
                if not dtm or (dtm > 0) != (result > 0) or abs(dtm) > 100 or abs(dtm) % 2 != (result == 1):
                    dtm = None
            seen.add(key)
            target[result] -= 1
            yield "tablebase", fen, str(result), str(abs(dtm)) if dtm else "?"
        raise RuntimeError(f"Tablebase sample budget exhausted: remaining {target}; check available WDL material coverage")


@contextlib.contextmanager
def csv_input(path):
    if path.endswith(".zst"):
        with subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE,
                              text=True, encoding="utf-8") as process:
            yield process.stdout
            # 후보 수 한도에 도달해 스트림을 일부만 읽었다면 압축 해제를 종료한다.
            process.stdout.close()
            process.terminate()
            process.wait()
    else:
        with open(path, encoding="utf-8", newline="") as handle:
            yield handle


def mate_rows(args):
    # Lichess CSV FEN은 상대의 첫 수 이전이다. 그 수를 두고 나서 증명할 포지션을 취한다.
    # mateIn5는 5수 이상 통합 태그. 수순의 길이는 후보 우선순위에만 활용하며 정확한 DTM은 C++이 판정.
    count = 0
    with csv_input(args.lichess_csv) as handle:
        for row in csv.DictReader(handle):
            themes = set(row["Themes"].split())
            if "mate" not in themes:
                continue
            if "mateIn5" in themes:
                mate = args.mate_max
            else:
                mate = next((n for n in range(1, 5) if f"mateIn{n}" in themes), 0)
            if not args.mate_min <= mate <= args.mate_max:
                continue
            try:
                b = chess.Board(row["FEN"])
                moves = row["Moves"].split()
                if not moves:
                    continue
                b.push_uci(moves[0])
                if b.is_valid() and not b.is_game_over(claim_draw=True):
                    yield "mate", b.fen(), str(mate)
                    count += 1
                # 상대 차례의 패배 후보도 검증하도록 한다. 이 수가 최선이라고 전제하지 않음.
                if count < args.mate_count and len(moves) > 1:
                    b.push_uci(moves[1])
                    if b.is_valid() and not b.is_game_over(claim_draw=True):
                        yield "mate", b.fen(), str(mate)
                        count += 1
            except (ValueError, IndexError):
                continue
            if count >= args.mate_count:
                return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--syzygy", help="로컬 .rtbw 디렉터리(필요한 하위 기물 테이블도 포함)")
    p.add_argument("--gaviota", help="선택 DTM .gtb.cp4 디렉터리")
    p.add_argument("--tablebase-count", type=int, default=100000)
    p.add_argument("--max-pieces", type=int, choices=range(3, 8), default=5)
    p.add_argument("--lichess-csv", help="CSV 또는 CSV.zst 파일; 수순은 후보일 뿐")
    p.add_argument("--mate-count", type=int, default=1000)
    p.add_argument("--mate-min", type=int, default=5)
    p.add_argument("--mate-max", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.syzygy and not args.lichess_csv:
        p.error("Use --syzygy, --lichess-csv, or both")
    if args.gaviota and not args.syzygy:
        p.error("--gaviota requires --syzygy to check 50-move WDL")
    if not 1 <= args.tablebase_count <= 2000000 or not 1 <= args.mate_count <= 100000 or not 1 <= args.mate_min <= args.mate_max <= 8:
        p.error("Invalid count or mate distance")
    output = Path(args.out)
    if output.exists():
        p.error("Output exists; choose a new file")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write("# Dolus4 pretrain TSV v1; result is side-to-move, distance is plies\n")
            handle.write(f"# seed={args.seed} max_pieces={args.max_pieces} mate_range={args.mate_min}-{args.mate_max}\n")
            if args.syzygy:
                for row in tablebase_rows(args, random.Random(args.seed)):
                    handle.write("\t".join(row) + "\n")
            if args.lichess_csv:
                for row in mate_rows(args):
                    handle.write("\t".join(row) + "\n")
        temporary.rename(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)
