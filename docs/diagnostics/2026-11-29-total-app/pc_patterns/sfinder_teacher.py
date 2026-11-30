"""Screen solution-finder layouts on procedural QTris draws and native keys."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
from itertools import islice
import json
from pathlib import Path
from subprocess import TimeoutExpired, run
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from chain_frontier import offline
from retile import Layout, search
from template_route import replay
from tsd_pc2 import PIECES, cells

DEFAULT_JAR = Path("/tmp/qtris-sfinder-v1.43/release/sfinder.jar")
RELEASE = "https://github.com/knewjade/solution-finder/releases/tag/v1.43"
ROTATIONS = {name: i for i, name in enumerate(("0", "R", "2", "L"))}
FULL = 1023


@dataclass(frozen=True)
class Operation:
    piece: str
    rotation: int
    x: int
    y: int

    def footprint(self):
        """Convert the solution-finder pivot to four Cartesian cells."""
        offsets = [(x - 1, 1 - y) for y, x in cells(self.piece, 0)]
        for _ in range(self.rotation):
            offsets = [(y, -x) for x, y in offsets]
        return {(self.x + x, self.y + y) for x, y in offsets}

    def native_move(self, footprint):
        col = min(x for x, _ in footprint)
        top = 39 - max(y for _, y in footprint)
        preferred = (self.rotation, *(r for r in range(4) if r != self.rotation))
        for rotation in preferred:
            shape = cells(self.piece, rotation)
            x0 = col - min(x for _, x in shape)
            landing = top - min(y for y, _ in shape)
            if {(x0 + x, 39 - landing - y) for y, x in shape} == footprint:
                return [0, rotation, col, landing, 0]
        raise ValueError("Solution-finder operation has no QTris footprint")


def parse(line):
    """Read the documented path CSV sequence in key-none format."""
    operations = []
    for token in line.strip().split(";"):
        kind, rotation, x, y = token.split(",")
        if len(kind) != 1 or kind not in PIECES:
            raise ValueError("Unexpected solution-finder piece")
        operations.append(Operation(kind, ROTATIONS[rotation], int(x), int(y)))
    return tuple(operations)


def blocked(board, footprint, dx, dy):
    for x, y in footprint:
        x, y = x + dx, y + dy
        if not (0 <= x < 10 and 0 <= y < 40) or board[y] & (1 << x):
            return True
    return False


def static_spin(board, operation, footprint):
    if operation.piece != "T":
        return int(
            all(
                blocked(board, footprint, dx, dy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
        )
    corners = tuple(
        blocked(board, {(operation.x + dx, operation.y + dy)}, 0, 0)
        for dx, dy in ((-1, 1), (1, 1), (1, -1), (-1, -1))
    )
    if sum(corners) < 3:
        return 0
    return (
        2
        if corners[operation.rotation] and corners[(operation.rotation + 1) % 4]
        else 1
    )


def geometric_layout(operations):
    """Lift an externally compressed placement order into a permanent tiling."""
    board = (0,) * 40
    events = []
    plausible, weak, potential_credit = 0, 0, 0
    for op in operations:
        footprint = op.footprint()
        if blocked(board, footprint, 0, 0):
            raise ValueError(
                "Solution-finder placement overlaps the reconstructed board"
            )
        next_board = list(board)
        for x, y in footprint:
            next_board[y] |= 1 << x
        kept = [row for row in next_board if row != FULL]
        cleared = 40 - len(kept)
        end = tuple(kept + [0] * cleared)
        if cleared:
            if not any(end):
                potential_credit += 7
                plausible += 1
            elif cleared == 4:
                potential_credit += 6
                plausible += 1
            else:
                spin = static_spin(board, op, footprint)
                if spin:
                    plausible += 1
                    potential_credit += 2 * cleared + 2 if spin == 2 else cleared + 1
                else:
                    weak += 1
        events.append(
            dict(
                piece=op.piece,
                move=op.native_move(footprint),
                clears=cleared,
                board_rows=list(end),
            )
        )
        board = end
    if any(board):
        raise ValueError("The ordered layout did not end empty")
    return Layout({"locks": events}), (weak, -potential_credit, -plausible)


def finder(java, jar, directory, draws, locks, drop, args):
    base = directory / "paths.csv"
    command = [
        java,
        "-XX:ActiveProcessorCount=1",
        f"-Xmx{args.heap_mib}m",
        "-jar",
        str(jar),
        "path",
        "--tetfu",
        "v115@vhAAgH",
        "--clear-line",
        str(locks * 2 // 5),
        "--patterns",
        "".join(PIECES[p - 1] for p in draws[: locks + 1]),
        "--hold",
        "use",
        "--format",
        "csv",
        "--key",
        "none",
        "--max-layer",
        "1",
        "--threads",
        "1",
        "--drop",
        drop,
        "--output-base",
        str(base),
        "--log-path",
        str(directory / "search.log"),
    ]
    if args.kicks:
        command += ["--kicks", str(args.kicks.resolve())]
    start = perf_counter()
    with (directory / "console.log").open("w") as output:
        try:
            result = run(
                command,
                cwd=directory,
                stdout=output,
                stderr=output,
                timeout=args.solver_seconds,
                check=False,
            )
            status = (
                "complete" if result.returncode == 0 else f"exit_{result.returncode}"
            )
        except TimeoutExpired:
            status = "solver_timeout"
    elapsed = perf_counter() - start
    csv = directory / "paths_unique.csv"
    console = directory / "console.log"
    with console.open("rb") as log:
        log.seek(max(0, console.stat().st_size - 1200))
        tail = log.read().decode(errors="replace")
    return (csv if csv.is_file() else None), dict(
        status=status, seconds=elapsed, log_tail=tail
    )


def witness_score(row):
    return row["credited_attack"], row["combo_uplift"], row["realized_attack"]


def evaluate_csv(path, raw, locks, engine, args):
    counters = dict(
        scanned=0,
        parse_failures=0,
        duplicate_layouts=0,
        native_orders=0,
        native_retiles=0,
        native_nodes=0,
        complete=0,
    )
    distinct = {}
    layouts = []
    started = perf_counter()
    scan_seconds = args.native_seconds * 0.4
    best = None
    with path.open() as rows:
        for row in islice(rows, args.scan_lines):
            if perf_counter() - started >= scan_seconds:
                break
            counters["scanned"] += 1
            try:
                operations = parse(row)
                if len(operations) != locks:
                    raise ValueError(
                        "Operation count differs from the requested horizon"
                    )
                layout, ranking = geometric_layout(operations)
            except (ValueError, KeyError, IndexError):
                counters["parse_failures"] += 1
                continue
            key = tuple(sorted((tile.kind, tile.occupied) for tile in layout.tiles))
            if key in distinct:
                counters["duplicate_layouts"] += 1
                if ranking >= distinct[key]:
                    continue
            distinct[key] = ranking
            layouts.append((ranking, counters["scanned"], key, layout))
    tested = set()
    for ranking, row_number, key, layout in sorted(layouts, key=lambda x: (x[0], x[1])):
        remaining = args.native_seconds - (perf_counter() - started)
        if len(tested) >= args.candidates or remaining <= 0:
            break
        if key in tested:
            continue
        tested.add(key)
        trials = (True, False) if args.retile_width else (True,)
        for ordered in trials:
            remaining = args.native_seconds - (perf_counter() - started)
            if remaining <= 0:
                break
            settings = SimpleNamespace(
                width=4 if ordered else args.retile_width,
                batch=8,
                nodes=args.layout_nodes,
                seconds=min(remaining, args.layout_ms / 1000),
            )
            counters["native_orders" if ordered else "native_retiles"] += 1
            result = search(
                engine, layout, raw, -1, settings, difficult_only=True, ordered=ordered
            )
            counters["native_nodes"] += result["nodes"]
            if not result["complete"]:
                continue
            counters["complete"] += 1
            result.update(
                sfinder_row=row_number,
                followed_export_order=ordered,
                static_ordinary_clears=ranking[0],
            )
            if best is None or witness_score(result) > witness_score(best):
                best = result
    return dict(**counters, native_seconds=perf_counter() - started, best=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jar", type=Path, default=DEFAULT_JAR)
    parser.add_argument("--java", default="java")
    parser.add_argument("--kicks", type=Path)
    parser.add_argument(
        "--drop", choices=("soft", "180", "tsm", "tss", "harddrop"), action="append"
    )
    parser.add_argument(
        "--csv", type=Path, help="Validate one previously exported key-none CSV"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument(
        "--locks", nargs="+", type=int, choices=(10, 15, 20), default=[10, 15, 20]
    )
    parser.add_argument("--solver-seconds", type=float, default=8)
    parser.add_argument("--native-seconds", type=float, default=8)
    parser.add_argument("--heap-mib", type=int, default=768)
    parser.add_argument("--scan-lines", type=int, default=2048)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--retile-width", type=int, default=8)
    parser.add_argument("--layout-nodes", type=int, default=3000)
    parser.add_argument("--layout-ms", type=float, default=50)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not (
        0 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
    ):
        parser.error("Use a fresh output and a valid seed range")
    if args.csv and (args.games != 1 or len(args.locks) != 1):
        parser.error("An input CSV belongs to one seed and horizon")
    if not args.csv and not args.jar.is_file():
        parser.error(f"Solution-finder jar is absent at {args.jar}")
    if not (
        np.isfinite([args.solver_seconds, args.native_seconds, args.layout_ms]).all()
        and min(
            args.solver_seconds,
            args.native_seconds,
            args.layout_ms,
            args.heap_mib,
            args.scan_lines,
            args.candidates,
            args.layout_nodes,
        )
        > 0
        and args.retile_width >= 0
    ):
        parser.error("Search bounds must be finite and positive")
    if args.drop and "180" in args.drop and not args.kicks:
        parser.error("Solution-finder 180 search needs a compatible --kicks file")
    native, rng = offline().native_modules()
    engine = native()
    episodes = []
    for seed in range(args.seed, args.seed + args.games):
        raw = offline().piece_stream(rng, seed, max(args.locks) + 8)
        for locks in sorted(set(args.locks)):
            runs = []
            for drop in args.drop or ["soft"]:
                with TemporaryDirectory(prefix="qtris-sfinder-", dir="/tmp") as temp:
                    if args.csv:
                        csv, generator = args.csv, {"status": "precomputed_csv"}
                    else:
                        csv, generator = finder(
                            args.java,
                            args.jar.resolve(),
                            Path(temp),
                            raw,
                            locks,
                            drop,
                            args,
                        )
                    assessed = (
                        evaluate_csv(csv, raw, locks, engine, args)
                        if csv
                        else {"best": None}
                    )
                    runs.append(dict(drop=drop, generator=generator, **assessed))
            eligible = [r["best"] for r in runs if r["best"]]
            best = max(eligible, key=witness_score) if eligible else None
            if best and args.verify:
                replay(
                    seed,
                    dict(
                        draw=0, hold=0, board=np.zeros(40, np.uint16), bank=-1, combo=-1
                    ),
                    best,
                )
                best["verified_real_playback"] = True
            episodes.append(
                dict(
                    seed=seed,
                    locks=locks,
                    draws="".join(PIECES[p - 1] for p in raw[: locks + 1]),
                    runs=runs,
                    best=best,
                )
            )
            print(
                seed,
                locks,
                [r["generator"]["status"] for r in runs],
                best["credited_attack"] if best else None,
                flush=True,
            )
    report = dict(
        source=RELEASE,
        method="Offline layouts from solution-finder path CSV, tested on actual TetrioRNG draws. Every accepted key locks natively, survives, and all clears are difficult. Selection is bounded by generator time, scanned rows, and native nodes/time.",
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        episodes=episodes,
    )
    if not args.csv:
        with args.jar.open("rb") as jar:
            report["jar_sha256"] = file_digest(jar, "sha256").hexdigest()
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
