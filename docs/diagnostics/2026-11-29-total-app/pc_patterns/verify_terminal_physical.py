"""Audit physical terminal words and prefix rejection against independent replays."""

from argparse import ArgumentParser
from collections import Counter
from ctypes import CDLL, POINTER, c_bool, c_int, c_int32, c_uint16, c_uint64
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
from subprocess import run
import sys
from time import perf_counter

from chain_audit import landing, payable, score, shapes_and_kicks
from column_pc_repair import ColumnPC
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_index_benchmark import install
from visible_survival_audit import core, real_replay


P = Path(__file__).resolve().parent
ENGINE = P.parents[3] / "tetrisenv/TetrisEnv"
FULL = (1 << 64) - 1
KINDS = range(1, 8)
BOARD = c_uint16 * 40
PREVIEW = c_int32 * 3


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def mask(board):
    return sum(int(row) << (10 * i) for i, row in enumerate(reversed(board)))


def rows(board):
    return [board >> (10 * i) & 1023 for i in range(39, -1, -1)]


def records(boards, words):
    data = boards.read_bytes()
    recipes = words.read_bytes()
    assert len(data) % 12 == 0
    result = {}
    byte = 0
    previous = -1
    for i in range(0, len(data), 12):
        row = data[i : i + 12]
        board, depth = int.from_bytes(row[:8], "little"), row[8]
        width = (0, 1, 7, 43)[depth]
        word = int.from_bytes(recipes[byte : byte + width], "little")
        assert board > previous and board.bit_length() <= 60 and depth in (1, 2, 3)
        assert word and word.bit_length() <= 7**depth
        assert (
            len([r for r in rows(board) if r]) <= (board.bit_count() + 4 * depth) // 10
        )
        previous = board
        byte += width
        result[board, depth] = word
    assert byte == len(recipes)
    return result


def probes(cache, index):
    code = cache / "physical_probe.c"
    lib = cache / "physical_probe.so"
    code.write_text("""
#include "terminal_index_three.c"
#include "column_terminal_folded.h"
#include "column_terminal_prefix.h"

uint64_t score_mask(uint64_t board, int piece, int rot, int col, int row, int spin) {
    if (!b2b_initialized) b2b_init_pieces();
    LockPath p = {.rotation=rot, .norm_col=col, .landing_row=row, .spin=spin};
    return child_board(board, &p, piece);
}

bool audited_terminal(const uint16_t *board, int active, int hand, int cells,
                      int left, const int32_t *preview) {
    return terminal_possible(board, active, hand, cells, left, preview);
}

bool audited_prefix(const uint16_t *board, int piece, int hand, int cells,
                    const int32_t *preview) {
    return terminal_prefix_possible(board, piece, hand, preview, cells);
}

uint64_t audited_words(int depth, int active, int hand, int next, int last) {
    return public_words[depth][active][hand][next][last];
}
""")
    run(
        [
            "cc",
            "-std=c11",
            "-fPIC",
            "-shared",
            "-O3",
            "-fopenmp",
            "-I",
            str(P),
            "-I",
            str(ENGINE),
            str(code),
            str(ENGINE / "pathfinder.c"),
            "-lm",
            "-o",
            str(lib),
        ],
        check=True,
    )
    handles = {}
    for height in (4, 6):
        clone = cache / f"physical_probe{height}.so"
        copyfile(lib, clone)
        table = index / f"physical{height}-b22.bin"
        sources = install(clone, index, fold_bits=22, stream=table, physical=True)
        native = CDLL(str(clone.resolve()))
        native.score_mask.argtypes = [c_uint64, *([c_int] * 5)]
        native.score_mask.restype = c_uint64
        native.audited_terminal.argtypes = [
            POINTER(c_uint16),
            *([c_int] * 4),
            POINTER(c_int32),
        ]
        native.audited_terminal.restype = c_bool
        native.audited_prefix.argtypes = [
            POINTER(c_uint16),
            *([c_int] * 3),
            POINTER(c_int32),
        ]
        native.audited_prefix.restype = c_bool
        native.audited_words.argtypes = [c_int] * 5
        native.audited_words.restype = c_uint64
        handles[height] = native, sources
    return handles


def held_words(native):
    totals = Counter()
    for left in range(1, 4):
        for visible in product(KINDS, repeat=left):
            for hold in KINDS:
                steps = {((), hold)}
                for next_piece in visible:
                    steps = {
                        emitted
                        for prefix, hand in steps
                        for emitted in (
                            ((*prefix, next_piece), hand),
                            ((*prefix, hand), next_piece),
                        )
                    }
                expected = 0
                for word, _ in steps:
                    code = sum((p - 1) * 7**i for i, p in enumerate(word))
                    expected |= 1 << (code % 64)
                padded = [*visible, *([0] * (3 - left))]
                assert (
                    native.audited_words(left, padded[0], hold, *padded[1:]) == expected
                )
                totals["cases"] += 1
                totals["repeated_types"] += len(set((*visible, hold))) < left + 1
    return totals


def verify_physical(index, native, engine, rules):
    original = records(index / "compact2", index / "compactwords2")
    physical = records(index / "physical2", index / "physicalwords2")
    assert all(
        key in original and not (word & ~original[key])
        for key, word in physical.items()
    )
    ending = {}
    stats = Counter()
    retained = []
    dropped = []
    for board, depth in original:
        if depth == 2:
            (retained if (board, depth) in physical else dropped).append(board)

    def chosen(group, count):
        return sorted(
            group,
            key=lambda board: sha256(
                f"physical-word-audit-v1/{board}".encode()
            ).digest(),
        )[:count]

    cases = {
        1: [board for board, d in original if d == 1],
        2: [*chosen(retained, 288), *chosen(dropped, 288)],
    }
    for depth, boards in cases.items():
        for offset in range(0, len(boards), 48):
            block = boards[offset : offset + 48]
            encoded = [rows(board) for board in block for _ in KINDS]
            pieces = [(p, p % 7 + 1, 1, 2, 3, 4, 5) for _ in block for p in KINDS]
            batch = engine.enumerate(
                encoded, pieces, [4] * len(pieces), [-1] * len(pieces)
            )
            for i, (board, shaped) in enumerate(zip(block, encoded[::7], strict=True)):
                words = 0
                for j in range(7 * i, 7 * (i + 1)):
                    active, hold, *_ = pieces[j]
                    for k in range(batch.offsets[j], batch.offsets[j + 1]):
                        swapped, rot, col, row, spin = map(int, batch.moves[k])
                        placed = hold if swapped else active
                        expected = tuple(map(int, batch.boards[k]))
                        bank, combo, clears, attack, died = (
                            int(x) for x in batch.effects[k]
                        )
                        keys = tuple(lock_keys(batch.keys[k].tolist()))
                        real, n, s, swap = move_board(shaped, active, hold, keys, rules)
                        assert tuple(real) == expected and (n, s, swap) == (
                            clears,
                            spin,
                            swapped,
                        )
                        assert score(n, spin, not any(real), 4, -1)[0] == (
                            bank,
                            combo,
                            attack,
                        )
                        _, footprint = landing(shaped, placed, keys[swapped:], rules)
                        compact = native.score_mask(board, placed, rot, col, row, spin)
                        expect = (
                            FULL
                            if bank < 4 or min(y for y, _ in footprint) < 34
                            else mask(real)
                        )
                        assert compact == expect
                        stats["scored_native_keys"] += 1
                        stats["held_keys"] += bool(swapped)
                        stats["spinning_keys"] += bool(spin)
                        if bank < 4 or died:
                            continue
                        if depth == 1 and not any(real):
                            words |= 1 << (placed - 1)
                        if depth == 2:
                            endings = ending.get(mask(real), 0)
                            for p in KINDS:
                                if endings & (1 << (p - 1)):
                                    words |= 1 << ((p - 1) * 7 + placed - 1)
                assert words == physical.get((board, depth), 0)
                if depth == 1:
                    ending[board] = words
                stats[f"depth{depth}_boards"] += 1
                stats[f"depth{depth}_physical_words"] += words.bit_count()
    return stats


def source_cases(sources, excluded):
    used = set(excluded)
    for source in sources:
        assert not used.intersection(source["seeds"])
        used.update(source["seeds"])
        for game in source["selected"]:
            trace = game["trajectory"]
            for h in (4, 6):
                options = []
                for i in range(1, len(trace) - h + 1):
                    before, route = trace[i - 1], trace[i : i + h]
                    bank, _ = before["effect"][:2]
                    if bank < 4 or not any(before["board"]) or any(route[-1]["board"]):
                        continue
                    if not trace[i]["pieces_before"][1] or any(
                        e["effect"][0] < bank or e["effect"][4] for e in route
                    ):
                        continue
                    credit = (
                        sum(e["effect"][3] for e in route)
                        + payable(route[-1]["effect"][0])
                        - payable(bank)
                    )
                    options.append((i, credit))

                def rank(row):
                    return sha256(
                        f"terminal-index-audit-v1/{game['seed']}/{h}/{row[0]}".encode()
                    ).digest()

                for i, credit in sorted(options, key=rank)[:4]:
                    yield game, h, i, credit


def check_gates(handle, height, board, raw, hand, keys, rules, stats):
    for at, key in enumerate(keys):
        left = len(keys) - at
        active = raw[at]
        cells = sum(r.bit_count() for r in board)
        future = [*raw[at + 1 : at + 4], 0, 0, 0][:3]
        compact = not any(board[:-height]) and cells + 4 * left <= 10 * height
        if 1 <= left <= 3:
            assert handle.audited_terminal(
                BOARD(*board), active, hand, cells, left, PREVIEW(*future)
            )
            stats[f"H{height}_terminal{left}"] += 1
        after, _, _, swap = move_board(board, active, hand, key, rules)
        held = active if swap else hand
        if left == 4:
            played = hand if swap else active
            assert handle.audited_prefix(
                BOARD(*board), played, held, cells, PREVIEW(*future)
            )
            stats[f"H{height}_prefix"] += 1
            stats[f"H{height}_prefix_in_domain"] += compact
        stats["actual_hold_moves"] += bool(swap)
        stats["actual_repeated_active_hold"] += active == hand
        board, hand = after, held
    assert not any(board)


def verify_actual(index, cache, standalone, probes, cases, rules):
    solvers = {"strict": ColumnPC(standalone)}
    tables = {}
    for h in (4, 6):
        clone = cache / f"tested_stream{h}.so"
        copyfile(index / "stream6.so", clone)
        tables[h] = install(
            clone,
            index,
            fold_bits=22,
            stream=index / f"physical{h}-b22.bin",
            physical=True,
        )
        solvers[h] = ColumnPC(clone)
    stats = Counter()
    arena = core()
    rows_checked = []
    for game, locks, i, credit in cases:
        trace = game["trajectory"]
        board = trace[i - 1]["board"]
        bank, combo = trace[i - 1]["effect"][:2]
        active, hold, *preview = trace[i]["pieces_before"]
        raw = (active, *preview[: locks - 1])
        factual = [tuple(lock_keys(e["keys"])) for e in trace[i : i + locks]]
        for height, (native, _) in probes.items():
            check_gates(native, height, board, raw, hold, factual, rules, stats)
        found = {}
        for name, solver in solvers.items():
            r = solver.solve(
                board,
                raw,
                hold,
                bank,
                combo,
                locks=locks,
                min_credit=credit,
                deadline=perf_counter() + 1.0,
                max_nodes=10_000_000,
            )
            assert r.plan is not None, (game["seed"], locks, i, name, r.status)
            found[name] = dict(
                status=r.status,
                credit=r.best_credit,
                keys=[step.keys for step in r.plan.steps],
            )
        assert found["strict"] == found[4] == found[6]
        keys = found["strict"]["keys"]
        for height, (native, _) in probes.items():
            check_gates(native, height, board, raw, hold, keys, rules, stats)
        outcome = real_replay(game, i, keys, rules, arena)
        assert not any(outcome[-1]["board"]) and not any(
            a["break_bank"] for a in outcome
        )
        assert found["strict"]["credit"] == sum(
            a["effect"][3] for a in outcome
        ) + payable(outcome[-1]["effect"][0]) - payable(bank)
        stats.update(source_prefix_keys=i, solution_keys=len(keys))
        rows_checked.append(
            dict(
                seed=game["seed"],
                lock=i + 1,
                locks=locks,
                target=credit,
                **found["strict"],
            )
        )
    assert tables
    return dict(counts=stats, cases=rows_checked)


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("index", "cache", "standalone", "reserved", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=False)
    source = tuple(json.loads(path.read_bytes()) for path in args.sources)
    excluded = json.loads(args.reserved.read_bytes())["seeds"]
    proof = probes(args.cache, args.index)
    native, _ = proof[6]
    rules, engine = shapes_and_kicks(), load_rollout()
    result = dict(
        hashes={
            path.name: digest(path)
            for path in (args.standalone, args.reserved, *args.sources)
        },
        hold=held_words(native),
        physical=verify_physical(args.index, native, engine, rules),
        actual=verify_actual(
            args.index,
            args.cache,
            args.standalone,
            proof,
            source_cases(source, excluded),
            rules,
        ),
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
