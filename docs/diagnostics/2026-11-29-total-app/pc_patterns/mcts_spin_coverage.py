"""Count preserving scoring classes omitted by the legacy MCTS root enumerator."""

import argparse
from collections import Counter
from ctypes import CDLL, POINTER, byref, c_bool, c_double, c_int, c_void_p
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_audit import payable, shapes_and_kicks
from known_book_keycheck import core
from visible_survival_audit import LockPath, place, real_replay


HERE = Path(__file__).resolve().parents[1]
PANEL = ("dev08", "rep08", "long512_08")


def consequence(board, bank, combo, piece, swap, move, shapes):
    rot, norm_col, row, spin = map(int, move[:4])
    shape = shapes[piece][rot]
    col = norm_col - min(x for _, x in shape)
    cells = tuple((row + y, col + x) for y, x in shape)
    after, (next_bank, new_combo, rows, attack) = place(board, cells, spin, bank, combo)
    if rows and next_bank > bank:
        net = attack + payable(next_bank) - payable(bank)
        return swap, after, rows, net


def census(lib, games, rules):
    exact = lib.enumerate_lock_paths_c
    exact.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_bool,
        c_bool,
        c_int,
        POINTER(LockPath),
    ]
    exact.restype = c_int
    legacy = lib.find_unique_placements_c
    legacy.argtypes = [c_void_p, *[c_int] * 8, *[c_void_p] * 5]
    legacy.restype = c_int
    add = lib.probe_complete_root
    add.argtypes = [c_void_p, *[c_int] * 5, c_void_p, POINTER(c_double)]
    add.restype = c_int
    hold_paths = (LockPath * 6400)()
    buffers = [np.zeros(512, dtype=np.int32) for _ in range(4)]
    output = np.zeros((64, 5), np.int32)
    timing = c_double()
    stats = Counter()
    witnesses = []
    times = []
    environment = core()
    shapes = rules[0]
    for game in games:
        board = (0,) * 40
        bank = combo = -1
        for i, event in enumerate(game["trajectory"]):
            if bank >= 4 and any(board) and event["decision_reason"] == "anytime_mcts":
                stats["roots"] += 1
                active, hold, preview = event["pieces_before"][:3]
                assert hold
                native = np.array(board, dtype=np.uint16)
                capped, full, reachable = {}, {}, {}
                for swap in range(2 if active != hold else 1):
                    piece = hold if swap else active
                    count = legacy(
                        native.ctypes.data,
                        40,
                        piece,
                        17,
                        3,
                        0,
                        15,
                        swap,
                        512,
                        *(b.ctypes.data for b in buffers),
                        None,
                    )
                    exact_count = exact(
                        native.ctypes.data,
                        piece,
                        17,
                        3,
                        swap,
                        False,
                        len(hold_paths),
                        hold_paths,
                    )
                    assert exact_count >= 0
                    for k, row in enumerate(
                        zip(*(b[:count] for b in buffers), strict=True)
                    ):
                        effect = consequence(
                            board, bank, combo, piece, swap, row, shapes
                        )
                        if effect:
                            full[effect] = row
                            if k < 64:
                                capped[effect] = row
                    for path in hold_paths[:exact_count]:
                        row = path.rotation, path.column, path.row, path.spin
                        effect = consequence(
                            board, bank, combo, piece, swap, row, shapes
                        )
                        if effect:
                            reachable[effect] = tuple(path.keys[: path.length])
                n_added = add(
                    native.ctypes.data,
                    active,
                    hold,
                    preview,
                    bank,
                    combo,
                    output.ctypes.data,
                    byref(timing),
                )
                times.append(timing.value * 1e6)
                added = {
                    consequence(
                        board,
                        bank,
                        combo,
                        hold if row[0] else active,
                        row[0],
                        row[1:],
                        shapes,
                    )
                    for row in output[:n_added]
                }
                max_new = max((row[3] for row in reachable), default=0)
                max_old = max((row[3] for row in capped), default=0)
                missing = reachable.keys() - capped.keys()
                higher_same_rows = [
                    row
                    for row in missing
                    if row[3]
                    > max((old[3] for old in capped if row[2] == old[2]), default=0)
                ]
                stats.update(
                    roots_missing_build=bool(missing),
                    missed_build_classes=len(missing),
                    roots_missing_better_same_rows=bool(higher_same_rows),
                    roots_missing_top_build=max_new > max_old,
                    roots_missing_any_available_build=max_new > 0 and max_old == 0,
                    missed_even_without_64_cap=len(reachable.keys() - full.keys()),
                    legacy_outside_exact=len(capped.keys() - reachable.keys()),
                    roots_with_supplement=bool(n_added),
                    recovered_classes=n_added,
                )
                assert added <= missing
                if higher_same_rows:
                    row = max(higher_same_rows, key=lambda item: (item[3], item[2]))
                    keys = reachable[row]
                    (replay,) = real_replay(game, i, [keys], rules, environment)
                    after_bank, _, lines, generated, ended = replay["effect"]
                    assert replay["board"] == list(row[1])
                    assert not ended and after_bank == bank + 1 and lines == row[2]
                    assert generated + payable(after_bank) - payable(bank) == row[3]
                    witnesses.append(
                        dict(
                            seed=game["seed"],
                            lock=i + 1,
                            keys=keys,
                            prior_bank=bank,
                            generated=generated,
                            new_bank=after_bank,
                            rows=lines,
                            recovered=row in added,
                        )
                    )
            board = tuple(event["board"])
            bank, combo = event["effect"][:2]
    return dict(
        counts=dict(stats),
        witnesses=witnesses,
        supplement_microseconds=dict(
            zip(
                ("median", "p95", "max"),
                np.quantile(times, (0.5, 0.95, 1)).tolist(),
                strict=True,
            )
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lib = CDLL(str(args.library.resolve()))
    rules = shapes_and_kicks()
    results = {}
    for panel in PANEL:
        source = HERE / f"public_finish_retile_closed2649_{panel}.json"
        data = source.read_bytes()
        start = perf_counter()
        results[panel] = census(lib, json.loads(data)["episodes"], rules)
        results[panel]["source_sha256"] = sha256(data).hexdigest()
        print(
            panel,
            results[panel]["counts"],
            round(perf_counter() - start, 2),
            flush=True,
        )
    with args.output.open("x") as output:
        json.dump(results, output, separators=(",", ":"))


if __name__ == "__main__":
    main()
