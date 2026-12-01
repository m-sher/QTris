"""Check terminal-word coding, geometry formats, and strict solver boundary cases."""

from argparse import ArgumentParser
from collections import Counter
import ctypes
from itertools import product
import json
from pathlib import Path
import re
from subprocess import run
import sys
from time import perf_counter

import numpy as np

from chain_audit import blocked, landing, score, shapes_and_kicks
from column_pc_repair import ColumnPC
from pc10_early_pc5 import replay
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_index_benchmark import digest, install
from terminal_tsd_pc2 import rows
from visible_survival_audit import core

P = Path(__file__).resolve().parent
ENGINE = Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv"
KINDS = tuple(range(1, 8))


def shape_tables(rules):
    source = (P / "reverse_pc.cpp").read_text()
    decl = source.partition("constexpr int shapes[7][4][4] = {")[2].split("};", 1)[0]
    masks = np.array(list(map(int, re.findall(r"\d+", decl)))).reshape(7, 4, 4)
    for p in KINDS:
        for rot in range(4):
            cells = {
                (r, c)
                for r, mask in enumerate(masks[p - 1, rot])
                for c in range(4)
                if mask & (1 << c)
            }
            assert cells == set(rules[0][p][rot])
    return len(KINDS) * 4


def binary_rows(folder):
    counts = {}
    width = np.array((0, 1, 7, 43), dtype=np.int64)
    unused_bits = np.array((0, 0x80, 0xFE, 0x80), dtype=np.uint8)
    population = np.array([n.bit_count() for n in range(1024)], dtype=np.int16)
    for max_depth, height in ((2, 6), (3, 4)):
        data = np.memmap(
            folder / f"compact{max_depth}",
            mode="r",
            dtype=[("board", "<u8"), ("depth", "u1"), ("meta", "u1", 3)],
        )
        words = np.memmap(folder / f"compactwords{max_depth}", mode="r", dtype=np.uint8)
        assert (data["board"][1:] > data["board"][:-1]).all()
        counter = Counter()
        byte = 0
        for offset in range(0, len(data), 65536):
            layer = data[offset : offset + 65536]
            d, board = layer["depth"], layer["board"]
            assert ((0 < d) & (d <= max_depth)).all()
            assert ((0 < board) & (board < 1 << (10 * height))).all()
            total = np.zeros(len(d), dtype=np.int16)
            empty_below = np.zeros(len(d), dtype=bool)
            for y in range(height):
                row = (board >> (10 * y)) & 1023
                assert not (row == 1023).any()
                assert not (empty_below & (row != 0)).any()
                empty_below |= row == 0
                total += population[row]
            assert ((total + 4 * d) % 10 == 0).all()
            offsets = byte + np.cumsum(width[d])
            assert not (words[offsets - 1] & unused_bits[d]).any()
            byte = int(offsets[-1])
            counter.update({i: int((d == i).sum()) for i in range(1, max_depth + 1)})
        assert words.size == byte
        counts[max_depth] = dict(records=counter, words_bytes=byte)
    return counts


def legal_words(raw, hold):
    states = {((), hold)}
    for next_piece in raw:
        states = {
            (prefix + (played,), reserve)
            for prefix, prior_hold in states
            for played, reserve in ((next_piece, prior_hold), (prior_hold, next_piece))
        }
    return {word for word, _ in states}


def probe_header(cache):
    code = cache / "terminal_word_probe.c"
    library = cache / "terminal_word_probe.so"
    code.write_text("""#include <stdbool.h>
#define BOARD_ROWS 40
#define BOARD_COLS 10
#include "column_terminal_index.h"

bool check_word(const uint8_t *word, const int32_t *preview, int hand, int left, int active) {
    return terminal_word(word, preview, hand, left, active, 0, 1);
}

bool check_board(const uint16_t *board, int active, int hand, int cells, int left,
                 const int32_t *preview) {
    return terminal_possible(board, active, hand, cells, left, preview);
}
""")
    run(
        [
            "cc",
            "-std=c99",
            "-O3",
            "-fPIC",
            "-shared",
            "-I",
            str(P),
            str(code),
            "-o",
            str(library),
        ],
        check=True,
    )
    return ctypes.CDLL(str(library.resolve()))


def validate_words(lib):
    test = lib.check_word
    test.argtypes = (
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    )
    test.restype = ctypes.c_bool
    n = 0
    for depth in range(1, 4):
        bits = (ctypes.c_uint8 * 43)()
        code = [
            sum((p - 1) * 7**i for i, p in enumerate(seq))
            for seq in product(KINDS, repeat=depth)
        ]
        word_codes = dict(zip(product(KINDS, repeat=depth), code, strict=True))
        for raw in product(KINDS, repeat=depth):
            preview = (ctypes.c_int32 * 2)(*raw[1:])
            for hold in KINDS:
                legal = {word_codes[w] for w in legal_words(raw, hold)}
                for value in code:
                    byte, bit = divmod(value, 8)
                    bits[byte] = 1 << bit
                    assert test(bits, preview, hold, depth, raw[0]) == (value in legal)
                    bits[byte] = 0
                    n += 1
    return n


def compile_guarded(cache):
    path = cache / "column_pc_repair_strict.c"
    origin = P / path.name
    path.write_bytes(origin.read_bytes())
    run(
        ["patch", "--batch", str(path), str(P / "column_terminal_index.patch")],
        check=True,
        capture_output=True,
    )
    code = path.read_text().replace(
        '"../../../../tetrisenv/TetrisEnv/b2b_search.c"',
        f'"{ENGINE / "b2b_search.c"}"',
    )
    path.write_text(code)
    output = cache / "source_guarded.so"
    run(
        [
            "cc",
            "-std=c99",
            "-O3",
            "-shared",
            "-fPIC",
            "-fopenmp",
            "-I",
            str(P),
            str(path),
            str(ENGINE / "pathfinder.c"),
            "-lm",
            "-o",
            str(output),
        ],
        check=True,
    )
    return output


def bypass(lib):
    one = (ctypes.c_uint64 * 1)(0)
    bits = (ctypes.c_uint8 * 43)()
    lib.terminal_index_set.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    lib.terminal_index_set(3, 4, 1, one, bits)
    check = lib.check_board
    check.argtypes = (
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    )
    check.restype = ctypes.c_bool
    # An empty table makes every indexed board fail.
    records = (
        ("contiguous", [255, 1021, 1021, 3], 1, False),
        ("row_gap", [255, 0, 1021, 1021, 3], 1, True),
        ("empty_hand", [255, 1021, 1021, 3], 0, True),
        ("five_total_rows", [3, 511, 511, 511, 511], 1, True),
        ("full_row", [255, 1023, 1021], 1, True),
    )
    output = {}
    for name, compact, held, expected in records:
        b = (ctypes.c_uint16 * 40)(*([0] * (40 - len(compact)) + compact))
        z = check(
            b,
            1,
            held,
            sum(x.bit_count() for x in compact),
            3,
            (ctypes.c_int32 * 2)(1, 2),
        )
        assert z == expected
        output[name] = z
    return output


def long_kick(rules):
    board = [0] * 32 + [4, 0, 10, 1017, 8, 4, 0, 0]
    native = load_rollout().enumerate([board], [(6, 0, 1, 2, 3, 4, 5)], [4], [-1])
    for i, descriptor in enumerate(native.moves):
        if descriptor[0] or descriptor[-1] != 2:
            continue
        keys = [int(k) for k in native.keys[i] if k != 11]
        (rot, x, y, spin), _ = landing(board, 6, keys, rules)
        x -= min(i for _, i in rules[0][6][rot])
        hits = [
            blocked(board, y + a, x + b) for a, b in ((0, 0), (0, 2), (2, 2), (2, 0))
        ]
        if spin == 2 and hits[rot] + hits[(rot + 1) % 4] == 1:
            after, lines, _, _ = move_board(board, 6, 6, keys, rules)
            (bank, combo, generated), _, _ = score(lines, spin, not any(after), 4, -1)
            assert native.effects[i].tolist() == [bank, combo, lines, generated, 0]
            raw = known_supply((6, 3))
            step = dict(
                keys=keys, board=after, effect=native.effects[i].tolist(), hold=0
            )
            assert (
                replay(core(), 1, (raw[:6], 0, 0, 4, -1), raw, [step], board, rules)
                == 1
            )
            return dict(
                keys=keys, front=1, filled_corners=sum(hits), generated=generated
            )
    raise RuntimeError("No long-kick witness found")


def known_supply(sequence):
    for initial in range(1, 128):
        left = initial
        for p in sequence:
            if not left:
                left = 127
            if not left & (1 << (p - 1)):
                break
            left ^= 1 << (p - 1)
        else:
            raw = list(sequence)
            while len(raw) < 18:
                left = left or 127
                p = (left & -left).bit_length()
                left ^= 1 << (p - 1)
                raw.append(p)
            return raw
    raise ValueError("Invalid public sequence in fixture")


def fixtures(folder, rules, fresh):
    loaded = [
        install(folder / f"{s}.so", folder, 3 if s == "guarded" else 2)
        for s in ("filtered", "guarded")
    ]
    solvers = {
        s: ColumnPC(folder / f"{s}.so") for s in ("control", "filtered", "guarded")
    }
    loaded.append(install(fresh, folder, 2))
    solvers["fresh"] = ColumnPC(fresh)
    env = core()
    route = json.loads((P / "terminal_tsd_pc2_01.json").read_bytes())["routes"][0]
    rows2 = [0] * 38 + [1008] * 2
    specs = (
        ("inactive_bank", rows2, (1, 1), 1, -1, 2, 0),
        ("protect_active_bank", rows2, (1, 1), 1, 0, 2, 0),
        ("extra_draw_empty_hold", rows2, (2, 4, 4), 0, 4, 2, 7),
        ("exact_draw_empty_hold", rows2, (4, 4), 0, 4, 2, 7),
        (
            "five_rows_at_depth_three",
            [0] * 35 + [3, 511, 511, 511, 511],
            (1, 1, 2),
            1,
            4,
            3,
            13,
        ),
        (
            "full_t_and_pc",
            rows(route["before"]),
            (6, route["piece"]),
            route["piece"],
            4,
            2,
            13,
        ),
        ("malformed_full_row", [0] * 38 + [1008, 1023], (1,), 1, 4, 1, 0),
    )
    output = {}
    for label, board, supply, held, bank, horizon, minimum in specs:
        record = {}
        for name, solver in solvers.items():
            r = solver.solve(
                board,
                supply,
                held,
                bank,
                -1,
                locks=horizon,
                min_credit=minimum,
                deadline=perf_counter() + 1,
            )
            record[name] = dict(status=r.status, credit=r.best_credit)
            if r.plan:
                steps = list(r.plan.steps)
                record[name]["keys"] = [s.keys for s in steps]
                assert (
                    replay(
                        env,
                        1,
                        (known_supply(supply)[:6], 0, held, bank, -1),
                        known_supply(supply),
                        [
                            dict(
                                keys=s.keys,
                                board=s.board,
                                effect=[s.bank, s.combo, s.lines, s.attack, 0],
                                hold=s.hold,
                            )
                            for s in steps
                        ],
                        board,
                        rules,
                    )
                    == horizon
                )
        assert record["control"] == record["guarded"] or label == "malformed_full_row"
        assert record["control"] == record["fresh"]
        output[label] = record
    assert output["inactive_bank"]["filtered"]["status"] == "no_completion"
    assert output["extra_draw_empty_hold"]["guarded"]["keys"][0][0] == 1
    assert output["exact_draw_empty_hold"]["guarded"]["keys"][0][0] != 1
    assert all(
        not hasattr(s, "_solve_wild") or s._solve_wild is None for s in solvers.values()
    )
    assert loaded
    return dict(search=output, independent_long_kick=long_kick(rules))


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("folder", "cache", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    args.cache.mkdir(parents=True, exist_ok=True)
    rules = shapes_and_kicks()
    lib = probe_header(args.cache)
    result = dict(
        header_sha256=digest(P / "column_terminal_index.h"),
        native_shapes=shape_tables(rules),
        binary_geometry=binary_rows(args.folder),
        checked_word_queries=validate_words(lib),
        bypasses=bypass(lib),
        fixtures=fixtures(args.folder, rules, fresh := compile_guarded(args.cache)),
        fresh_guarded_sha256=digest(fresh),
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
