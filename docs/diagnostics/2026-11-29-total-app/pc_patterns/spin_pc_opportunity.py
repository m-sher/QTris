"""Check full-T then PC geometry against recorded public play and the visible supply."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
from pc_leaf_opportunity import RECORD

WIDTH = {2: 7, 3: 43}


def public_orders(draws, held):
    states = {(0, held)}
    for offset, active in enumerate(draws):
        weight = 7**offset
        states = {
            (code + (piece - 1) * weight, remaining)
            for code, reserve in states
            for piece, remaining in ((active, reserve), (reserve, active))
        }
    return {code for code, _ in states}


def audit(table, recipes, reports):
    entries = np.memmap(table, mode="r", dtype=RECORD)
    keys = np.ascontiguousarray(entries["key"])
    assert np.all(keys[1:] > keys[:-1]) and set(np.unique(entries["depth"])) == {2, 3}
    offsets = np.empty(len(keys) + 1, np.int64)
    offsets[0] = 0
    np.cumsum(np.where(entries["depth"] == 2, 7, 43), out=offsets[1:])
    raw = np.memmap(recipes, mode="r", dtype=np.uint8)
    assert offsets[-1] == len(raw)
    for n, width in WIDTH.items():
        allowed = np.zeros(width, np.uint8)
        for seq in product(range(7), repeat=n):
            if 5 in seq:
                code = sum(p * 7**i for i, p in enumerate(seq))
                allowed[code // 8] |= 1 << (code % 8)
        selected = np.flatnonzero(entries["depth"] == n)
        for start in range(0, len(selected), 10000):
            rows = raw[
                offsets[selected[start : start + 10000], None] + np.arange(width)
            ]
            assert np.all((rows & ~allowed) == 0) and np.all(rows.any(axis=1))
    results = {}
    for report in reports:
        counts = Counter()
        for game in json.loads(report.read_text())["arms"]["pc_bridge"]["games"]:
            steps = game["trajectory"]
            for i, s in enumerate(steps):
                if i == 0 or not s["pieces_before"][1]:
                    continue
                prior = steps[i - 1]
                if prior["effect"][0] < 4 or any(prior["board"][:-4]):
                    continue
                key = sum(
                    row << (10 * y)
                    for y, row in enumerate(reversed(prior["board"][-4:]))
                )
                idx = int(np.searchsorted(keys, np.uint64(key)))
                match = idx < len(keys) and int(keys[idx]) == key
                active, hold, *preview = s["pieces_before"]
                for n in WIDTH:
                    suffix = steps[i : i + n]
                    if len(suffix) < n or (key.bit_count() + 4 * n) % 10:
                        continue
                    geometry = match and entries[idx]["depth"] == n
                    compatible = False
                    if geometry:
                        counts["geometry_matches"] += 1
                        codes = public_orders([active, *preview[: n - 1]], hold)
                        compatible = any(
                            raw[offsets[idx] + code // 8] & (1 << (code % 8))
                            for code in codes
                        )
                        counts["public_order_matches"] += int(compatible)
                    full = any(
                        r["effect"][2] and r["move"][4] == 2 and any(r["board"])
                        for r in suffix[:-1]
                    )
                    pc = bool(suffix[-1]["effect"][2]) and not any(suffix[-1]["board"])
                    if full and pc:
                        counts["played_full_t_then_pc"] += 1
                        counts["played_with_public_match"] += int(compatible)
                    if compatible:
                        counts["public_matches_played_pc"] += int(pc)
                        counts["public_matches_played_full_t"] += int(full)
        results[report.stem] = dict(counts)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("recipes", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps(audit(args.table, args.recipes, args.reports), indent=2))
