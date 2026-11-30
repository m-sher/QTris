"""Attribute attack to perfect-clear locks using the executed keys and pre-rise board."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pc_patterns.chain_audit import FULL, landing, payable, score, shapes_and_kicks


def ledger(game, rules):
    rows = [0] * 40
    bank = combo = -1
    counts = Counter()
    for r in game["trajectory"]:
        keys = r["keys"][: r["keys"].index(10) + 1]
        active, held, next_piece = r["pieces_before"][:3]
        swap = keys[0] == 1
        pose, cells = landing(
            rows, (held or next_piece) if swap else active, keys[int(swap) :], rules
        )
        for y, x in cells:
            rows[y] |= 1 << x
        n = rows.count(FULL)
        after = [0] * n + [r for r in rows if r != FULL]
        pc = bool(n and not any(after))
        (b, c, a), _, difficult = score(n, pose[-1], pc, bank, combo)
        if [b, c, n, a] != r["effect"][:4]:
            raise ValueError(
                (game["seed"], counts["locks"] + 1, r["effect"], [b, c, n, a])
            )
        pushed = r.get("pressure", {}).get("pushed", 0)
        kept = len(after) - pushed
        if (
            (pushed and n)
            or after[pushed:] != r["board"][:kept]
            or any(row.bit_count() != 9 for row in r["board"][kept:])
        ):
            raise ValueError((game["seed"], counts["locks"] + 1, "post-lock board"))
        counts["locks"] += 1
        counts["attack"] += a
        counts["productive"] += a if difficult else 0
        if pc:
            counts["pcs"] += 1
            counts["on_pc"] += a
            plain, _, would_keep = score(n, pose[-1], False, bank, combo)
            counts["pc_only_difficult"] += not would_keep
            # The comparison retains the actual B2B history through this lock.
            no_pc_attack_before_surge = plain[2] - (
                payable(bank) if not would_keep else 0
            )
            counts["pc_scoring_premium"] += a - no_pc_attack_before_surge
        rows = list(r["board"])
        bank, combo = b, c
    if counts["attack"] != game["realized_attack"] or counts["locks"] != game["locks"]:
        raise ValueError("Per-lock sums differ from controller report")
    counts["payable"] = game["cashable_terminal_surge_potential"] or 0
    counts["censored"] = int(game["censored"])
    return dict(counts)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    args = p.parse_args()
    rules = shapes_and_kicks()
    data = {}
    for source in args.sources:
        payload = source.read_bytes()
        run = json.loads(payload)
        rows = {r["seed"]: ledger(r, rules) for r in run["episodes"]}
        total = sum((Counter(s) for s in rows.values()), Counter())
        data[source.name] = dict(
            sha256=sha256(payload).hexdigest(), totals=dict(total), seeds=rows
        )
        print(source.name, dict(total), flush=True)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
