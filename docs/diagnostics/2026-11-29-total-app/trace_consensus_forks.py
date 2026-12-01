"""Find repeated clean-game branches with a consistent subsequent credit advantage."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from timed_trace_envelope import GROUPS, ledger_sources


H = 32
PANELS = ("dev192", "rep192", "long512")


def end_state(event):
    b, combo, _, attack, death = event["effect"]
    return tuple(event["board"]), event["pieces_after"][1], b, combo, attack, death


def collect(group, seed, games):
    from chain_audit import payable
    from mcts_pc_options import lock_keys

    name, ref_arm, cap = GROUPS[group]
    baseline = next(g for f, a, g in games if (f, a) == (name, ref_arm))
    index = defaultdict(lambda: defaultdict(dict))
    actual = {}
    for file, arm, g in games:
        path = g["trajectory"]
        cursor = 0
        for i, e in enumerate(path[:cap]):
            old_cursor = cursor
            cursor += 1 + int(e["keys"][0] == 1 and e["pieces_before"][1] == 0)
            if (
                not i
                or i + H > min(cap, len(path))
                or not e["decision_reason"].startswith("anytime_")
            ):
                continue
            before = path[i - 1]
            bank, combo = before["effect"][:2]
            if bank < 4 or not any(before["board"]) or not e["pieces_before"][1]:
                continue
            window = path[i : i + H]
            if any(x["effect"][0] < bank or x["effect"][4] for x in window):
                continue
            if not all(isfinite(t) and 0 <= t <= 100 for t in g["timings"][i : i + H]):
                continue
            root = (
                i,
                old_cursor,
                tuple(before["board"]),
                tuple(e["pieces_before"]),
                bank,
                combo,
            )
            # A physical continuation includes its hold, not just the cleared rows.
            signature = tuple(end_state(x) for x in window)
            move = signature[0]
            credit = (
                sum(x["effect"][3] for x in window)
                + payable(window[-1]["effect"][0])
                - payable(bank)
            )
            final_cells = sum(x.bit_count() for x in window[-1]["board"])
            result = dict(
                keys=lock_keys(e["keys"]),
                credit=credit,
                cells=final_cells,
                adjusted_tenths=10 * credit + 3 * final_cells,
                source=file + "#" + arm,
            )
            index[root][move].setdefault(signature, result)
            if (file, arm) == (name, ref_arm):
                actual[root] = move
    found = []
    counts = Counter()
    for root, chosen in actual.items():
        arms = index[root]
        if len(arms) < 2:
            continue
        counts["disagreements"] += 1
        old = list(arms[chosen].values())
        if len(old) < 2:
            continue
        for move, records in arms.items():
            if move == chosen or len(records) < 2:
                continue
            counts["repeated_alternatives"] += 1
            new = list(records.values())
            raw = min(r["credit"] for r in new) - max(r["credit"] for r in old)
            adjusted = min(r["adjusted_tenths"] for r in new) - max(
                r["adjusted_tenths"] for r in old
            )
            if raw < 2 or adjusted < 10:
                continue
            counts["robust_margins"] += 1
            i = root[0]
            found.append(
                dict(
                    seed=seed,
                    lock=i + 1,
                    panel=group,
                    raw_margin=raw,
                    adjusted_margin=adjusted / 10,
                    chosen_keys=baseline["trajectory"][i]["keys"],
                    alternate_keys=min(
                        (r["keys"] for r in new), key=lambda k: (len(k), k)
                    ),
                    before_board=root[2],
                    pieces=root[3],
                    bank=root[4],
                    combo=root[5],
                    chosen_windows=old,
                    alternate_windows=new,
                )
            )
    found.sort(
        key=lambda r: (
            -min(10 * r["raw_margin"], round(10 * r["adjusted_margin"])),
            -r["raw_margin"],
            r["lock"],
            r["alternate_keys"],
        )
    )
    return dict(seed=seed, counts=counts, roots=found)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    frozen = Path(__file__).with_name("timed_trace_envelope01.json")
    games, sources = ledger_sources(sources=json.loads(frozen.read_bytes())["sources"])
    report = dict(horizon=H, sources=sources, panels={})
    for panel in PANELS:
        rows = [
            collect(g, s, entries) for (g, s), entries in games.items() if g == panel
        ]
        report["panels"][panel] = rows
        print(
            panel,
            [
                sum(g["counts"].get(k, 0) for g in rows)
                for k in ("disagreements", "repeated_alternatives", "robust_margins")
            ],
            [(g["seed"], g["roots"][0]["lock"]) for g in rows if g["roots"]],
        )
    payload = json.dumps(report, separators=(",", ":")).encode() + b"\n"
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
