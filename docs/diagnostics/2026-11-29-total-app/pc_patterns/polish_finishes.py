"""Seek a higher-paying public route to an already certified empty-board handoff."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from column_pc_repair import ColumnPC
from empirical_cycle_certificate import D, core, shapes_and_kicks
from pc10_early_pc5 import replay
from replayed_finish import PANELS


def improve(solver, board, queue, hand, bank, combo, baseline, deadline):
    generated, levels, last_combo, last_hold, size = baseline
    result = solver.solve(
        board,
        queue,
        hand,
        bank,
        combo,
        locks=size,
        deadline=deadline,
        min_credit=generated + levels + 1,
    )
    plan = result.plan
    if plan is None:
        return None, result.status
    last = plan.steps[-1]
    if (
        last.hold != last_hold
        or last.combo < last_combo
        or plan.generated < generated
        or plan.payable_delta < levels
    ):
        return None, "different_handoff"
    return plan, "improved"


def panel(games, solver, env, rules, seconds, include_book):
    counts = Counter()
    changes = []
    for g in games:
        t = g["trajectory"]
        attempts = [("finisher", a) for a in g["book"]["fallback_finishes"]]
        if include_book:
            for a in g["book"]["attempts"]:
                if a["mature"] and a["completed"] and a["locks"] == 10:
                    attempts.append(
                        (
                            "book",
                            dict(
                                start=a["start_lock"] + 4,
                                length=6,
                                played=6,
                                completed=True,
                            ),
                        )
                    )
        for source, attempt in attempts:
            counts["attempts"] += 1
            if not attempt["completed"]:
                counts["incomplete"] += 1
                continue
            start = attempt["start"] - 1
            stop = start + attempt["length"]
            segment = t[start:stop]
            if source == "finisher":
                assert all(e["decision_reason"] == "public_pc_finish" for e in segment)
            else:
                assert all(
                    e["decision_reason"] in {"pc_book_warm", "pc_repair"}
                    for e in segment
                )
            assert len(segment) == attempt["played"] and not any(segment[-1]["board"])
            for j in range(start, stop - 1):
                before = t[j - 1]
                board = tuple(before["board"])
                bank, combo = before["effect"][:2]
                active, hand, *q = t[j]["pieces_before"]
                queue = (active, *q)
                end = segment[-1]
                generated = sum(e["effect"][3] for e in t[j:stop])
                levels = end["effect"][0] - bank
                endpoint = (
                    generated,
                    levels,
                    end["effect"][1],
                    end["pieces_after"][1],
                    stop - j,
                )
                assert (
                    bank >= 4
                    and hand
                    and (
                        source == "book"
                        or j != start
                        or generated + levels == attempt["credit"]
                    )
                )
                plan, status = improve(
                    solver,
                    board,
                    queue,
                    hand,
                    bank,
                    combo,
                    endpoint,
                    perf_counter() + seconds,
                )
                counts[status] += 1
                counts[source + "_queries"] += 1
                if plan is None:
                    continue
                steps = [
                    dict(
                        keys=s.keys,
                        board=list(s.board),
                        hold=s.hold,
                        effect=[s.bank, s.combo, s.lines, s.attack, 0],
                    )
                    for s in plan.steps
                ]
                raw = queue + tuple(e["pieces_after"][-1] for e in t[j:stop])
                assert replay(
                    env,
                    g["seed"],
                    (queue, 0, hand, bank, combo),
                    raw,
                    steps,
                    board,
                    rules,
                ) == len(steps)
                changes.append(
                    dict(
                        seed=g["seed"],
                        lock=j + 1,
                        entry=start + 1,
                        source=source,
                        length=len(steps),
                        generated_gain=plan.generated - generated,
                        bank_gain=plan.payable_delta - levels,
                        keys=[s["keys"] for s in steps],
                    )
                )
                break
    return dict(counts=counts, changes=changes)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ms", type=float, default=4)
    p.add_argument("--include-book", action="store_true")
    args = p.parse_args()
    digest = sha256(args.library.read_bytes()).hexdigest()
    anchor = json.loads((D / "public_finish_retile_closed2649_dev08.json").read_bytes())
    assert digest == anchor["repair_library_sha256"]
    env, rules = core(), shapes_and_kicks()
    solver = ColumnPC(args.library)
    out = dict(
        library_sha256=digest, ms=args.ms, include_book=args.include_book, panels={}
    )
    for n in PANELS:
        raw = (D / (n + ".json")).read_bytes()
        d = json.loads(raw)
        fingerprint = sha256(raw).hexdigest()
        assert (
            fingerprint
            == json.loads((D / (n + "_verified.json")).read_bytes())["source_sha256"]
        )
        out["panels"][n] = dict(
            sha256=fingerprint,
            **panel(
                d["selected"], solver, env, rules, args.ms / 1000, args.include_book
            ),
        )
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
