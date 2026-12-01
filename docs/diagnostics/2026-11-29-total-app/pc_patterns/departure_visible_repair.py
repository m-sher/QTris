"""Test general six-lock repairs when the public cycle graph loses its target."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from visible_survival_audit import core, real_replay


def diagnostic(game, root, solver, rules, env):
    index = root["lock"] - 1 + 4
    trace = game["trajectory"]
    orig = trace[index - 5]["effect"][0]
    bank, combo = trace[index - 1]["effect"][:2]
    sunk = (
        sum(e["effect"][3] for e in trace[index - 4 : index])
        + payable(bank)
        - payable(orig)
    )
    before = trace[index - 1]["board"]
    active, hand, *pv = trace[index]["pieces_before"]
    shown = (active, *pv)
    end = trace[index + 5]
    result = dict(
        lock=root["lock"],
        sunk=sunk,
        reason=trace[index]["decision_reason"],
        terminal_cells=sum(v.bit_count() for v in end["board"]),
        factual_credit=root["credit"],
        factual_hold=end["pieces_after"][1],
        factual_bank=end["effect"][0],
        factual_combo=end["effect"][1],
        trials=[],
    )
    for target in (max(0, 12 - sunk), 0):
        if result["trials"] and result["trials"][-1]["status"] == "no_completion":
            break
        for ms in (30, 300):
            r = solver.solve(
                before,
                shown,
                hand,
                bank,
                combo,
                locks=6,
                deadline=perf_counter() + ms / 1000,
                min_credit=target,
                max_nodes=3000000,
            )
            trial = dict(
                target=target, ms=ms, status=r.status, nodes=r.nodes, best=r.best_credit
            )
            result["trials"].append(trial)
            if r.plan:
                keys = [s.keys for s in r.plan.steps]
                rows = real_replay(game, index, keys, rules, env)
                for exp, actual in zip(r.plan.steps, rows, strict=True):
                    assert (
                        list(exp.board),
                        exp.hold,
                        [exp.bank, exp.combo, exp.lines, exp.attack, 0],
                    ) == (actual["board"], actual["hold"], actual["effect"])
                trial.update(
                    keys=keys,
                    credit=sunk + r.plan.credit,
                    end_hand=r.plan.steps[-1].hold,
                    bank=r.plan.steps[-1].bank,
                    combo=r.plan.steps[-1].combo,
                )
                return result
            if r.status not in ("deadline", "nodes"):
                break
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("departures", "source", "library", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    hashes = {
        k: sha256(getattr(args, k).read_bytes()).hexdigest()
        for k in ("departures", "source", "library")
    }
    dep = json.loads(args.departures.read_bytes())
    src = json.loads(args.source.read_bytes())
    assert hashes["source"] == dep["source"]
    solver = ColumnPC(args.library)
    result = dict(inputs=hashes, arms={})
    rules, env = shapes_and_kicks(), core()
    for arm, games in dep["arms"].items():
        out = result["arms"][arm] = []
        for g, record in zip(src[arm], games, strict=True):
            assert g["seed"] == record["seed"]
            rows = []
            for r in record["roots"]:
                tick = next((c for c in r["choices"] if c["depth"] == 4), None)
                if tick and Fraction(tick["best"]):
                    continue
                rows.append(diagnostic(g, r, solver, rules, env))
            out.append(dict(seed=g["seed"], roots=rows))
            print(
                arm,
                g["seed"],
                len(rows),
                sum("keys" in v["trials"][-1] for v in rows),
                flush=True,
            )
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
