"""Search every first placement at graph departures, branching on the public last reveal."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import payable, score, shapes_and_kicks
from column_pc_repair import ColumnPC
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_tsd_pc2_public import masks, offers
from visible_survival_audit import core, real_replay


def evaluate(game, entry, mask, solver, engine, rules, env, ms):
    start = entry["lock"] - 1
    i = start + 3
    trace = game["trajectory"]
    before = trace[i - 1]
    pieces = trace[i]["pieces_before"]
    bank, combo = before["effect"][:2]
    sunk = (
        sum(e["effect"][3] for e in trace[start:i])
        + payable(bank)
        - payable(trace[start - 1]["effect"][0])
    )
    draws = tuple(offers(mask))
    arcs = engine.enumerate([before["board"]], [pieces], [bank], [combo])
    fact = trace[i]
    observed = (tuple(fact["board"]), fact["pieces_after"][1], tuple(fact["effect"]))
    candidates = []
    seen = set()
    factual = None
    for j in range(arcs.offsets[-1]):
        effect = tuple(map(int, arcs.effects[j]))
        nb, nc, n, attack, died = effect
        if died or nb < bank:
            continue
        board = tuple(map(int, arcs.boards[j]))
        held = int(arcs.next_pieces[j, 1])
        key = (board, held, effect)
        if key in seen:
            continue
        seen.add(key)
        keys = tuple(lock_keys(arcs.keys[j].tolist()))
        b, lines, spin, swap = move_board(
            before["board"], pieces[0], pieces[1], keys, rules
        )
        assert (
            tuple(b) == board
            and lines == n
            and score(n, spin, not any(b), bank, combo)[0] == (nb, nc, attack)
        )
        assert held == pieces[0 if swap else 1]
        first_credit = attack + payable(nb) - payable(bank)
        branches = {}
        for p in draws:
            answer = solver.solve(
                board,
                (*pieces[2:], p),
                held,
                nb,
                nc,
                locks=6,
                deadline=perf_counter() + ms / 1000,
                min_credit=max(0, 12 - sunk - first_credit),
                max_nodes=2000000,
            )
            row = dict(status=answer.status)
            if answer.plan:
                row.update(
                    keys=[s.keys for s in answer.plan.steps],
                    cycle_credit=sunk + first_credit + answer.plan.credit,
                )
            branches[p] = row
        wins = sum("keys" in b for b in branches.values())
        unknown = sum(b["status"] in ("nodes", "deadline") for b in branches.values())
        record = dict(keys=keys, covered=wins, upper=wins + unknown, branches=branches)
        if key == observed:
            factual = record
        candidates.append(record)
    assert factual is not None
    best = max(candidates, key=lambda r: (r["covered"], r is factual, -len(r["keys"])))
    # The actual seventh piece is available for scoring after the choice.
    actual = trace[i + 1]["pieces_before"][-1]
    assert actual in draws
    checked = []
    for name, chosen in (("factual_first", factual), ("best", best)):
        branch = chosen["branches"][actual]
        if "keys" in branch:
            route = (chosen["keys"], *branch["keys"])
            played = real_replay(game, i, route, rules, env)
            assert not any(played[-1]["board"]) and not any(
                s["break_bank"] for s in played
            )
            credit = (
                sunk
                + sum(s["effect"][3] for s in played)
                + payable(played[-1]["effect"][0])
                - payable(bank)
            )
            assert credit == branch["cycle_credit"] >= 12
            checked.append(name)
    return dict(
        start_lock=entry["lock"],
        lock=i + 1,
        pieces=pieces,
        mask=mask,
        draws=draws,
        sunk=sunk,
        factual_credit=entry["credit"],
        factual_pc=entry["completed"],
        factual_keys=factual["keys"],
        best_keys=best["keys"],
        best_wins=best["covered"],
        factual_wins=factual["covered"],
        factual_upper=factual["upper"],
        upper=max(r["upper"] for r in candidates),
        actual=actual,
        checked=checked,
        candidates=candidates,
    )


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("departures", "source", "library", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--ms", default=50, type=int)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    dep = json.loads(args.departures.read_bytes())
    src = json.loads(args.source.read_bytes())
    hashes = {
        k: sha256(getattr(args, k).read_bytes()).hexdigest()
        for k in ("departures", "source", "library")
    }
    assert hashes["source"] == dep["source"]
    solver, engine = ColumnPC(args.library), load_rollout()
    rules, env = shapes_and_kicks(), core()
    report = dict(inputs=hashes, ms=args.ms, arms={})
    for arm, games in dep["arms"].items():
        out = report["arms"][arm] = []
        for game, source in zip(src[arm], games, strict=True):
            assert game["seed"] == source["seed"]
            stream = tuple(masks(game["trajectory"]))
            for r in source["roots"]:
                graph = next((c for c in r["choices"] if c["depth"] == 3), None)
                if graph is None or Fraction(graph["best"]):
                    continue
                row = evaluate(
                    game, r, stream[r["lock"] + 2], solver, engine, rules, env, args.ms
                )
                break
            else:
                row = None
            out.append(dict(seed=game["seed"], root=row))
            print(
                arm,
                game["seed"],
                [
                    (row[k])
                    for k in (
                        "lock",
                        "factual_wins",
                        "factual_upper",
                        "best_wins",
                        "upper",
                        "actual",
                        "checked",
                    )
                ]
                if row
                else None,
                flush=True,
            )
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
