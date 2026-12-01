"""Find a preserving, fully visible alternative before an observed zero-garbage death."""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import payable, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from pressure_preterminal_audit import Audit, height, living
from retro_reentry import load_rollout


def search(game, start, horizon, engine, preserve):
    trace = game["trajectory"]
    entry = trace[start]["pieces_before"]
    raw = (entry[0], *entry[2:])[:horizon]
    hand = entry[1]
    if not hand or len(raw) != horizon:
        raise ValueError("Rescue requires an occupied hold and only known pieces")
    board = tuple(trace[start - 1]["board"])
    bank, combo = trace[start - 1]["effect"][:2]
    orig = trace[start]
    began = perf_counter()
    expanded = 0

    @cache
    def walk(board, hand, bank, combo, depth, force_first):
        nonlocal expanded
        if depth == len(raw):
            return ()
        expanded += 1
        if expanded > 75000 or perf_counter() - began > 10:
            raise TimeoutError
        active = raw[depth]
        # Enumerating the active and held piece only depends on these two slots.
        supplied = (active, hand, *raw[depth + 1 :]) + (1,) * (
            5 - len(raw[depth + 1 :])
        )
        actions = Audit._actions(engine, board, supplied, bank, combo)
        actions.sort(key=lambda a: (-a.lines, height(a.board), len(a.keys), a.keys))
        for a in actions:
            if (
                (preserve is True or (preserve == "first" and depth == 0))
                and a.bank < bank
            ) or not living(a.board, a.board):
                continue
            after_hold = active if a.keys[0] == 1 else hand
            if force_first and (
                a.board != tuple(orig["board"])
                or after_hold != orig["pieces_after"][1]
                or [a.bank, a.combo, a.lines, a.attack] != orig["effect"][:4]
            ):
                continue
            child = walk(a.board, after_hold, a.bank, a.combo, depth + 1, False)
            if child is not None:
                return (a, *child)
        return None

    outcomes = {}
    for forced in (True, False):
        try:
            route = walk(board, hand, bank, combo, 0, forced)
        except TimeoutError:
            outcomes[forced] = ("unresolved", None)
        else:
            outcomes[forced] = ("witness" if route is not None else "no_path", route)
    return outcomes, expanded, 1000 * (perf_counter() - began)


def replay(game, start, route, rules, env):
    original = game["trajectory"]
    trace = list(original[:start])
    hand = original[start]["pieces_before"][1]
    for i, a in enumerate(route, start):
        before = original[i]["pieces_before"].copy()
        before[1] = hand
        hand = before[0] if a.keys[0] == 1 else hand
        after = original[i]["pieces_after"].copy()
        after[1] = hand
        trace.append(
            dict(
                keys=list(a.keys) + [11] * (15 - len(a.keys)),
                board=list(a.board),
                effect=[a.bank, a.combo, a.lines, a.attack, 0],
                pieces_before=before,
                pieces_after=after,
            )
        )
    earned = sum(e["effect"][3] for e in trace)
    last = trace[-1]["effect"][0]
    amended = dict(
        game,
        own_death=False,
        trajectory=trace,
        locks=len(trace),
        terminal_bank=last,
        realized_attack=earned,
        cashable_terminal_surge_potential=payable(last),
        breaks=sum(
            prev["effect"][0] >= 0 and event["effect"][0] < 0
            for prev, event in zip(trace, trace[1:])
        ),
        censored=False,
    )
    verify_keys(amended, env, rules)
    return dict(
        breaks=amended["breaks"],
        generated=earned,
        payable=payable(last),
        keys=[list(a.keys) for a in route],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rules, env = shapes_and_kicks(), core()
    holder = type("Actions", (), {})()
    holder.engine = load_rollout()
    raw = args.trace.read_bytes()
    report = json.loads(raw)
    if report.get("pressure"):
        raise ValueError("Expected zero incoming")
    cases = []
    for game in report["episodes"]:
        if not game["own_death"]:
            continue
        verify_keys(game, env, rules)
        for start in range(max(1, game["locks"] - 20), game["locks"]):
            depth = min(6, game["locks"] - start)
            for preserve in (True, "first", False):
                outcomes, n, ms = search(game, start, depth, holder, preserve)
                row = dict(
                    seed=game["seed"],
                    lock=start + 1,
                    horizon=depth,
                    preserve=preserve,
                    nodes=n,
                    ms=ms,
                )
                for forced, (status, route) in outcomes.items():
                    label = "factual_first" if forced else "free_first"
                    row[label] = dict(status=status)
                    if route:
                        row[label].update(replay(game, start, route, rules, env))
                cases.append(row)
    args.output.write_text(
        json.dumps(dict(source_sha256=sha256(raw).hexdigest(), cases=cases), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
