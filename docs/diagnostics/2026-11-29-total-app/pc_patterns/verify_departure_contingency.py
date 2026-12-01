"""Replay bounded and exhaustive public fourth-placement certificates."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

from chain_audit import PIECES, payable, score, seed_draws, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import holes, move_board, occupies_spawn_or_height
from retro_reentry import load_rollout
from visible_survival_audit import core, real_replay


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def root_supply(game, i):
    prefix = game["trajectory"][:i]
    cursor = i + sum(
        row["keys"][0] == 1 and not row["pieces_before"][1] for row in prefix
    )
    tape = tuple(PIECES.index(p) for p in seed_draws(game["seed"], cursor + 10))
    visible = tape[cursor : cursor + 6]
    known = cursor + 6
    used = set(tape[known - known % 7 : known])
    mask = 127 ^ sum(1 << (p - 1) for p in used) if used else 0
    possible = tuple(p for p in range(1, 8) if (mask or 127) & (1 << (p - 1)))
    return visible, tape[known], mask, possible


def step(board, active, hold, bank, combo, keys, rules):
    out, lines, spin, swapped = move_board(board, active, hold, tuple(keys), rules)
    after_bank, chain, attack = score(lines, spin, not any(out), bank, combo)[0]
    assert after_bank >= bank and not occupies_spawn_or_height(out) and holes(out) <= 50
    return tuple(out), active if swapped else hold, after_bank, chain, lines, attack


def verify_path(board, bank, combo, hand, supply, keys, sunk, claimed, rules):
    start_bank = bank
    gross = 0
    for p, key in zip(supply, keys, strict=True):
        board, hand, bank, combo, _, attack = step(
            board, p, hand, bank, combo, key, rules
        )
        gross += attack
    assert (
        not any(board)
        and sunk + gross + payable(bank) - payable(start_bank) == claimed >= 12
    )


def verify_actual(game, i, route, sunk, bank, claimed, rules, env):
    played = real_replay(game, i, route, rules, env)
    assert not any(played[-1]["board"]) and not any(x["break_bank"] for x in played)
    assert (
        sunk
        + sum(s["effect"][3] for s in played)
        + payable(played[-1]["effect"][0])
        - payable(bank)
        == claimed
    )


def verify(source, departures, exhaustive, initial, bounded):
    rules, env = shapes_and_kicks(), core()
    engine = load_rollout()
    result = {}
    for arm in exhaustive["arms"]:
        counts = Counter()
        expected, factual = Fraction(), Fraction()
        roots = []
        for n, (game, membership, e) in enumerate(
            zip(
                source[arm],
                departures["arms"][arm],
                exhaustive["arms"][arm],
                strict=True,
            )
        ):
            assert game["seed"] == e["seed"] == membership["seed"]
            entry = next(
                (
                    r
                    for r in membership["roots"]
                    if any(
                        c["depth"] == 3 and Fraction(c["best"]) == 0
                        for c in r["choices"]
                    )
                ),
                None,
            )
            root = e["root"]
            assert (root is None) == (entry is None)
            if root is None:
                continue
            i = entry["lock"] + 2
            start = i - 3
            counts["roots"] += 1
            trace = game["trajectory"]
            original = trace[i]
            before = trace[i - 1]
            bank, combo = before["effect"][:2]
            occupied = tuple(before["board"])
            known, actual, rem, worlds = root_supply(game, i)
            hand = original["pieces_before"][1]
            assert hand and bank >= 4
            assert tuple(original["pieces_before"]) == (known[0], hand, *known[1:])
            assert actual == trace[i + 1]["pieces_before"][-1]
            assert (
                root["lock"],
                root["start_lock"],
                root["actual"],
                root["mask"],
                tuple(root["draws"]),
            ) == (i + 1, start + 1, actual, rem, worlds)
            sunk = (
                sum(x["effect"][3] for x in trace[start:i])
                + payable(bank)
                - payable(trace[start - 1]["effect"][0])
            )
            assert root["sunk"] == sunk and root["factual_credit"] == entry["credit"]
            native = engine.enumerate(
                [occupied], [original["pieces_before"]], [bank], [combo]
            )
            physical = set()
            for j in range(native.offsets[-1]):
                next_bank, chain, lines, attack, dead = map(int, native.effects[j])
                if not dead and next_bank >= bank:
                    physical.add(
                        (
                            tuple(map(int, native.boards[j])),
                            int(native.next_pieces[j, 1]),
                            next_bank,
                            chain,
                            lines,
                            attack,
                        )
                    )
            old = initial["arms"][arm][n]["root"] if initial else None
            if old:
                assert [c["keys"] for c in old["candidates"]] == [
                    c["keys"] for c in root["candidates"]
                ]
            by_key = {}
            original_class = (
                tuple(original["board"]),
                original["pieces_after"][1],
                *original["effect"][:4],
            )
            for j, c in enumerate(root["candidates"]):
                klass = step(occupied, known[0], hand, bank, combo, c["keys"], rules)
                assert klass in physical and tuple(c["keys"]) not in by_key
                physical.remove(klass)
                if klass == original_class:
                    assert c["keys"] == root["factual_keys"]
                by_key[tuple(c["keys"])] = c
                assert c["covered"] == c["upper"] and {
                    int(p) for p in c["branches"]
                } == set(worlds)
                wins = 0
                for p in worlds:
                    trial = c["branches"][str(p)]
                    assert trial["status"] in {
                        "certified",
                        "below_threshold",
                        "no_completion",
                    }
                    counts["searched"] += 1
                    if old:
                        base = old["candidates"][j]["branches"][str(p)]
                        if base["status"] in {"deadline", "nodes"}:
                            counts["old_unresolved"] += 1
                        else:
                            assert ("keys" in base) == ("keys" in trial)
                    if "keys" in trial:
                        wins += 1
                        verify_path(
                            occupied,
                            bank,
                            combo,
                            hand,
                            (*known, p),
                            (c["keys"], *trial["keys"]),
                            sunk,
                            trial["cycle_credit"],
                            rules,
                        )
                        counts["oracle_key_checks"] += 7
                assert wins == c["covered"]
            assert not physical
            f = by_key[tuple(root["factual_keys"])]
            best = max(
                by_key.values(),
                key=lambda row: (row["covered"], row is f, -len(row["keys"])),
            )
            assert (
                best["keys"] == root["best_keys"]
                and best["covered"] == root["best_wins"] == root["upper"]
                and f["covered"] == root["factual_wins"]
            )
            expected += Fraction(best["covered"], len(worlds))
            factual += Fraction(f["covered"], len(worlds))
            counts.update(
                first_classes=len(by_key),
                opportunity=bool(best["covered"]),
                strict=best["covered"] > f["covered"],
            )
            for label, decision in (("best", best), ("factual_first", f)):
                branch = decision["branches"][str(actual)]
                assert ("keys" in branch) == (label in root["checked"])
                if "keys" in branch:
                    verify_actual(
                        game,
                        i,
                        (decision["keys"], *branch["keys"]),
                        sunk,
                        bank,
                        branch["cycle_credit"],
                        rules,
                        env,
                    )
                    counts["real_" + label] += 1
            for receipt in bounded:
                record = receipt["data"][arm][n]
                assert record["seed"] == game["seed"] and record["root"] == i + 1
                for trial in record["trials"]:
                    counts["timed_roots"] += 1
                    budget = trial.get("budget_ms", receipt["slot_ms"])
                    assert budget <= receipt["slot_ms"]
                    counts["misses"] += trial["elapsed_ms"] > budget
                    keys = tuple(lock_keys(trial["keys"])) if trial["keys"] else ()
                    assert (
                        bool(keys) == trial["selected"] == bool(trial["certificates"])
                    )
                    assert trial["coverage"] == len(trial["certificates"])
                    for p, path in trial["certificates"].items():
                        assert tuple(path["keys"][0]) == keys
                        assert "keys" in by_key[keys]["branches"][p]
                        verify_path(
                            occupied,
                            bank,
                            combo,
                            hand,
                            (*known, int(p)),
                            path["keys"],
                            sunk,
                            path["credit"],
                            rules,
                        )
                        counts["timed_key_checks"] += 7
                    path = trial["actual_replay"]
                    if path:
                        assert tuple(path["keys"][0]) == (
                            keys or tuple(root["factual_keys"])
                        )
                        verify_actual(
                            game,
                            i,
                            path["keys"],
                            sunk,
                            bank,
                            path["credit"],
                            rules,
                            env,
                        )
                        counts["timed_actual_paths"] += 1
            roots.append(
                [game["seed"], i + 1, best["covered"], f["covered"], len(worlds)]
            )
        result[arm] = dict(
            counts=counts,
            means=[str(factual / len(roots)), str(expected / len(roots))],
            roots=roots,
        )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("source", "departures", "exhaustive", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--bounded", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    src, departures, reference = (
        read(getattr(args, k)) for k in ("source", "departures", "exhaustive")
    )
    for field in ("source", "departures"):
        assert reference["inputs"][field] == digest(getattr(args, field))
    initial = read(args.initial) if args.initial else None
    if initial:
        assert initial["inputs"] == reference["inputs"]
    bounded = [read(path) for path in args.bounded]
    for record in bounded:
        assert record["inputs"]["reference"] == digest(args.exhaustive)
    result = verify(src, departures, reference, initial, bounded)
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as handle:
        json.dump(
            dict(
                result=result,
                exhaustive=digest(args.exhaustive),
                initial=digest(args.initial) if args.initial else None,
                bounded={path.name: digest(path) for path in args.bounded},
            ),
            handle,
            indent=2,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
