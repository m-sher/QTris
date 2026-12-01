"""Audit fourth-placement oracle receipts against public supply and actual movement."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from chain_audit import payable, shapes_and_kicks
from mcts_pc_options import lock_keys
from retro_reentry import load_rollout
from verify_departure_contingency import root_supply, step, verify_path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit_root(game, entry, row, engine, rules, counts):
    lock = entry["lock"] + 3
    i = lock - 1
    trace = game["trajectory"]
    before, factual = trace[i - 1 : i + 1]
    pieces = factual["pieces_before"]
    known, _, mask, draws = root_supply(game, i)
    board = tuple(before["board"])
    held = pieces[1]
    bank, combo = before["effect"][:2]
    assert (row["lock"], row["pieces"], row["mask"], tuple(row["draws"])) == (
        lock,
        pieces,
        mask,
        draws,
    )
    assert bank >= 4 and held and tuple(pieces) == (known[0], held, *known[1:])
    prior = trace[i - 4]["effect"][0]
    spent = sum(event["effect"][3] for event in trace[i - 3 : i])
    sunk = spent + payable(bank) - payable(prior)
    assert (row["sunk"], row["factual_credit"], row["factual_pc"]) == (
        sunk,
        entry["credit"],
        entry["completed"],
    )
    native = engine.enumerate([board], [pieces], [bank], [combo])
    physical = {
        (
            tuple(map(int, native.boards[j])),
            int(native.next_pieces[j, 1]),
            *map(int, native.effects[j][:4]),
        )
        for j in range(native.offsets[-1])
        if not native.effects[j][4] and native.effects[j][0] >= bank
    }
    actual = (
        tuple(factual["board"]),
        factual["pieces_after"][1],
        *factual["effect"][:4],
    )
    assert (
        step(board, known[0], held, bank, combo, lock_keys(factual["keys"]), rules)
        == actual
    )
    original = None
    for c in row["candidates"]:
        cls = step(board, known[0], held, bank, combo, c["keys"], rules)
        physical.remove(cls)
        if cls == actual:
            assert original is None and c["keys"] == row["factual_keys"]
            original = c
        assert set(c["branches"]) == set(map(str, draws))
        wins = 0
        for reveal, branch in c["branches"].items():
            status = branch["status"]
            counts[status] += 1
            if status == "certified":
                verify_path(
                    board,
                    bank,
                    combo,
                    held,
                    (*known, int(reveal)),
                    (c["keys"], *branch["keys"]),
                    sunk,
                    branch["cycle_credit"],
                    rules,
                )
                wins += 1
            else:
                assert status in {"below_threshold", "no_completion"}
                assert "keys" not in branch
        assert c["covered"] == c["upper"] == wins
    assert original is not None and not physical
    best = max(
        row["candidates"],
        key=lambda c: (c["covered"], c is original, -len(c["keys"])),
    )
    assert (
        original["covered"] == row["factual_wins"] == row["factual_upper"]
        and best["covered"] == row["best_wins"] == row["upper"]
        and best["keys"] == row["best_keys"]
    )
    key = game["seed"], lock, board, tuple(pieces), bank, combo, mask
    counts["candidates"] += len(row["candidates"])
    counts["roots"] += 1
    counts["any_universal"] += best["covered"] == len(draws)
    strict = best["covered"] > original["covered"]
    counts["strict"] += strict
    counts["strict_universal"] += strict and best["covered"] == len(draws)
    return key


def audit(source, departures, receipt, engine, rules):
    result = {}
    for arm, games in receipt["arms"].items():
        cohorts = {name: Counter() for name in ("partial", "zero")}
        coverage = {name: [Fraction(), Fraction()] for name in cohorts}
        seen = set()
        for game, departure, saved in zip(
            source[arm], departures["arms"][arm], games, strict=True
        ):
            assert game["seed"] == departure["seed"] == saved["seed"]
            entries = []
            for entry in departure["roots"]:
                choice = next((c for c in entry["choices"] if c["depth"] == 3), None)
                if choice is None or Fraction(choice["best"]) == 1:
                    continue
                if not receipt.get("include_zero") and not Fraction(choice["best"]):
                    continue
                entries.append((entry, choice))
            limit = receipt["per_seed"]
            for (entry, graph), record in zip(
                entries[:limit] if limit else entries, saved["roots"], strict=True
            ):
                assert graph == record["graph"]
                group = "partial" if Fraction(graph["best"]) else "zero"
                root = record["physical"]
                key = audit_root(game, entry, root, engine, rules, cohorts[group])
                assert key not in seen
                seen.add(key)
                for i, field in enumerate(("factual_wins", "best_wins")):
                    coverage[group][i] += Fraction(root[field], len(root["draws"]))
        for group, counts in cohorts.items():
            count = counts["roots"]
            result[f"{arm}_{group}"] = dict(counts)
            if count:
                result[f"{arm}_{group}"]["mean_coverage"] = [
                    str(x / count) for x in coverage[group]
                ]
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("source", "departures", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    source = json.loads(args.source.read_bytes())
    departures = json.loads(args.departures.read_bytes())
    assert departures["source"] == digest(args.source)
    engine, rules = load_rollout(), shapes_and_kicks()
    result = {}
    for path in args.receipts:
        receipt = json.loads(gzip.decompress(path.read_bytes()))
        assert receipt["source"] == departures["source"]
        assert receipt["departures"] == digest(args.departures)
        result[path.name] = dict(
            sha256=digest(path),
            results=audit(source, departures, receipt, engine, rules),
        )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
