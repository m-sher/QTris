"""Verify the frozen top-choice screen and summarize its held-out live returns."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from struct import pack

from hybrid_recovery_forks import (
    FROZEN_ARMS,
    landing,
    natural,
    paired_analysis,
    shapes_and_kicks,
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def physical_class(board, pieces, keys, rules):
    keys = natural(keys)
    hold = keys[0] == 1
    pose, cells = landing(board, pieces[int(hold)], keys[hold:], rules)
    row = min(y for y, _ in cells)
    col = min(x for _, x in cells)
    return [int(hold), col, row, sorted([y - row, x - col] for y, x in cells), pose[-1]]


def world_receipts(plan, source, rules):
    expected = {}
    for group, game in zip(plan["seeds"], source["selected"], strict=True):
        assert group["seed"] == game["seed"]
        locks = {
            lock: (band, rank)
            for band, row in enumerate(group["bands"], 1)
            for rank, lock in enumerate(row, 1)
        }
        bank = combo = -1
        bag, consumed, history = 127, 6, []
        board = [0] * 40
        for lock, step in enumerate(game["trajectory"], 1):
            pieces = step["pieces_before"]
            draws = [pieces[0], *pieces[2:]] if lock == 1 else pieces[-consumed:]
            for piece in draws:
                bag = bag or 127
                bit = 1 << (piece - 1)
                assert bag & bit
                bag ^= bit
            history.append(
                pack("<12f", bank, combo, 0, 0, 0, *draws, *([0] * (6 - len(draws))), 1)
            )
            if lock in locks:
                world = sha256(
                    b"qtris-public-mcts-determinization-v1"
                    + b"".join(history[-24:])
                    + bytes([bag])
                ).hexdigest()
                sims = game["completed_simulations_by_decision"][lock - 1]
                actual = physical_class(board, pieces, step["keys"], rules)
                expected[game["seed"], lock] = (*locks[lock], sims, world), actual
            bank, combo = step["effect"][:2]
            consumed = 1 + int(step["keys"][0] == 1 and not pieces[1])
            board = step["board"]
    return expected


def screen_check(plan, source, screen):
    assert screen["split"] == plan["split"]
    assert screen["eligible"] == sum(group["eligible"] for group in plan["seeds"])
    rules = shapes_and_kicks()
    expected = world_receipts(plan, source, rules)
    assert len(screen["trials"]) == screen["screened"] == len(expected)
    exclusions, qualifiers, seen = Counter(), defaultdict(list), set()
    for row in screen["trials"]:
        key = row["seed"], row["lock"]
        assert key not in seen
        seen.add(key)
        (band, rank, sims, world), factual = expected[key]
        assert (
            row["band"],
            row["rank"],
            row["archived_sims"],
            row["public_world"],
        ) == (band, rank, sims, world)
        assert row["factual_class"] == factual
        searches = row["searches"]
        assert set(searches) == {"selected", "alternate", "selected_repeat"}
        order = (
            ["selected", "alternate"]
            if (rank + band) % 2
            else ["alternate", "selected"]
        )
        assert row["order"] == [*order, "selected_repeat"]
        for match in searches.values():
            if match["winner"] is not None:
                native = match["native"]
                assert (
                    native["native_gate"]
                    and not native["native_bank_break"]
                    and native["visits"] > 0
                )
        primary, alternate, repeat = (
            searches[name]["winner"]
            for name in ("selected", "alternate", "selected_repeat")
        )
        if any(
            s["completed_sims"] != sims or s["winner"] is None
            for s in searches.values()
        ):
            reason = "incomplete_or_unadmitted_top_choice"
        elif primary != repeat:
            reason = "selected_top_not_reproducible"
        elif primary != row["factual_class"]:
            reason = "selected_top_differs_from_factual"
        elif alternate == primary:
            reason = "same_top_class"
        else:
            reason = (
                "equivalent_afterstate"
                if row.get("reason") == "equivalent_afterstate"
                else None
            )
        assert row.get("reason") == reason
        if reason:
            exclusions[reason] += 1
        else:
            qualifiers[row["seed"], band].append((rank, key))

    assert seen == set(expected) and screen["excluded"] == exclusions
    assert screen["matching_disagreements"] == sum(map(len, qualifiers.values()))
    chosen = set()
    for group in plan["seeds"]:
        first, last = (sorted(qualifiers[group["seed"], band]) for band in (1, 2))
        if first and last:
            chosen.update([first[0][1], last[0][1]])
            continue
        options = first or last
        pair = next(
            (
                pair
                for pair in combinations(options, 2)
                if abs(pair[0][1][1] - pair[1][1][1]) >= 32
            ),
            options[:1],
        )
        chosen.update(item[1] for item in pair)
    assert chosen == {(row["seed"], row["lock"]) for row in screen["roots"]}
    assert len(chosen) == len(screen["roots"])
    selected_trials = {
        (row["seed"], row["lock"]): row
        for row in screen["trials"]
        if (row["seed"], row["lock"]) in chosen
    }
    for root in screen["roots"]:
        trial = selected_trials[root["seed"], root["lock"]]
        board, pieces = (root["public"][k] for k in ("board", "pieces"))
        for arm, policy in (("actual", "selected"), ("alternative", "alternate")):
            chosen_class = physical_class(
                board, pieces, root["actions"][arm]["keys"], rules
            )
            assert chosen_class == trial["searches"][policy]["winner"]
    return dict(
        screened=len(seen),
        public_world_hashes=len(seen),
        factual_classes=len(seen),
        frozen_top_classes=2 * len(chosen),
        matching_disagreements=screen["matching_disagreements"],
        chosen=sorted(chosen),
        exclusions=exclusions,
    )


def split_summary(screen, data):
    assert data["horizon"] == 32 and data["tails"] == 4
    roots = {(r["seed"], r["lock"]) for r in screen["roots"]}
    assert set(map(tuple, data["chosen"])) == roots
    worlds = {(r["seed"], r["lock"], r["trial"]) for r in data["forks"]}
    assert worlds == {(*root, trial) for root in roots for trial in range(4)}
    assert len(data["forks"]) == len(worlds)
    result = {}
    for group, seeds in screen["split"].items():
        trials = [row for row in screen["trials"] if row["seed"] in seeds]
        records = [row for row in data["forks"] if row["seed"] in seeds]
        audit = paired_analysis(records, 32, FROZEN_ARMS)
        arms = {}
        for arm in FROZEN_ARMS:
            branches = [row["arms"][arm] for row in records]
            ends = [branch["endpoints"]["32"] for branch in branches]
            arms[arm] = {
                field: sum(row[field] for row in ends if row[field] is not None)
                for field in (
                    "locks",
                    "generated",
                    "credit",
                    "net_payable",
                    "stock",
                    "died",
                    "censored",
                )
            }
            arms[arm]["max_ms"] = max(
                (b["live"]["latency_ms"]["max"] for b in branches), default=None
            )
        gate = Counter()
        for tails in audit["by_root"].values():
            if len(tails) != 4:
                continue
            for half in (0, 1):
                gate["decisions"] += 2
                if sum(tails[i]["tenths_adjusted"] for i in (half, half + 2)) > 0:
                    gate["switches"] += 2
                    gate["test_tenths"] += sum(
                        tails[i]["tenths_adjusted"] for i in (1 - half, 3 - half)
                    )
        result[group] = dict(
            seeds=seeds,
            roots=len({(r["seed"], r["lock"]) for r in records}),
            pairs=len(records),
            screened=len(trials),
            qualified=sum("reason" not in r for r in trials),
            arms=arms,
            paired=audit,
            two_tail_gate=dict(
                gate,
                credit_per_decision=(
                    gate["test_tenths"] / (10 * gate["decisions"])
                    if gate["decisions"]
                    else None
                ),
            ),
        )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "plan", "screen"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--returns", type=Path)
    args = parser.parse_args()
    source, plan, screen = (
        json.loads(path.read_bytes()) for path in (args.source, args.plan, args.screen)
    )
    assert plan["source_sha256"] == screen["source_sha256"] == digest(args.source)
    assert screen["plan_sha256"] == digest(args.plan)
    report = dict(
        screen_sha256=digest(args.screen), **screen_check(plan, source, screen)
    )
    if args.returns:
        returns = json.loads(args.returns.read_bytes())
        assert returns["frozen_sha256"] == report["screen_sha256"]
        report.update(
            returns_sha256=digest(args.returns), splits=split_summary(screen, returns)
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
