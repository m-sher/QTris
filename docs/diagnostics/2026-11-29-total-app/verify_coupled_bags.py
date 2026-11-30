"""Audit a persistent public seven-bag forecast and matched live key traces."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from public_bag_coupling import compatible_suffix, opening_world

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import PIECES, seed_draws, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from retro_book import revealed
from paired_seed_bootstrap import bootstrap


def forecast(initial, count, remainder):
    suffix, state = compatible_suffix(initial, count, remainder)
    forecast = suffix + [PIECES.index(card) for card in seed_draws(state, 14)]
    return forecast[:14]


def audit_game(game, rules, environment):
    verify_keys(game, environment, rules)
    trace = game["trajectory"]
    initial = opening_world(trace[0]["pieces_before"])
    previous = []
    stats = Counter()
    mask = 0
    for i, event in enumerate(trace):
        before = event["pieces_before"]
        if i == 0:
            added = [before[0], *before[2:]]
        else:
            n = 1 + int(bool(before[1]) and not trace[i - 1]["pieces_before"][1])
            added = before[-n:]
        mask = revealed(mask, added)
        count = i + 6 + bool(before[1])
        future = forecast(initial, count, mask)
        if previous:
            stats["updates"] += 1
            if added == previous[: len(added)]:
                stats["predicted_reveal"] += 1
                if future[: 14 - len(added)] != previous[len(added) :]:
                    raise AssertionError(
                        "Conditioning changed a forecast whose reveal matched"
                    )
            else:
                stats["changed_reveal"] += 1
            # Independent check using the original hypothetical tape and the observed bag mask.
            end = count + (-count % 7)
            synthetic = [PIECES.index(card) for card in seed_draws(initial, end + 14)]
            bag_start = count - count % 7
            filtered = [k for k in synthetic[bag_start:end] if mask & (1 << (k - 1))]
            if future != (filtered + synthetic[end:])[:14]:
                raise AssertionError(
                    "Conditioned remaining bag or next generator state differs"
                )
        previous = future
    timings = game["timings"]
    missed = sum(t > 100 for t in timings)
    if (
        len(timings) != game["locks"]
        or missed != game["misses"]
        or max(timings) != game["latency_ms"]["max"]
    ):
        raise ValueError(
            "Serialized decision timestamps disagree with the reported deadline metrics"
        )
    return dict(
        seed=game["seed"],
        locks=game["locks"],
        forecast=stats,
        generated=game["realized_attack"],
        payable=game["cashable_terminal_surge_potential"],
        productive=game["productive_attack"],
        combo_uplift=game["combo_uplift"],
        breaks=game["breaks"],
        deaths=int(game["own_death"]),
        misses=game["misses"],
    )


def returns_to_empty(games):
    groups = {}
    for game in games:
        start = earned = bank = 0
        steps = game["trajectory"]
        for lock, event in enumerate(steps, 1):
            earned += event["effect"][3]
            empty = not any(event["board"])
            if not empty and lock < len(steps):
                continue
            group = (
                "unfinished"
                if not empty
                else "first"
                if not start
                else str(lock - start)
            )
            totals = groups.setdefault(group, Counter())
            end_bank = event["effect"][0] if event["effect"][0] >= 4 else 0
            totals.update(
                segments=1,
                locks=lock - start,
                generated=earned,
                bank_change=end_bank - bank,
            )
            start, bank, earned = lock, end_bank, 0
    return groups


def matched(control, treatment):
    for key in (
        "checkpoint_sha256",
        "book_sha256",
        "overlay_sha256",
        "boundary_overlay_sha256",
        "opening_table_sha256",
        "library_sha256",
        "repair_library_sha256",
        "salvage_library_sha256",
        "seeds",
        "cap",
        "sims",
        "leaves",
        "worlds",
        "fallback_ms",
        "decision_ms",
        "planner_ms",
        "finish_ms",
        "warm_credit_target",
        "anytime_book",
        "fallback_finish",
        "prefetch_forced_exit",
        "total_attack_credit",
    ):
        if control[key] != treatment[key]:
            raise ValueError(f"Changed matched profile field {key}")
    if (
        "coupled_public_bag_sha256" in control
        or "coupled_public_bag_sha256" not in treatment
    ):
        raise ValueError("Expected one ordinary search and one coupled-bag search")
    if len(control["episodes"]) != len(control["seeds"]) or len(
        treatment["episodes"]
    ) != len(treatment["seeds"]):
        raise ValueError("Matched panel incomplete")
    gains, first = [], []
    for a, b in zip(control["episodes"], treatment["episodes"], strict=True):
        if (
            a["seed"] != b["seed"]
            or a["locks"] != b["locks"]
            or a["locks"] != control["cap"]
        ):
            raise ValueError("Expected matching seeds and complete episodes")
        gains.append(
            b["realized_attack"]
            + b["cashable_terminal_surge_potential"]
            - a["realized_attack"]
            - a["cashable_terminal_surge_potential"]
        )
        for i, (u, v) in enumerate(
            zip(a["trajectory"], b["trajectory"], strict=True), 1
        ):
            if (u["board"], u["pieces_after"], u["effect"]) != (
                v["board"],
                v["pieces_after"],
                v["effect"],
            ):
                first.append(
                    dict(
                        seed=a["seed"],
                        lock=i,
                        control=u["decision_reason"],
                        treatment=v["decision_reason"],
                    )
                )
                break
    return dict(
        gains=gains,
        paired_seed_app_95=bootstrap(gains, len(gains) * control["cap"]),
        first_changed=first,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    rules, environment = shapes_and_kicks(), core()
    results, reports = [], []
    for file in args.traces:
        raw = file.read_bytes()
        report = json.loads(raw)
        if report.get("pressure"):
            raise ValueError("Expected a zero-garbage report")
        reports.append(report)
        games = [audit_game(game, rules, environment) for game in report["episodes"]]
        totals = {
            k: sum(g[k] for g in games)
            for k in games[0]
            if k not in ("seed", "forecast")
        }
        totals["total_app"] = (totals["generated"] + totals["payable"]) / totals[
            "locks"
        ]
        results.append(
            dict(
                file=file.name,
                sha256=sha256(raw).hexdigest(),
                totals=totals,
                returns_to_empty=returns_to_empty(report["episodes"]),
                games=games,
            )
        )
    out = dict(reports=results)
    if args.matched:
        out["paired"] = matched(*reports)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
