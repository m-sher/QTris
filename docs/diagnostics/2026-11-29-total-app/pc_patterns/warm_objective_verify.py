"""Verify same-atlas warm objective runs from their actual decision keys."""

import argparse
from collections import Counter
from gzip import decompress
import json
from pathlib import Path
import sys

from chain_audit import shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import public_roots
from paired_seed_bootstrap import bootstrap
from retro_boundary_retile_live_verify import (
    book_edges,
    opening_moves,
    outcome,
    physical,
)
from retro_retile_closure import digest, load


def read(path):
    return json.loads(path.read_bytes())


def settings(control, completion, surplus, library_hash):
    ignored = {"episodes", "control_episodes"}
    baseline = {k: v for k, v in control.items() if k not in ignored}
    target_zero = {k: v for k, v in completion.items() if k not in ignored}
    with_surplus = {k: v for k, v in surplus.items() if k not in ignored}
    if (
        baseline["warm_credit_target"] != 12
        or target_zero != dict(baseline, warm_credit_target=0)
        or with_surplus != dict(baseline, warm_surplus_library_sha256=library_hash)
        or control["cap"] != 192
        or len(control["seeds"]) != 8
        or not all(
            x["anytime_book"] and x["enforce_deadline"]
            for x in (control, completion, surplus)
        )
        or any(
            x["control_episodes"] or x.get("pressure")
            for x in (control, completion, surplus)
        )
    ):
        raise ValueError("The panels vary in more than their registered warm objective")


def checked(game, env, rules, cap, deadline, atlas, ids):
    verified = verify_keys(game, env, rules)
    if game["censored"] or verified != game["locks"] or verified != cap:
        raise ValueError("A matched arm was censored")
    times = game["timings"]
    misses = sum(ms > deadline for ms in times)
    if (
        len(times) != verified
        or game["misses"] != misses
        or max(times) != game["latency_ms"]["max"]
    ):
        raise ValueError("Serialized key metrics disagree with the source receipts")
    if bool(game["own_death"]) != (game["stop_reason"] == "death"):
        raise ValueError("Terminal cause differs from verified keyplay")
    preceding = dict(game)
    if game["own_death"]:
        preceding.update(
            own_death=False, locks=verified - 1, trajectory=game["trajectory"][:-1]
        )
    preceding["roots"] = list(public_roots(preceding, rules))
    if game["own_death"]:
        last = game["trajectory"][-1]
        if last["decision_reason"] in {"pc_book_warm", "pc_book_cold"}:
            raise ValueError("Fatal placement claimed a typed book witness")
    edges = book_edges(
        dict(game, roots=preceding["roots"]), atlas, atlas, rules, (ids, ids)
    )
    info = outcome(game)
    query = [
        r
        for r in game["book"]["queries"]
        if r["source"] in ("native", "completion_surplus")
    ]
    info.update(
        generated=game["realized_attack"],
        terminal_payable=game["cashable_terminal_surge_potential"],
        forfeited_bank=game["terminal_bank"]
        if game["own_death"] and game["terminal_bank"] >= 4
        else 0,
        warm_entries=sum(r["entering"] and r["mature"] for r in query),
        partial_entries=sum(r["entering"] and r.get("partial", False) for r in query),
        partial_follow=sum(
            not r["entering"] and r.get("partial", False) for r in query
        ),
        book_query_deadlines=sum(r.get("stopped") == "deadline" for r in query),
        warm_completed=sum(
            bool(a["mature"] and a["completed"]) for a in game["book"]["attempts"]
        ),
        warm_attempts=sum(bool(a["mature"]) for a in game["book"]["attempts"]),
        verified_locks=verified,
        final_decision=game["trajectory"][-1]["decision_reason"],
        **edges,
    )
    return info


def first_divergence(left, right):
    for i, (before, after) in enumerate(
        zip(left["trajectory"], right["trajectory"], strict=True)
    ):
        if physical(before) == physical(after):
            continue
        if before["pieces_before"] != after["pieces_before"]:
            raise ValueError("Paired histories disagree before the first move change")
        lock = i + 1
        native = []
        for g in (left, right):
            fore = next((r for r in g["book"]["queries"] if r["lock"] == lock), {})
            native.append(
                {
                    k: fore[k]
                    for k in (
                        "source",
                        "entering",
                        "mature",
                        "stopped",
                        "partial",
                        "target_suffixes",
                        "completed_suffixes",
                        "keys",
                    )
                    if k in fore
                }
            )
        return dict(
            lock=lock,
            before_reason=before["decision_reason"],
            after_reason=after["decision_reason"],
            before_bank=left["trajectory"][i - 1]["effect"][0] if i else -1,
            paired_query=native,
        )
    return None


def total(rows, cap):
    counts = Counter()
    for row in rows:
        for name in (
            "generated",
            "terminal_payable",
            "forfeited_bank",
            "locks",
            "perfect_clears",
            "combo_uplift",
            "deaths",
            "breaks",
            "misses",
            "warm_attempts",
            "warm_completed",
            "partial_entries",
            "partial_follow",
            "book_query_deadlines",
            "verified_locks",
        ):
            counts[name] += row[name]
    credits = counts["generated"] + counts["terminal_payable"]
    return dict(
        counts,
        credits=credits,
        scheduled_app=credits / (cap * len(rows)),
        maximum_serialized_ms=max(row["latency_ms"]["max"] for row in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "control",
        "completion",
        "surplus",
        "book",
        "closure",
        "overlay",
        "opening",
        "library",
        "out",
    ):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh verification output")
    panels = {
        name: read(getattr(args, name)) for name in ("control", "completion", "surplus")
    }
    control = panels["control"]
    settings(*panels.values(), digest(args.library))
    for local, stored in {
        "book": "book_sha256",
        "closure": "overlay_sha256",
        "overlay": "boundary_overlay_sha256",
        "opening": "opening_table_sha256",
    }.items():
        if control[stored] != digest(getattr(args, local)):
            raise ValueError(f"Changed {local} artifact")
    atlas = load(args.book, args.closure, args.overlay)
    ids = {key: i for i, key in enumerate(atlas.nodes)}
    if atlas.stats() != control["graph"]:
        raise ValueError("Reconstructed atlas differs from the runtime graph")
    table = json.loads(decompress(args.opening.read_bytes()))["entries"]
    cap, deadline = control["cap"], control["deadline_ms"]
    rules, environment = shapes_and_kicks(), core()
    rows = {label: [] for label in panels}
    for seed, games in zip(
        control["seeds"],
        zip(*(p["episodes"] for p in panels.values()), strict=True),
        strict=True,
    ):
        before = games[0]
        for arm, game in zip(panels, games, strict=True):
            if game["seed"] != seed or any(game.get("pressure", ())):
                raise ValueError("Seed or pressure regime changed")
            receipt = opening_moves(before, game, (table, table))
            if receipt["physical_changed"]:
                raise ValueError("Reset table changed under the warm-only intervention")
            rows[arm].append(
                dict(
                    seed=seed,
                    **checked(game, environment, rules, cap, deadline, atlas, ids),
                    first_change=first_divergence(before, game),
                    common_opening=receipt,
                )
            )
    totals = {arm: total(arm_rows, cap) for arm, arm_rows in rows.items()}
    comparisons = {}
    for arm in ("completion", "surplus"):
        deltas = [
            b["generated"]
            + b["terminal_payable"]
            - a["generated"]
            - a["terminal_payable"]
            for a, b in zip(rows["control"], rows[arm], strict=True)
        ]
        comparisons[arm] = dict(
            credit_delta=sum(deltas),
            seed_deltas=deltas,
            paired_scheduled_app_95=bootstrap(deltas, cap * len(deltas)),
        )
    if "tensorflow" in sys.modules:
        raise ValueError("Independent verifier loaded TensorFlow")
    with args.out.open("x") as f:
        json.dump(
            dict(
                inputs={k: digest(v) for k, v in vars(args).items() if k != "out"},
                totals=totals,
                comparisons=comparisons,
                rows=rows,
            ),
            f,
            indent=2,
        )
        f.write("\n")
    print(totals, comparisons)


if __name__ == "__main__":
    main()
