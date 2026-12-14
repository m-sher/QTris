"""Verify matched live PC10 boundary-retile and original-control traces."""

import argparse
from collections import Counter
from gzip import decompress
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

from chain_audit import landing, score, shapes_and_kicks
from full_leaf_live_verify import MATCHED, verify_keys
from known_book_keycheck import core
from mcts_pc_options import lock_keys, public_roots
from retro_boundary_retile import digest, graph
from retro_transforms import load_transforms


BOOK_REASONS = {"pc_book_cold", "pc_book_warm"}


def occupancy(rows):
    first = next((i for i, row in enumerate(rows) if row), len(rows))
    return tuple(rows[first:])


def physical(event):
    return (event["board"], event["effect"], event["pieces_after"][1])


def snapshot(state):
    _, board, bank, combo, pieces, remainder = state
    return (board, bank, combo, pieces, remainder)


def matched_actions(before, after, *, allow_reset_change=False):
    counts = Counter()
    old_steps, new_steps = before["trajectory"], after["trajectory"]
    for state_a, state_b, event_a, event_b in zip(
        before["roots"], after["roots"], old_steps, new_steps
    ):
        if snapshot(state_a) != snapshot(state_b):
            continue
        lock, board, bank, *_ = state_a
        old_reason, new_reason = event_a["decision_reason"], event_b["decision_reason"]
        if bank >= 4 and not any(board):
            prefix = "warm_entry"
        elif any(board) and {old_reason, new_reason} & BOOK_REASONS:
            prefix = "occupied_book_follow"
        elif not lock:
            prefix = "opening"
            if not allow_reset_change:
                assert event_a["keys"] == event_b["keys"]
        else:
            continue
        counts[f"{prefix}_matched"] += 1
        counts[f"{prefix}_physical_changes"] += physical(event_a) != physical(event_b)
        counts[f"{prefix}_key_changes"] += event_a["keys"] != event_b["keys"]
        counts[f"{prefix}_joined_book"] += (
            old_reason not in BOOK_REASONS and new_reason in BOOK_REASONS
        )
        counts[f"{prefix}_left_book"] += (
            old_reason in BOOK_REASONS and new_reason not in BOOK_REASONS
        )
    return counts


def opening_moves(original, expanded, tables):
    old, new = (game["trajectory"][0] for game in (original, expanded))
    active, hold, *preview = old["pieces_before"]
    assert not hold and old["pieces_before"] == new["pieces_before"]
    visible = "".join(map(str, [active, *preview]))
    receipt = {}
    for label, game, event, table in zip(
        ("original", "expanded"), (original, expanded), (old, new), tables, strict=True
    ):
        _, lines, base, use_hold, keys, completion, worlds, credits = table[visible]
        forecast = game["book"]["queries"][0]
        assert forecast["source"] == "opening_table" and forecast["lock"] == 1
        assert event["decision_reason"] == "pc_book_cold"
        assert not lines and not base and use_hold == (keys[0] == 1)
        assert tuple(keys) == lock_keys(event["keys"])
        assert forecast["completed_suffixes"] == completion
        assert forecast["total_future_suffixes"] == worlds == 840
        assert forecast["successful_credit"] == credits
        receipt[label] = {
            "keys": keys,
            "uses_hold": use_hold,
            "after_board": occupancy(event["board"]),
            "completed_worlds": completion,
            "successful_credit": credits,
        }
    return {
        "queue": visible,
        "physical_changed": physical(old) != physical(new),
        "worlds": 840,
        **receipt,
    }


def book_edges(game, old, new, rules, ids):
    counts = Counter()
    path = game["trajectory"]
    for seq in game["book"]["attempts"]:
        start = seq["start_lock"] - 1
        for index in range(start, start + seq["locks"]):
            event = path[index]
            if event["decision_reason"] not in BOOK_REASONS:
                continue
            i, board, bank, combo, pieces, _ = game["roots"][index]
            depth = i - start
            active, hold, next_piece, *_ = pieces
            keys = lock_keys(event["keys"])
            is_hold = keys[0] == 1
            kind = (hold or next_piece) if is_hold else active
            move, _ = landing(board, kind, keys[int(is_hold) :], rules)
            _, _, clear, _, _ = event["effect"]
            after = occupancy(event["board"])
            _, base, _ = score(clear, move[-1], not after, bank, combo)
            if clear and bank < 0:
                base += 1
            predecessor, successor = (depth, occupancy(board)), (depth + 1, after)
            old_ids, new_ids = ids
            node = new_ids[predecessor]
            assert (new_ids[successor], clear, base) in dict(
                new.edges.get((node, kind, is_hold), ())
            )
            old_branch = old.edges.get((old_ids.get(predecessor), kind, is_hold), ())
            was_present = (old_ids.get(successor), clear, base) in dict(old_branch)
            counts["admitted_book_edges"] += 1
            counts["overlay_effects_played"] += not was_present
            counts["overlay_effects_at_entry"] += not was_present and not depth
            counts["overlay_effects_following"] += not was_present and bool(depth)
            counts["starts_outside_original"] += predecessor not in old_ids
    return counts


def outcome(game):
    query = [r for r in game["book"]["queries"] if r["source"] == "native"]
    trajectory = game["trajectory"]
    setup_followed_by_clear_streak = previous = 0
    for clear, run in groupby(trajectory, key=lambda event: event["effect"][2] > 0):
        locks = sum(1 for _ in run)
        setup_followed_by_clear_streak += clear and previous >= 2 and locks >= 3
        previous = locks
    return dict(
        locks=game["locks"],
        realized=game["realized_attack"],
        payable=game["cashable_terminal_surge_potential"],
        app=game["realized_plus_cashable_app"],
        terminal_bank=game["terminal_bank"],
        perfect_clears=sum(not any(event["board"]) for event in trajectory),
        holds=sum(lock_keys(event["keys"])[0] == 1 for event in trajectory),
        setup_followed_by_clear_streak=setup_followed_by_clear_streak,
        combo_uplift=game["combo_uplift"],
        misses=game["misses"],
        deaths=int(game["own_death"]),
        breaks=game["breaks"],
        latency_ms=game["latency_ms"],
        entries=sum(q["entering"] for q in query),
        warm_entries=sum(q["entering"] and q["mature"] for q in query),
        follow_queries=sum(not q["entering"] for q in query),
        partial_entries=sum(q["entering"] and q.get("partial", False) for q in query),
        partial_follow=sum(
            not q["entering"] and q.get("partial", False) for q in query
        ),
        attempts=len(game["book"]["attempts"]),
        complete=game["book"]["completed"],
        salvaged=game["book"]["salvage_locks"],
        finishes=sum(f["completed"] for f in game["book"]["fallback_finishes"]),
        book_query_deadlines=sum(q["stopped"] == "deadline" for q in query),
    )


def totals(rows):
    excluded = {"latency_ms", "app", "payable"}
    combined = {k: sum(r[k] for r in rows) for k in rows[0] if k not in excluded}
    combined["payable"] = (
        sum(r["payable"] for r in rows)
        if all(r["payable"] is not None for r in rows)
        else None
    )
    combined["app"] = (
        (combined["realized"] + combined["payable"]) / combined["locks"]
        if combined["payable"] is not None
        else None
    )
    return combined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("actual", "baseline", "book", "closure", "overlay", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--also", type=Path, help="Verify and pool a second treatment panel."
    )
    p.add_argument(
        "--selected-seed", type=int, help="Verify a selected durability pair."
    )
    p.add_argument(
        "--opening-pair",
        type=Path,
        nargs=2,
        metavar=("ORIGINAL", "EXPANDED"),
        help="Check a sole opening-table difference on the expanded graph.",
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Expected a fresh verification output")
    a, b = (json.loads(path.read_bytes()) for path in (args.actual, args.baseline))
    if args.also:
        other = json.loads(args.also.read_bytes())
        trace_fields = {"seeds", "episodes", "control_episodes"}
        assert {k: v for k, v in a.items() if k not in trace_fields} == {
            k: v for k, v in other.items() if k not in trace_fields
        }
        a["seeds"] += other["seeds"]
        a["episodes"] += other["episodes"]
    assert len(a["episodes"]) == len(a["seeds"])
    if args.selected_seed is None:
        assert len(a["seeds"]) in (8, 16)
    else:
        assert a["seeds"] == b["seeds"] == [args.selected_seed]
    start = b["seeds"].index(a["seeds"][0])
    stop = start + len(a["seeds"])
    assert a["seeds"] == b["seeds"][start:stop]
    tables = None
    if args.opening_pair:
        varied = {"episodes", "control_episodes", "opening_table_sha256"}
        assert {k: v for k, v in a.items() if k not in varied} == {
            k: v for k, v in b.items() if k not in varied
        }
        for path, report in zip(args.opening_pair, (b, a), strict=True):
            assert digest(path) == report["opening_table_sha256"]
        tables = [
            json.loads(decompress(path.read_bytes()))["entries"]
            for path in args.opening_pair
        ]
        assert a["opening_table_sha256"] != b["opening_table_sha256"]
    else:
        assert all(a[key] == b[key] for key in MATCHED if key != "library_sha256")
        assert a["library_sha256"] != b["library_sha256"]
        assert not b.get("anytime_book")
    assert a["finish_ms"] == b.get("finish_ms", 8) and a["worlds"] == b.get("worlds", 1)
    assert a["anytime_book"] and not a["hint_ms"] and not a["prefix_overlay_sha256"]
    assert a["boundary_overlay_sha256"] == digest(args.overlay)
    assert a["book_sha256"] == digest(args.book) and a["overlay_sha256"] == digest(
        args.closure
    )
    assert all(a[k] == b[k] for k in ("anytime", "checkpoint", "enforce_deadline"))
    rules, env = shapes_and_kicks(), core()
    old, new = graph(args), graph(args)
    load_transforms(new, args.overlay, a["book_sha256"], a["overlay_sha256"])
    ids = [{node: i for i, node in enumerate(book.nodes)} for book in (old, new)]
    assert new.stats()["merged_nodes"] == a["graph"]["merged_nodes"]
    assert new.stats()["merged_edges"] == a["graph"]["merged_edges"]
    control_graph = new if tables else old
    assert control_graph.stats()["merged_nodes"] == b["graph"]["merged_nodes"]
    assert control_graph.stats()["merged_edges"] == b["graph"]["merged_edges"]
    rows, matched, graph_counts, times_before, times_after = (
        [],
        Counter(),
        Counter(),
        [],
        [],
    )
    for original, expanded, seed in zip(
        b["episodes"][start:stop], a["episodes"], a["seeds"], strict=True
    ):
        assert original["seed"] == expanded["seed"] == seed
        for game in (original, expanded):
            assert verify_keys(game, env, rules) == game["locks"]
            assert max(game["timings"]) == game["latency_ms"]["max"]
            assert game["misses"] == sum(x > a["deadline_ms"] for x in game["timings"])
            if not game["breaks"] and not game["own_death"]:
                game["roots"] = list(public_roots(game, rules))
        switches = (
            matched_actions(original, expanded, allow_reset_change=bool(tables))
            if "roots" in original and "roots" in expanded
            else {}
        )
        edges = (
            book_edges(expanded, old, new, rules, ids) if "roots" in expanded else {}
        )
        matched.update(switches)
        graph_counts.update(edges)
        left, right = outcome(original), outcome(expanded)
        times_before.extend(original["timings"])
        times_after.extend(expanded["timings"])
        rows.append(
            dict(
                seed=seed,
                original=left,
                expanded=right,
                switches=switches,
                overlay_edges=edges,
                opening=opening_moves(original, expanded, tables) if tables else None,
                app_delta=right["app"] - left["app"]
                if right["app"] is not None and left["app"] is not None
                else None,
            )
        )
    delta = [r["app_delta"] for r in rows]
    boot = None
    if len(delta) > 1 and None not in delta:
        rng = np.random.default_rng(7401)
        boot = np.quantile(
            rng.choice(delta, (20000, len(delta))).mean(1), [0.025, 0.975]
        ).tolist()
    result = dict(
        actual_sha256=digest(args.actual),
        additional_actual_sha256=digest(args.also) if args.also else None,
        baseline_sha256=digest(args.baseline),
        report_rows=rows,
        original=totals([r["original"] for r in rows]),
        expanded=totals([r["expanded"] for r in rows]),
        matched_action_switches=matched,
        played_overlay_edges=graph_counts,
        paired_seed_app_95=boot,
        serialized_timing_ms={
            label: np.percentile(values, (50, 95, 99, 100)).tolist()
            for label, values in (("original", times_before), ("expanded", times_after))
        },
        native_binary_change=[b["library_sha256"], a["library_sha256"]],
        selected_seed=args.selected_seed,
    )
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print({k: v for k, v in result.items() if k != "report_rows"}, flush=True)
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
