"""Follow public PC10 cycles across real empty-board exits until the first abstention."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import numpy as np

from chain_audit import PIECES, seed_draws
from known_book_keycheck import core
from retro_bellman import PIECE_UNITS
from retro_book import LOCKS, payable, revealed, score_lock
from retro_close import load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook
from retro_warm import PackedBook, load_library


COLS = 1 << np.arange(10, dtype=np.uint16)
ARMS = ("completion", "warm12")
WARM_TARGET = 12


def observed(state):
    observation = state.observation
    pieces = tuple(map(int, observation["pieces"]))
    bank, combo, pending = map(int, observation["b2b_combo_garbage"])
    board = tuple(map(int, (observation["board"][..., 0] != 0) @ COLS))
    return (pieces[0], *pieces[2:]), pieces[1], bank, combo, pending, board


def decision(planner, context, deadline, nodes, started):
    action, evidence = planner.decide(*context, deadline=deadline, nodes=nodes)
    keys = None
    if action is not None:
        keys = np.full(15, 11, dtype=np.int64)
        keys[: len(action.keys)] = action.keys
    elapsed = (perf_counter() - started) * 1000
    reason = evidence["stopped"]
    if action is not None and perf_counter() >= deadline:
        reason = "serialization_deadline"
        action, keys = None, None
    return action, keys, evidence, elapsed, reason


def stopped_cycle_oracle(book, possible, seed, entry):
    """Use the verified stream after play to bound the stopped cycle at its entry."""
    tape = tuple(map(PIECES.index, seed_draws(seed, entry["draw"] + LOCKS + 8)))
    assert tape[entry["draw"] : entry["draw"] + 6] == entry["visible"]

    @cache
    def supply(draw, hold, left):
        since = [*tape[draw : draw + left], hold or tape[draw + left]]
        total = sum(PIECE_UNITS[piece] for piece in since)
        return [total - PIECE_UNITS[piece] for piece in set(since)]

    @cache
    def query(node, draw, hold, bank, combo):
        if book.done((node,)):
            return 0
        left = LOCKS - book.nodes[node][0]
        if possible[node].isdisjoint(supply(draw, hold, left)):
            return None
        best = None
        for action in book.choices((node,), tape[draw], tape[draw + 1], hold):
            new_bank, new_combo, gain = score_lock(
                bank, combo, action.lines, action.base
            )
            value = query(
                action.states[0],
                draw + action.consumed,
                action.held,
                new_bank,
                new_combo,
            )
            if value is not None:
                value += gain + payable(new_bank) - payable(bank)
                best = value if best is None else max(best, value)
        return best

    (node,) = book.roots
    answer = query(node, entry["draw"], entry["hold"], entry["bank"], entry["combo"])
    states = query.cache_info().currsize
    query.cache_clear()
    return dict(best_cycle_credit=answer, computed=states)


def play(environment, library, packed, seed, arm, args, *, exact=False):
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=seed - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()
    book = packed.book
    graph_node = book.roots
    mask, newly_visible, draw = 0, 6, 0
    generated = 0
    steps, cycles = [], []
    root_query = None
    cycle_entry = None
    stop = None
    ms = args.exact_ms if exact else args.ms
    nodes = args.exact_nodes if exact else args.nodes
    with NativePublic(library, packed, args.cache_bits) as planner:
        for index in range(args.cap):
            start = perf_counter()
            visible, hold, bank, combo, pending, board = observed(state)
            depth, known = book.nodes[graph_node[0]]
            assert pending == 0 and depth == index % LOCKS
            assert board == (0,) * (len(board) - len(known)) + known
            mask = revealed(mask, visible[-newly_visible:])
            if not depth:
                target = WARM_TARGET if arm == "warm12" and bank >= 4 else 0
                cycle_entry = dict(
                    draw=draw,
                    hold=hold,
                    visible=visible,
                    bank=bank,
                    combo=combo,
                    generated=generated,
                    lock=index,
                    target=target,
                )
            target_left = target - (generated - cycle_entry["generated"])
            target_left -= payable(bank) - payable(cycle_entry["bank"])
            context = graph_node, visible, mask, hold, bank, combo, target_left
            action, keys, evidence, duration, limit = decision(
                planner, context, start + ms / 1000, nodes, start
            )
            if not depth:
                root_query = evidence
            if action is None:
                stop = dict(
                    reason=limit or "no_public_completion",
                    lock=index,
                    cycle=len(cycles) + 1,
                    depth=depth,
                    node=graph_node[0],
                    visible=visible,
                    hold=hold,
                    remainder=mask,
                    bank=bank,
                    combo=combo,
                    board=board,
                    duration_ms=duration,
                    target_left=target_left,
                    query=evidence,
                )
                if limit and not exact:
                    now = perf_counter()
                    exact, _, retry, _, retry_limit = decision(
                        planner,
                        context,
                        now + args.exact_ms / 1000,
                        args.exact_nodes,
                        now,
                    )
                    stop["retry"] = dict(
                        returned_keys=exact.keys if exact is not None else None,
                        hit_limit=retry_limit,
                        **retry,
                    )
                break

            state = env._step(keys)
            tail, after_hold, after_bank, after_combo, after_pending, _ = observed(
                state
            )
            predicted = score_lock(bank, combo, action.lines, action.base)
            reached = int(state.reward["clear"]), int(state.reward["attack"])
            assert not after_pending and not env._episode_ended and after_bank >= bank
            assert (after_bank, after_combo, reached[1]) == predicted
            assert reached[0] == action.lines and after_hold == action.held
            assert tail[: -action.consumed] == visible[action.consumed :]
            physical = tuple(map(int, (env._board != 0) @ COLS))
            assert physical == (0,) * (40 - len(action.board)) + action.board
            uplift = reached[1] - (action.base - int(bank < 0)) if reached[0] else 0
            generated += reached[1]
            steps.append(
                dict(
                    lock=index + 1,
                    node_before=graph_node[0],
                    keys=action.keys,
                    pieces=(visible[0], hold, *visible[1:]),
                    pieces_after=(tail[0], after_hold, *tail[1:]),
                    effects=(after_bank, after_combo, *reached),
                    draw_advance=action.consumed,
                    paid_combo=uplift,
                    board=physical,
                    duration_ms=duration,
                    query=evidence,
                )
            )
            graph_node = action.states
            newly_visible = action.consumed
            draw += newly_visible
            if book.done(graph_node):
                assert (index + 1) % LOCKS == 0 and not any(physical)
                gross = generated - cycle_entry["generated"]
                gain = payable(after_bank) - payable(cycle_entry["bank"])
                cycles.append(
                    dict(
                        entry=cycle_entry,
                        root_query=root_query,
                        lock=index + 1,
                        generated=gross,
                        net_payable=gain,
                        credit=gross + gain,
                        after_bank=after_bank,
                        after_hold=after_hold,
                        uplift=sum(step["paid_combo"] for step in steps[-LOCKS:]),
                    )
                )
                graph_node = book.roots

    _, final_hold, final_bank, final_combo, _, board = observed(state)
    return dict(
        seed=seed,
        arm=arm,
        locks=len(steps),
        cycles=cycles,
        steps=steps,
        reason=stop["reason"] if stop else "lock_cap",
        stop=stop,
        final_bank=final_bank,
        payable=payable(final_bank),
        hold=final_hold,
        combo=final_combo,
        generated=generated,
        credit=generated + payable(final_bank),
        breaks=0,
        died=False,
        final_board=board,
        cycle_entry=cycle_entry,
        final_root_query=root_query,
    )


def summarize(rows, cap):
    extends = Counter(len(row["cycles"]) for row in rows)
    moments = [step["duration_ms"] for row in rows for step in row["steps"]]
    moments.extend(row["stop"]["duration_ms"] for row in rows if row["stop"])
    by_entry = defaultdict(Counter)
    for row in rows:
        for cycle in row["cycles"]:
            entry = "warm" if cycle["entry"]["bank"] >= 4 else "cold"
            bank = by_entry[entry]
            bank.update(
                cycles=1,
                generated=cycle["generated"],
                net_payable=cycle["net_payable"],
                uplift=cycle["uplift"],
                reaches12=cycle["credit"] >= 12,
                productive_over_1=cycle["generated"] > 10,
                attempted_locks=LOCKS,
                attempted_generated=cycle["generated"],
                attempted_net_payable=cycle["net_payable"],
            )
        if row["stop"]:
            cycle = row["cycle_entry"]
            entry = "warm" if cycle["bank"] >= 4 else "cold"
            by_entry[entry].update(
                stops=1,
                attempted_locks=row["locks"] - cycle["lock"],
                attempted_generated=row["generated"] - cycle["generated"],
                attempted_net_payable=row["payable"] - payable(cycle["bank"]),
            )
    reasons = Counter(row["reason"] for row in rows)
    oracle, timing_bounds, causal_depths = Counter(), Counter(), Counter()
    for row in rows:
        if row["stop"] is None:
            continue
        result = row["entry_known_stream"]["best_cycle_credit"]
        key = (
            "geometry_unavailable"
            if result is None
            else "known_under12"
            if result < WARM_TARGET
            else "known_at_least12"
        )
        oracle[key] += 1
        if row["reason"] == "no_public_completion":
            causal_depths[row["stop"]["depth"]] += 1
        elif "retry" in row["stop"]:
            retry = row["stop"]["retry"]
            timing_bounds[
                "exact_keys"
                if retry["returned_keys"]
                else "exact_budget"
                if retry["hit_limit"]
                else "exact_abstained"
            ] += 1
    exposure = sum(r["locks"] for r in rows)
    generated = sum(r["generated"] for r in rows)
    payable_bank = sum(r["payable"] for r in rows)
    return dict(
        games=len(rows),
        exposure_locks=exposure,
        generated=generated,
        payable=payable_bank,
        productive_app=generated / exposure if exposure else None,
        total_app=(generated + payable_bank) / exposure if exposure else None,
        credit_per_reset=sum(r["credit"] for r in rows) / len(rows),
        by_completed_cycle_count=dict(sorted(extends.items())),
        by_locks=dict(sorted(Counter(r["locks"] for r in rows).items())),
        completed_cap=sum(r["locks"] == cap for r in rows),
        reached_each_cycle=[
            sum(len(r["cycles"]) >= k for r in rows) for k in range(1, cap // LOCKS + 1)
        ],
        by_entry_bank={k: dict(v) for k, v in by_entry.items()},
        stopped=reasons,
        failed_entry_oracle=oracle,
        causal_stop_depths=dict(sorted(causal_depths.items())),
        same_state_budget_retries=timing_bounds,
        key_latency_ms=dict(
            zip(
                ("median", "p95", "p99", "max"),
                np.percentile(moments, [50, 95, 99, 100]).tolist(),
                strict=True,
            )
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "overlay", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=681720)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--cohort-rng", type=int)
    parser.add_argument("--cap", type=int, default=100)
    parser.add_argument("--ms", type=float, default=80)
    parser.add_argument("--exact-ms", type=float, default=1800)
    parser.add_argument("--nodes", type=int, default=750_000)
    parser.add_argument("--exact-nodes", type=int, default=2_000_000)
    parser.add_argument("--cache-bits", type=int, default=19)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.count < 1
        or args.cap < LOCKS
        or args.cap % LOCKS
        or not 0 < args.ms <= 80
        or not isfinite(args.exact_ms)
        or args.exact_ms <= args.ms
        or min(args.nodes, args.exact_nodes) <= 0
        or not 4 <= args.cache_bits <= 23
    ):
        parser.error(
            "Expected a new report, positive budgets and a whole number of cycles"
        )
    data = args.book.read_bytes()
    book_hash = sha256(data).hexdigest()
    payload = json.loads(data)
    seeds = (
        list(range(args.seed, args.seed + args.count))
        if args.cohort_rng is None
        else Random(args.cohort_rng).sample(range(1, 2**31 - 1), args.count)
    )
    discovery = set(payload["discovery_seeds"]) | set(
        payload["capture"]["discovery_seeds"]
    )
    if not discovery.isdisjoint(seeds):
        parser.error("Play seeds overlap with the graph discovery streams")
    book = MergedBook(payload)
    closure = load_overlay(book, args.overlay, book_hash)
    packed = PackedBook(book)
    library, environment = load_library(args.library), core()
    rows = []
    for seed in seeds:
        for arm in args.arms:
            result = play(environment, library, packed, seed, arm, args)
            if result["stop"] is not None and "retry" in result["stop"]:
                paired = play(environment, library, packed, seed, arm, args, exact=True)
                for locked, reference in zip(result["steps"], paired["steps"]):
                    assert locked["keys"] == reference["keys"]
                    assert locked["effects"] == reference["effects"]
                    assert locked["pieces_after"] == reference["pieces_after"]
                assert len(paired["steps"]) >= len(result["steps"])
                retry = result["stop"]["retry"]["returned_keys"]
                if retry is not None and paired["locks"] > result["locks"]:
                    assert retry == paired["steps"][result["locks"]]["keys"]
                result["paired_exact"] = paired
            rows.append(result)
            print(
                seed,
                arm,
                result["locks"],
                len(result["cycles"]),
                result["reason"],
                result["generated"],
                result["final_bank"],
                "exact",
                result.get("paired_exact", result)["locks"],
                flush=True,
            )
    ranges, profiles = packed.arrays[-2:]
    possible = [set(map(int, profiles[a:b])) for a, b in zip(ranges, ranges[1:])]
    for result in rows:
        for trajectory in (result, result.get("paired_exact")):
            if trajectory is not None and trajectory["stop"]:
                trajectory["entry_known_stream"] = stopped_cycle_oracle(
                    book, possible, trajectory["seed"], trajectory["cycle_entry"]
                )
    assert "tensorflow" not in sys.modules
    hashes = {"book": book_hash}
    for name in ("overlay", "library"):
        with getattr(args, name).open("rb") as source:
            hashes[name] = file_digest(source, "sha256").hexdigest()
    summaries = {}
    for arm in args.arms:
        group = [row for row in rows if row["arm"] == arm]
        summaries[arm] = dict(
            bounded=summarize(group, args.cap),
            paired_exact=summarize([r.get("paired_exact", r) for r in group], args.cap),
        )
    with args.output.open("x") as handle:
        json.dump(
            dict(
                scope=__doc__,
                hashes=hashes,
                seeds=seeds,
                cohort_rng=args.cohort_rng,
                cap=args.cap,
                bounded_ms=args.ms,
                exact_ms=args.exact_ms,
                node_budget=args.nodes,
                exact_node_budget=args.exact_nodes,
                cache_bits=args.cache_bits,
                closure=closure,
                summary=summaries,
                rows=rows,
            ),
            handle,
            indent=2,
        )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
