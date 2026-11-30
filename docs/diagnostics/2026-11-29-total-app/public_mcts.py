"""Evaluate QTris MCTS with one public-history determinization per zero-garbage root."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from qtris.survival.game import MatchedEnv, PressureLaw, serialize, surge_potential
from qtris.survival.geometry_residual import checkpoint_hashes
from qtris.survival.public_mcts import (
    DEADLINE_MS,
    PublicMCTSController,
    anytime_from_fixed,
    freeze_warm_heap,
)
from qtris.training.attack_risk import resolve_checkpoint


def run_episode(
    controller,
    game,
    steps,
    enforce_deadline,
    trace=None,
    timing_probe=None,
    *,
    trace_pressure=False,
):
    controller.reset()
    timings, bank_path, misses = [], [], []
    counts, reasons = Counter(), Counter()
    pressure = Counter() if trace_pressure else None
    completed_round_work = []
    observation = game.public()
    died = False
    ready = 0
    stop_reason = "cap"
    for index in range(steps):
        if timing_probe is None:
            start = perf_counter()
            decision = controller.decide(observation)
            keys = serialize(decision.keys) if decision.keys else None
            elapsed = (perf_counter() - start) * 1000
        else:
            decision, keys, elapsed = timing_probe.choose(
                controller, observation, serialize
            )
        timings.append(elapsed)
        reasons[decision.reason] += 1
        if hasattr(controller, "last_completed_simulations"):
            completed_round_work.append(controller.last_completed_simulations)
        counts["mcts_attempts"] += decision.inference_attempted
        counts["mcts_matches"] += decision.used_inference
        if elapsed > DEADLINE_MS:
            misses.append(index)
            if enforce_deadline:
                stop_reason = "deadline"
                break
        elif keys is not None:
            ready += 1
        if keys is None:
            counts["coverage_failures"] += 1
            stop_reason = "no_keys"
            break

        before = int(observation["b2b_combo_garbage"][0])
        pending_before = int(observation["b2b_combo_garbage"][2])
        played = game.play(keys)
        if pressure is not None:
            waves, hole = game.arrivals[index]
            arrived = sum(waves)
            pending_after = int(played.observation["b2b_combo_garbage"][2])
            cancelled = min(played.attack, pending_before)
            pushed = pending_before + arrived - cancelled - pending_after
            assert 0 <= pushed <= pending_before - cancelled
            ledger = dict(
                incoming=arrived,
                hole=hole if arrived else None,
                pending_before=pending_before,
                pending_after=pending_after,
                cancelled=cancelled,
                pushed=pushed,
                uncancelled=played.attack - cancelled,
                surge=played.surge,
                broke=played.broke,
            )
            pressure.update(
                arrivals=int(arrived > 0),
                incoming=arrived,
                cancelled=cancelled,
                pushed=pushed,
                pushes=int(pushed > 0),
                uncancelled=ledger["uncancelled"],
                pending_locks=int(pending_before > 0),
                perfect_clears=int(bool(played.lines) and not game._board.any()),
            )
        if trace is not None:
            trace.append(
                dict(
                    keys=keys.tolist(),
                    pieces_before=observation["pieces"].tolist(),
                    pieces_after=played.observation["pieces"].tolist(),
                    board=((game._board != 0) * (1 << np.arange(10)))
                    .sum(axis=1)
                    .tolist(),
                    effect=[
                        played.bank,
                        int(played.observation["b2b_combo_garbage"][1]),
                        played.lines,
                        played.attack,
                        int(played.died),
                    ],
                )
            )
            if pressure is not None:
                trace[-1]["pressure"] = ledger
            if getattr(controller, "save_search_targets", False):
                trace[-1]["search_targets"] = [
                    [list(action), count]
                    for action, count in controller.last_visits.items()
                ]
                trace[-1]["decision_reason"] = decision.reason
        observation = played.observation
        bank_path.append(played.bank)
        counts["realized_attack"] += played.attack
        counts["productive_attack"] += played.productive
        counts["breaks"] += played.broke
        counts["activations"] += before < 0 <= played.bank
        counts["combo_uplift"] += played.combo_uplift
        counts["surge_bonus"] += played.surge
        died = played.died
        if died:
            stop_reason = "death"
            break

    locks = len(bank_path)
    terminal_bank = bank_path[-1] if bank_path else -1
    censored = not died and locks < steps
    cashable = None if censored else (0 if died else surge_potential(terminal_bank))
    result = dict(
        locks=locks,
        censored=censored,
        stop_reason=stop_reason,
        own_death=died,
        breaks=counts["breaks"],
        activations=counts["activations"],
        realized_attack=counts["realized_attack"],
        realized_app=counts["realized_attack"] / locks if locks else None,
        productive_attack=counts["productive_attack"],
        productive_app=counts["productive_attack"] / locks if locks else None,
        combo_uplift=counts["combo_uplift"],
        surge_bonus=counts["surge_bonus"],
        terminal_bank=terminal_bank,
        cashable_terminal_surge_potential=cashable,
        realized_plus_cashable_app=(counts["realized_attack"] + cashable) / locks
        if locks and cashable is not None
        else None,
        bank_path=bank_path,
        coverage_failures=counts["coverage_failures"],
        mcts_attempts=counts["mcts_attempts"],
        mcts_matches=counts["mcts_matches"],
        reasons=dict(reasons),
        latency_ms=dict(
            zip(
                ("median", "p95", "p99", "max"),
                np.percentile(timings, (50, 95, 99, 100)).tolist(),
            )
        ),
        timings=timings,
        completed_simulations_by_decision=completed_round_work,
        misses=len(misses),
        keys_ready_within_deadline=ready,
        timely_prefix_locks=misses[0] if misses else locks,
    )
    if pressure is not None:
        result["pressure"] = {
            **pressure,
            "terminal_pending": int(observation["b2b_combo_garbage"][2]),
        }
    return result


def prior_artifact(path):
    with path.open("rb") as artifact:
        return dict(path=str(path), sha256=file_digest(artifact, "sha256").hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=32000)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument(
        "--total-attack-credit",
        action="store_true",
        help="Search on generated attack plus the change in payable bank.",
    )
    parser.add_argument(
        "--row-cost",
        type=float,
        default=0.0,
        help="Subtract this attack credit per cleared row in total-attack search.",
    )
    parser.add_argument(
        "--pc-prior-bonus",
        type=float,
        default=0.0,
        help="Add this many logits per positive credit over two per row on a safe PC.",
    )
    parser.add_argument(
        "--oracle-afterstate-prior",
        type=Path,
        help="Add an experimental public low-board afterstate prior at search roots.",
    )
    parser.add_argument(
        "--oracle-afterstate-weight",
        type=float,
        help="Multiply the centered afterstate logits by this value (default 1).",
    )
    parser.add_argument(
        "--oracle-graph-book",
        type=Path,
        help="Merged PC10 graph used by the optional afterstate correction.",
    )
    parser.add_argument(
        "--oracle-graph-prior",
        type=Path,
        help="Fitted graph correction for the supplied afterstate prior and graph.",
    )
    parser.add_argument(
        "--save-search-targets",
        action="store_true",
        help="Save fixed-search visits mapped to exact executable keys on each lock.",
    )
    parser.add_argument("--sims", type=int, default=256)
    parser.add_argument("--leaves", type=int, default=8)
    parser.add_argument("--enforce-deadline", action="store_true")
    parser.add_argument(
        "--search-budget-ms",
        type=float,
        default=90.0,
        help="Decision time available to anytime search, including candidate generation.",
    )
    parser.add_argument(
        "--anytime",
        action="store_true",
        help="Return the latest complete search round before the deadline.",
    )
    parser.add_argument(
        "--freeze-warm-heap",
        action="store_true",
        help="Keep objects allocated through model warmup in the permanent GC generation during play.",
    )
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument(
        "--save-keys",
        action="store_true",
        help="Include replayable lock trajectories in the report.",
    )
    parser.add_argument(
        "--trace-key-timing",
        action="store_true",
        help="Record thread CPU, wall time and GC around key return.",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.count < 1 or args.sims < 0 or not 1 <= args.leaves <= 16:
        parser.error(
            "Expected positive steps and count, nonnegative sims and 1–16 leaves"
        )

    if args.anytime and args.save_search_targets:
        parser.error("Visit export requires fixed-budget search")
    if args.row_cost != 0 and not args.total_attack_credit:
        parser.error("--row-cost requires --total-attack-credit")
    if not 0 <= args.row_cost <= np.finfo(np.float32).max:
        parser.error("--row-cost must be finite and nonnegative")
    if not 0 <= args.pc_prior_bonus <= np.finfo(np.float32).max:
        parser.error("--pc-prior-bonus must be finite and nonnegative")
    if args.oracle_afterstate_weight is not None and (
        args.oracle_afterstate_prior is None
        or not 0 <= args.oracle_afterstate_weight <= np.finfo(np.float32).max
    ):
        parser.error(
            "--oracle-afterstate-weight requires a prior and a finite nonnegative value"
        )
    use_graph = (
        args.oracle_graph_book is not None or args.oracle_graph_prior is not None
    )
    if use_graph and any(
        path is None
        for path in (
            args.oracle_afterstate_prior,
            args.oracle_graph_book,
            args.oracle_graph_prior,
        )
    ):
        parser.error(
            "Use --oracle-graph-book and --oracle-graph-prior together with "
            "--oracle-afterstate-prior"
        )
    if args.output.exists():
        parser.error("Expected a fresh output path")
    root_prior = None
    prior_metadata = None
    graph_metadata = None
    weight = (
        1 if args.oracle_afterstate_weight is None else args.oracle_afterstate_weight
    )
    if args.oracle_afterstate_prior is not None:
        from oracle_afterstate import AfterstatePrior

        root_prior = AfterstatePrior.from_file(args.oracle_afterstate_prior)
        prior_metadata = dict(
            prior_artifact(args.oracle_afterstate_prior), weight=weight
        )
    if use_graph:
        from oracle_graph_prior import CombinedAfterstatePrior, GraphPrior

        graph = GraphPrior.from_files(
            args.oracle_graph_book,
            args.oracle_graph_prior,
            parent_sha256=prior_metadata["sha256"],
        )
        root_prior = CombinedAfterstatePrior(root_prior, graph)
        graph_metadata = dict(
            book=prior_artifact(args.oracle_graph_book),
            fit=prior_artifact(args.oracle_graph_prior),
        )
    with ExitStack() as stack:
        player = PublicMCTSController(
            args.checkpoint,
            args.sims,
            args.leaves,
            f"/{args.device}:0",
            root_prior=root_prior,
            root_prior_weight=weight,
        )
        player.searcher.cfg.total_attack_credit = args.total_attack_credit
        player.searcher.cfg.row_cost = args.row_cost
        player.searcher.cfg.pc_prior_bonus = args.pc_prior_bonus
        player.save_search_targets = args.save_search_targets
        if args.anytime:
            player = anytime_from_fixed(player, args.search_budget_ms)
            stack.callback(player.close)
        timing_probe = None
        if args.trace_key_timing:
            from public_mcts_timing import KeyReturnProbe

            timing_probe = stack.enter_context(KeyReturnProbe())
            if args.anytime:
                player.timing_probe = timing_probe
        frozen_objects = (
            stack.enter_context(freeze_warm_heap()) if args.freeze_warm_heap else 0
        )
        results = dict(
            frozen_objects=frozen_objects,
            anytime=args.anytime,
            total_attack_credit=args.total_attack_credit,
            row_cost=args.row_cost,
            pc_prior_bonus=args.pc_prior_bonus,
            oracle_afterstate_prior=prior_metadata,
            save_search_targets=args.save_search_targets,
            search_budget_ms=args.search_budget_ms if args.anytime else None,
            cap=args.steps,
            checkpoint=str(args.checkpoint),
            checkpoint_sha256=checkpoint_hashes(resolve_checkpoint(args.checkpoint)),
            sims=args.sims,
            leaves=args.leaves,
            device=args.device,
            determinization="one public-history sample per root",
            deadline_ms=DEADLINE_MS,
            enforce_deadline=args.enforce_deadline,
            episodes=[],
        )
        if graph_metadata is not None:
            results["oracle_graph_prior"] = graph_metadata
        seeds = args.seeds or range(args.seed, args.seed + args.count)
        for seed in seeds:
            game = MatchedEnv(seed, PressureLaw(), args.steps)
            trace = [] if args.save_keys or args.save_search_targets else None
            row = run_episode(
                player, game, args.steps, args.enforce_deadline, trace, timing_probe
            )
            if trace is not None:
                row["trajectory"] = trace
            if timing_probe is not None:
                row["key_timing"] = timing_probe.drain()
            row["seed"] = seed
            results["episodes"].append(row)
            if graph_metadata is not None:
                graph_metadata["support"] = dict(root_prior.support)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            print(
                seed,
                row["locks"],
                row["realized_plus_cashable_app"],
                row["breaks"],
                row["own_death"],
                row["misses"],
                row["latency_ms"],
                flush=True,
            )


if __name__ == "__main__":
    main()
