"""Train, qualify, and evaluate immutable survival-first policy bundles."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from TetrisEnv.Moves import Keys

from .controller import Controller
from .game import MatchedEnv, PressureLaw, surge_potential, timed_choice
from .learning import audit_episode, collect_episode, joint_bounds
from .model import Provenance, read_manifest
from .worker import InferenceWorker


RULES = "qtris-keyplay-stationary-kick-v1"
OBSERVATION = "own24-five-total-history-v1"
GATE = "all-keeps-h24-10pct-5pp-v1"
GROUPS = ("pending", "no_pending")
FALLBACK_POLICY = "deterministic-preserving-fallback-v1"
IMITATION_METHOD = "zero-garbage-imitation-v1"


def pressure(args):
    paths = ()
    if args.traces is not None:
        paths = tuple(sorted(args.traces.glob("*.npy")))
        if not paths:
            raise ValueError(f"no trace files in {args.traces}")
    return PressureLaw(args.chance, paths)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_bundle(path):
    data = json.loads((path / "run.json").read_text())
    if (data["rules"], data["observation"], data["gate"]) != (RULES, OBSERVATION, GATE):
        raise ValueError(f"incompatible survival-first profile in {path}")
    exported = read_manifest(path / "player.npz", kind="inference")
    training = read_manifest(path / "training.npz", kind="checkpoint")
    if (
        training != exported
        or exported.fingerprint != data["weights"]
        or exported.provenance != Provenance(data["continuation"], data["law"])
        or exported.ranking != (data.get("method") == IMITATION_METHOD)
    ):
        raise ValueError("checkpoint and run metadata disagree")
    if exported.ranking:
        collector = read_manifest(path / "collector.npz", kind="inference")
        teacher_seeds = data["teacher"]["seeds"]
        learner_seeds = data["learner"]["seeds"]
        start = data["init_seed"]
        count = len(teacher_seeds)
        if (
            not collector.ranking
            or collector.fingerprint != data["collector_weights"]
            or collector.provenance != Provenance(FALLBACK_POLICY, PressureLaw().name)
            or data["law"] != PressureLaw().name
            or data["continuation"]
            != f"{FALLBACK_POLICY}+learner/{collector.fingerprint}"
            or not count
            or teacher_seeds != list(range(start, start + count))
            or learner_seeds != list(range(start + count, start + 2 * count))
            or data["training_seeds"] != teacher_seeds + learner_seeds
        ):
            raise ValueError("imitation collector and training lineage disagree")
    return data


def _qualification(path, data):
    audit = path / "qualification.json"
    if not audit.exists():
        return None
    report = json.loads(audit.read_text())
    if (
        report["weights"] != data["weights"]
        or report["gate"] != GATE
        or report["rules"] != RULES
        or report["observation"] != OBSERVATION
        or report["law"] != data["law"]
    ):
        raise ValueError("qualification belongs to a different policy or law")
    if (
        not report["groups"]
        or not set(report["groups"]).issubset(GROUPS)
        or type(report["lock_limit"]) is not int
        or report["lock_limit"] < 1
        or not isinstance(report["reference_id"], str)
    ):
        raise ValueError("invalid qualification scope")
    return report


def _eligible_groups(data, report, law):
    if law is None or report is None or law.name != data["law"]:
        return []
    if report["reference_id"] != law.reference_id:
        return []
    groups = report["groups"]
    return (
        sorted(groups)
        if all(item["qualified"] is True for item in groups.values())
        else []
    )


def policy_groups(path, data, law=None):
    return _eligible_groups(data, _qualification(path, data), law)


def open_controller(
    stack, path, *, law=None, proposal_groups=None, forecast_lock_limit=None
):
    data = read_bundle(path)
    if proposal_groups is None:
        report = _qualification(path, data)
        groups = _eligible_groups(data, report, law)
        forecast_lock_limit = report["lock_limit"] if groups else 0
    else:
        if law is None or law.name != data["law"] or not forecast_lock_limit:
            raise ValueError("qualification requires a matching law and lock limit")
        groups = proposal_groups
    worker = stack.enter_context(InferenceWorker(path / "player.npz"))
    return Controller(
        worker,
        {
            "forecast_groups": groups,
            "forecast_lock_limit": forecast_lock_limit,
            "risk_margin": 0.0,
        },
    )


def seeds(args):
    return list(range(args.seed, args.seed + args.episodes))


def train(args):
    import tensorflow as tf

    from .model import (
        build_model,
        export_numpy,
        restore_checkpoint,
        save_checkpoint,
        train_step,
    )

    law = pressure(args)
    output = args.output
    if output.exists():
        raise ValueError(f"output already exists: {output}; select a fresh directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(args.seed)
    model = build_model()
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    parent_id = FALLBACK_POLICY
    used_seeds, used_sources = set(), set()
    updates = branches = resolved = 0
    with ExitStack() as stack:
        if args.initial is None:
            controller = Controller()
        else:
            parent = read_bundle(args.initial)
            old = read_manifest(args.initial / "training.npz")
            if old.ranking:
                raise ValueError("outcome training requires an outcome checkpoint")
            if old != read_manifest(args.initial / "player.npz"):
                raise ValueError("training checkpoint and export disagree")
            restore_checkpoint(
                args.initial / "training.npz", model, optimizer, old.provenance
            )
            groups = policy_groups(args.initial, parent, law=law)
            config_id = (
                sha256((args.initial / "qualification.json").read_bytes()).hexdigest()
                if groups
                else "exact"
            )
            parent_id = f"{old.fingerprint}/{GATE}/{config_id}"
            controller = open_controller(stack, args.initial, law=law)
            used_seeds.update(parent["training_seeds"])
            used_sources.update(parent["training_sources"])
            audit = args.initial / "qualification.json"
            if audit.is_file():
                previous_audit = json.loads(audit.read_text())
                used_seeds.update(previous_audit["seeds"])
                used_sources.update(previous_audit["sources"])
        with TemporaryDirectory(prefix=".survival-build-", dir=output.parent) as stage:
            directory = Path(stage) / "bundle"
            directory.mkdir()
            examples = directory / "examples"
            examples.mkdir()
            for seed in seeds(args):
                for lock, inputs, labels, outcomes, source in collect_episode(
                    controller, seed, law, args.roots, args.alternatives, args.stride
                ):
                    np.savez_compressed(
                        examples / f"seed{seed}-lock{lock}.npz",
                        **inputs,
                        **labels,
                        seed=seed,
                        root_lock=lock,
                        continuation=parent_id,
                        pressure_law=law.name,
                        trace_source=source or "",
                        rules=RULES,
                        observation_version=OBSERVATION,
                    )
                    train_step(model, optimizer, inputs, labels)
                    updates += 1
                    branches += len(outcomes)
                    resolved += sum(row.resolved for row in outcomes.values())
                    if source:
                        used_sources.add(source)
            if not updates:
                raise RuntimeError("collection produced no training roots")
            used_seeds.update(seeds(args))
            prov = Provenance(parent_id, law.name)
            save_checkpoint(directory / "training.npz", model, optimizer, prov)
            export_numpy(directory / "player.npz", model, prov)
            fingerprint = read_manifest(directory / "player.npz").fingerprint
            data = dict(
                weights=fingerprint,
                continuation=parent_id,
                law=law.name,
                rules=RULES,
                observation=OBSERVATION,
                gate=GATE,
                training_seeds=sorted(used_seeds),
                training_sources=sorted(used_sources),
                updates=updates,
                branches=branches,
                resolved_branches=resolved,
                optimizer_steps=int(optimizer.iterations.numpy()),
            )
            save_json(directory / "run.json", data)
            directory.rename(output)
    return dict(bundle=str(output), **data)


def run_episode(
    controller, env, locks, *, record_review_details=False, replay_steps=None
):
    observation = env.public()
    controller.reset()
    productive = breaks = entered = combo_uplift = setups = 0
    setup_span = clear_span = combo_bonus = idle = 0
    realized = surge = outgoing = failures = 0
    hold_uses = hold_swaps = 0
    first_hold_lock = None
    rebuild_start = None
    rebuilds = []
    banks, decisions, past_attack = [], [], []
    reasons = Counter()
    died = False
    stop_reason = "cap"
    neural_decisions = inference_attempts = incomplete_decisions = 0
    for lock in range(locks):
        decision, action, elapsed = timed_choice(controller, observation)
        decisions.append(elapsed)
        neural_decisions += int(decision.used_inference)
        if record_review_details:
            inference_attempts += int(decision.inference_attempted)
            incomplete_decisions += int(not decision.coverage_complete)
        reasons[decision.reason] += 1
        if action is None:
            failures += int(not decision.keys)
            stop_reason = "deadline" if elapsed > 100 else "no_keys"
            break
        result = env.play(action)
        if replay_steps is not None:
            replay_steps.append(
                dict(
                    keys=action.tolist(),
                    pieces_before=observation["pieces"].tolist(),
                    pieces_after=result.observation["pieces"].tolist(),
                    board=((env._board != 0) * (1 << np.arange(10)))
                    .sum(axis=1)
                    .tolist(),
                    effect=[
                        result.bank,
                        int(result.observation["b2b_combo_garbage"][1]),
                        result.lines,
                        result.attack,
                        int(result.died),
                    ],
                )
            )
        if Keys.HOLD in action:
            hold_uses += 1
            hold_swaps += int(observation["pieces"][1] != 0)
            if first_hold_lock is None:
                first_hold_lock = lock + 1
        old_bank = int(observation["b2b_combo_garbage"][0])
        building = result.bank > old_bank
        if not result.lines:
            idle += 1
            clear_span = combo_bonus = 0
        elif building:
            if not clear_span:
                setup_span = idle
            idle = 0
            clear_span += 1
            combo_bonus += result.combo_uplift
            if setup_span >= 2 and clear_span >= 3 and combo_bonus > 0:
                setups += 1
                setup_span = 0
        else:
            idle = clear_span = combo_bonus = 0
        if old_bank == -1 and result.bank >= 0:
            entered += 1
        if result.broke:
            rebuild_start = lock
        elif rebuild_start is not None and result.bank >= 0:
            rebuilds.append(lock - rebuild_start)
            rebuild_start = None
        realized += result.attack
        productive += result.productive
        past_attack.append(result.productive)
        banks.append(result.bank)
        breaks += result.broke
        combo_uplift += result.combo_uplift
        surge += result.surge
        outgoing += result.outgoing_on_surge
        observation = result.observation
        died = result.died
        if died:
            stop_reason = "death"
            break
    n = len(banks)
    terminal_bank = banks[-1] if n else int(observation["b2b_combo_garbage"][0])
    terminal_potential = surge_potential(terminal_bank)
    cashable_potential = 0 if died else terminal_potential
    if stop_reason in ("deadline", "no_keys"):
        cashable_potential = None
    report = dict(
        locks=n,
        stop_reason=stop_reason,
        completed_cap=stop_reason == "cap",
        hold_uses=hold_uses,
        hold_swaps=hold_swaps,
        first_hold_lock=first_hold_lock,
        neural_decisions=neural_decisions,
        fallback_decisions=len(decisions) - neural_decisions,
        own_death=died,
        breaks=breaks,
        activations=entered,
        bank_path=banks,
        terminal_bank=terminal_bank,
        rebuild_locks_to_activation=rebuilds,
        realized_attack=realized,
        realized_app=realized / n if n else None,
        productive_attack=productive,
        productive_app=productive / n if n else None,
        ordinary_attack=realized - productive - surge,
        terminal_surge_potential=terminal_potential,
        cashable_terminal_surge_potential=cashable_potential,
        realized_plus_cashable_app=(realized + cashable_potential) / n
        if n and cashable_potential is not None
        else None,
        last_half_app=float(np.mean(past_attack[n // 2 :])) if n else None,
        paid_setup_combos=setups,
        combo_uplift=combo_uplift,
        surge_bonus=surge,
        outgoing_attack_on_surge=outgoing,
        coverage_failures=failures,
        reasons=dict(reasons),
        timings=decisions,
    )
    if record_review_details:
        report.update(
            productive_attack_path=past_attack,
            inference_attempts=inference_attempts,
            incomplete_candidate_decisions=incomplete_decisions,
        )
    return report


def evaluate(args):
    law = pressure(args)
    legacy = getattr(args, "controller", None) == "legacy-attention"
    geometry_residual = getattr(args, "geometry_residual", None)
    data = None if legacy else read_bundle(args.checkpoint)
    report = None if legacy else _qualification(args.checkpoint, data)
    episode_seeds = seeds(args)
    start = perf_counter()
    with ExitStack() as stack:
        if legacy:
            from .legacy_attention import open_legacy_controllers

            (policy,), (checkpoint,) = open_legacy_controllers(
                stack, args.checkpoint, geometry_residuals=(geometry_residual,)
            )
        else:
            policy = open_controller(stack, args.checkpoint, law=law)
        ready_ms = (perf_counter() - start) * 1000
        episodes = []
        timings = []
        archive_games = []
        for seed in episode_seeds:
            game = MatchedEnv(seed, law, args.steps)
            trace = [] if law.chance == 0 and not law.traces else None
            row = run_episode(policy, game, args.steps, replay_steps=trace)
            if trace is not None:
                archive_games.append(
                    dict(
                        seed=seed,
                        trajectory=trace,
                        locks=row["locks"],
                        died=row["own_death"],
                        counts=dict(
                            attack=row["realized_attack"], breaks=row["breaks"]
                        ),
                        payable=row["cashable_terminal_surge_potential"],
                    )
                )
            measured = row.pop("timings")
            row["misses"] = sum(x > 100 for x in measured)
            row["seed"] = seed
            row["trace_source"] = game.trace_source
            timings.extend(measured)
            episodes.append(row)
    if archive_games:
        from qtris.demo.replay_archive import archive_evaluation

        archive_evaluation(
            archive_games,
            title=f"{getattr(args, 'controller', 'Survival-first')} · {Path(args.checkpoint).name}",
            cap=args.steps,
            source=str(args.checkpoint),
            category="attention" if legacy and not geometry_residual else "public",
        )
    evaluated_seeds = set(episode_seeds)
    evaluated_sources = {row["trace_source"] for row in episodes if row["trace_source"]}
    result = dict(
        law=law.name,
        reference_id=law.reference_id,
        enabled_forecast_groups=_eligible_groups(data, report, law),
        episodes=episodes,
        startup_ms=ready_ms,
        latency_ms=dict(
            zip(
                ("median", "p95", "p99", "max"),
                np.percentile(timings, [50, 95, 99, 100]).tolist(),
            )
        ),
        deadline_misses=sum(x > 100 for x in timings),
        trained_on_evaluated_seed=bool(evaluated_seeds & set(data["training_seeds"]))
        if data is not None
        else None,
        trained_on_evaluated_trace=bool(
            evaluated_sources & set(data["training_sources"])
        )
        if data is not None
        else None,
        qualified_on_evaluated_seed=(
            bool(evaluated_seeds & set(report["seeds"])) if report else None
        ),
        qualified_on_evaluated_trace=(
            bool(evaluated_sources & set(report["sources"])) if report else None
        ),
    )
    if legacy:
        result.update(controller="legacy-attention", checkpoint=checkpoint)
        if geometry_residual is not None:
            result["geometry_residual"] = str(geometry_residual)
    return result


def qualify(args):
    law = pressure(args)
    path = args.checkpoint
    data = read_bundle(path)
    if data.get("method") == IMITATION_METHOD:
        raise ValueError("imitation-only training provides no forecast spend authority")
    target = path / "qualification.json"
    if target.exists():
        raise ValueError("this frozen policy already has a qualification result")
    world_seeds = Random(f"qualification-worlds-v1/{args.seed}").sample(
        range(1, 2147483647), args.episodes
    )
    opportunities = Random(f"qualification-locks-v1/{args.seed}")
    if data["law"] != law.name or set(world_seeds) & set(data["training_seeds"]):
        raise ValueError(
            "qualification needs the checkpoint's pressure law and fresh seeds"
        )
    source_ids = {sha256(p.read_bytes()).hexdigest() for p in law.traces}
    if len(source_ids) != len(law.traces):
        raise ValueError("qualification requires distinct trace sources")
    if source_ids & set(data["training_sources"]):
        raise ValueError("use trace files held out from the entire training lineage")
    groups = sorted(set(args.groups))
    records = {name: [] for name in groups}
    used_sources = set()
    with ExitStack() as stack:
        controller = open_controller(
            stack, path, law=law, proposal_groups=groups, forecast_lock_limit=args.steps
        )
        for seed in world_seeds:
            _, source = law.events(seed, 0)
            if source is not None:
                if source in used_sources:
                    continue
                used_sources.add(source)
            sample = audit_episode(
                controller, seed, law, opportunities.randrange(args.steps)
            )
            if sample is not None:
                group, pair = sample
                records[group].append(pair)
    report = dict(
        weights=data["weights"],
        gate=GATE,
        rules=RULES,
        observation=OBSERVATION,
        law=law.name,
        seeds=world_seeds,
        reference_id=law.reference_id,
        lock_limit=args.steps,
        sources=sorted(used_sources),
        groups=joint_bounds(records, groups),
    )
    # Publish only a finished audit. A competing run cannot replace a decision.
    with TemporaryDirectory(dir=path) as tmp:
        finished = Path(tmp) / "result.json"
        save_json(finished, report)
        target.hardlink_to(finished)
    return report
