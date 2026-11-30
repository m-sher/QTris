"""Estimate public postdecision values from realized attention-policy rollouts."""

import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from distill_preview import checkpoint_fingerprint, read_data, write_data
from fit_pairs import batches, split_groups
from geometry_fit import occupancy
from offline_frontier import BITS
from qtris.survival.geometry_residual import board_height


HORIZONS = np.array([16, 48, 96], dtype=np.int32)
TARGETS = (
    "productive",
    "realized",
    "earned_bank_levels",
    "payable_bank_delta",
    "cells_delta",
    "cells_spent",
    "breaks",
    "death",
    "debt_adjusted_credit",
)
HEADS = (0, 3, 4, 6, 7)
BOARD_BITS = np.uint16(1) << np.arange(10, dtype=np.uint16)
HEIGHT = np.arange(40, 0, -1)[:, None]
PIECES = np.eye(9, dtype=np.float32)
DATA = "qtris-observed-rollout-values-v1"
BUNDLE = "qtris-public-afterstate-value-v1"
MATERIAL_RATE = 1.2


def payable(bank):
    return np.where(bank >= 4, bank, 0)


@dataclass(frozen=True)
class Step:
    board: np.ndarray
    pieces: np.ndarray
    move: np.ndarray
    bank: int
    combo: int
    cost: float
    productive: int
    attack: int
    earned: int
    broke: bool
    died: bool


def observed_step(world, batch, action):
    bank, combo, _, attack, died = map(int, batch.effects[action])
    return Step(
        batch.boards[action].copy(),
        batch.next_pieces[action].copy(),
        batch.moves[action].copy(),
        bank,
        combo,
        float(batch.board_cost[action]),
        attack if bank > world.bank else 0,
        attack,
        max(bank - world.bank, 0),
        world.bank >= 0 and bank < 0,
        bool(died),
    )


def resolved_windows(steps, selected):
    """Measure future returns after selected locks, retaining cap censoring."""
    selected = np.asarray(selected, dtype=np.int32)
    banks = np.asarray([step.bank for step in steps])
    cells = BITS[np.stack([step.board for step in steps])].sum(axis=1, dtype=np.int32)
    counters = np.asarray(
        [(step.productive, step.attack, step.earned, step.broke) for step in steps]
    )
    prefix = np.cumsum(counters, axis=0)
    stop = np.minimum(selected[:, None] + HORIZONS, len(steps) - 1)
    observed = stop - selected[:, None]
    dead = steps[-1].died & (stop == len(steps) - 1)
    resolved = (observed == HORIZONS) | dead
    outcome = prefix[stop] - prefix[selected, None]
    potential = np.where(dead, 0, payable(banks[stop])) - payable(banks[selected, None])
    volume = cells[stop] - cells[selected, None]
    debt = np.maximum(-volume, 0)
    adjusted = outcome[..., 0] + potential - MATERIAL_RATE * debt / 4
    targets = np.stack(
        (
            outcome[..., 0],
            outcome[..., 1],
            outcome[..., 2],
            potential,
            volume,
            debt,
            outcome[..., 3],
            dead,
            adjusted,
        ),
        axis=-1,
    )
    return targets.astype(np.float32), resolved, observed.astype(np.int16)


def sample_columns(steps, selected, seed, starting_lock=0, alternative=False):
    returns, complete, observed = resolved_windows(steps, selected)
    chosen = [steps[i] for i in selected]
    n = len(chosen)
    return dict(
        board=np.stack([step.board for step in chosen]),
        pieces=np.asarray([step.pieces for step in chosen], dtype=np.int8),
        move=np.asarray([step.move for step in chosen], dtype=np.int8),
        bank=np.asarray([step.bank for step in chosen], dtype=np.int32),
        combo=np.asarray([step.combo for step in chosen], dtype=np.int32),
        cost=np.asarray([step.cost for step in chosen], dtype=np.float32),
        seed=np.full(n, seed, dtype=np.int64),
        lock=np.asarray(selected, np.int32) + starting_lock,
        alternative=np.full(n, alternative),
        immediate_death=np.asarray([step.died for step in chosen]),
        game_died=np.full(n, steps[-1].died),
        game_bank=np.full(n, steps[-1].bank, np.int32),
        game_locks=np.full(n, len(steps), np.int32),
        returns=returns,
        resolved=complete,
        observed=observed,
    )


def distinct_alternative(batch, start, stop, action, bank):
    slots = np.arange(start, stop)
    effects = batch.effects[slots]
    same = (
        np.all(batch.boards[slots] == batch.boards[action], axis=1)
        & np.all(batch.next_pieces[slots] == batch.next_pieces[action], axis=1)
        & np.all(effects == batch.effects[action], axis=1)
    )
    eligible = slots[(effects[:, 4] == 0) & (effects[:, 0] >= bank) & ~same]
    if not len(eligible):
        return None
    order = np.lexsort(
        (eligible, batch.board_cost[eligible], -batch.effects[eligible, 3])
    )
    return int(eligible[order[0]])


def inclusive_credit(before, after, future):
    end_cells = int(BITS[after.board].sum()) + future[:, 4]
    debt = np.maximum(int(BITS[before.board].sum()) - end_cells, 0)
    immediate_bank = int(payable(after.bank) - payable(before.bank))
    return (
        after.productive
        + immediate_bank
        + future[:, 0]
        + future[:, 3]
        - MATERIAL_RATE * debt / 4
    )


def generate(player, worlds, cap, on_action):
    for lock in range(cap):
        live = [i for i, world in enumerate(worlds) if not world.died]
        if not live:
            break
        batch, moves = player.decide([worlds[i] for i in live])
        for j, (i, action) in enumerate(zip(live, moves, strict=True)):
            world = worlds[i]
            on_action(i, j, world, batch, action, lock)
            world.play(batch, action)


def collect(args):
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from branches import Rollouts, reset
    from qtris.training.attack_risk import resolve_checkpoint

    checkpoint = resolve_checkpoint(args.checkpoint.resolve())
    player = Rollouts(checkpoint)
    seeds = list(range(args.seed, args.seed + args.games))
    datasets, games, paired = [], [], []
    started = perf_counter()
    for cohort in batches(seeds, args.batch_games):
        seq = [[] for _ in cohort]
        worlds = [reset(seed, args.steps + int(HORIZONS[-1])) for seed in cohort]
        alternatives, alternative_counts = [], np.zeros(len(cohort), dtype=np.int32)

        def record(i, j, world, batch, action, lock):
            seq[i].append(observed_step(world, batch, action))
            if (
                lock
                and lock % args.alternative_stride == 0
                and alternative_counts[i] < args.alternatives
            ):
                alternative = distinct_alternative(
                    batch, *batch.offsets[j : j + 2], action, world.bank
                )
                if alternative is not None:
                    other = copy(world)
                    first = observed_step(other, batch, alternative)
                    other.play(batch, alternative)
                    alternatives.append((cohort[i], lock, other, [first]))
                    alternative_counts[i] += 1

        generate(player, worlds, args.steps, record)
        forced_roots = {(seed, lock) for seed, lock, _, _ in alternatives}
        primary = dict(zip(cohort, seq, strict=True))
        for i, (seed, world) in enumerate(zip(cohort, worlds, strict=True)):
            locks = [
                j
                for j in range(len(seq[i]))
                if j % args.stride == 0 or (seed, j) in forced_roots
            ]
            datasets.append(sample_columns(seq[i], locks, seed))
            games.append(dict(seed=seed, **world.summary()))
        for group in batches(alternatives, args.batch_games):

            def record_branch(i, _j, world, batch, action, _lock):
                group[i][3].append(observed_step(world, batch, action))

            generate(
                player, [entry[2] for entry in group], int(HORIZONS[-1]), record_branch
            )
            for seed, lock, world, history in group:
                branch = sample_columns(history, [0], seed, lock, alternative=True)
                datasets.append(branch)
                original, original_known, _ = resolved_windows(primary[seed], [lock])
                comparable = original_known[0] & branch["resolved"][0]
                pre, chosen = primary[seed][lock - 1 : lock + 1]
                gains = inclusive_credit(
                    pre, history[0], branch["returns"][0]
                ) - inclusive_credit(pre, chosen, original[0])
                paired.append(
                    dict(
                        seed=seed,
                        lock=lock,
                        continuation=len(history) - 1,
                        died=world.died,
                        comparable=comparable.tolist(),
                        sampled_credit_delta=[
                            float(gain) if known else None
                            for gain, known in zip(gains, comparable, strict=True)
                        ],
                    )
                )
        print(len(games), "roll-in games", len(paired), "forced branches", flush=True)
    arrays = {
        name: np.concatenate([data[name] for data in datasets]) for name in datasets[0]
    }
    write_data(
        args.output,
        arrays,
        dict(
            format=DATA,
            checkpoint=checkpoint,
            checkpoint_sha256=checkpoint_fingerprint(checkpoint),
            collect_seeds=seeds,
            cap=args.steps,
            stride=args.stride,
            games=games,
            alternatives=paired,
            horizons=HORIZONS.tolist(),
            targets=TARGETS,
            material_rate=MATERIAL_RATE,
            observed_semantics="Future locks after the recorded action; death resolves earlier windows; living caps censor.",
            alternative_semantics="Distinct live keep, then the same frozen continuation and matched raw draws.",
            seconds=perf_counter() - started,
        ),
    )


def state_features(board, pieces, bank, combo, cost):
    """Encode only the public postdecision board and still-known ordered previews."""
    cells = occupancy(board)
    height = (cells * HEIGHT).max(axis=1)
    max_height = board_height(cells)
    surface_rows = np.minimum(40 - max_height[:, None] + np.arange(8), 39)
    surface = cells[np.arange(len(board))[:, None], surface_rows]
    occlusion = height - cells.sum(axis=1)
    unknown = pieces < 0
    return np.column_stack(
        (
            cells[:, -8:].reshape(len(board), -1),
            surface.reshape(len(board), -1),
            height / 22,
            np.minimum(occlusion, 16) / 16,
            np.clip(np.diff(height), -10, 10) / 10,
            PIECES[pieces + 1].reshape(len(board), -1),
            unknown,
            np.log1p(np.maximum(bank, 0)) / 5,
            bank >= 0,
            bank >= 4,
            np.clip(combo, -1, 10) / 10,
            max_height / 22,
            cells.sum(axis=(1, 2)) / 220,
            np.minimum(cost, 400) / 160,
        )
    ).astype(np.float32)


def normalized_targets(data):
    values = data["returns"][..., HEADS].copy()
    values[..., :3] /= HORIZONS[:, None] * np.array([1, 1, 4], dtype=np.float32)
    values[..., 3] = values[..., 3] > 0
    mask = np.repeat(data["resolved"][..., None], len(HEADS), axis=2)
    mask &= ~data["immediate_death"][:, None, None]
    return values, mask


def event_probability(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -25, 25)))


def calibration(values, mask, prediction, rows):
    report = {}
    for h, horizon in enumerate(HORIZONS):
        head = {}
        for j, key in enumerate(
            (
                "productive_per_lock",
                "bank_delta_per_lock",
                "cell_delta_per_four",
                "break",
                "death",
            )
        ):
            observed = rows[mask[rows, h, j]]
            actual = values[observed, h, j]
            predicted = prediction[observed, h, j]
            if not len(observed):
                head[key] = dict(count=0)
                continue
            if j >= 3:
                predicted = event_probability(predicted)
                edges = np.minimum((10 * predicted).astype(int), 9)
                reliability = [
                    dict(
                        count=int(count.sum()),
                        predicted=float(predicted[count].mean()),
                        observed=float(actual[count].mean()),
                    )
                    for i in range(10)
                    if (count := edges == i).any()
                ]
                head[key] = dict(
                    count=len(observed),
                    positives=int(actual.sum()),
                    brier=float(np.mean((actual - predicted) ** 2)),
                    predicted=float(predicted.mean()),
                    observed=float(actual.mean()),
                    reliability=reliability,
                )
            else:
                head[key] = dict(
                    count=len(observed),
                    mae=float(np.abs(actual - predicted).mean()),
                    predicted=float(predicted.mean()),
                    observed=float(actual.mean()),
                )
        report[str(horizon)] = head
    return report


def fit(args):
    data, source = read_data(args.dataset, DATA)
    if source["horizons"] != HORIZONS.tolist() or tuple(source["targets"]) != TARGETS:
        raise ValueError("Unrecognized rollout value targets")
    count = len(data["seed"])
    if (
        data["pieces"].shape != (count, 7)
        or np.any((data["pieces"] < -1) | (data["pieces"] > 7))
        or np.any(data["pieces"][:, -1] != -1)
        or data["board"].shape != (count, 40)
        or np.any(data["board"] > 1023)
        or data["returns"].shape != (count, len(HORIZONS), len(TARGETS))
        or not np.isfinite(data["returns"]).all()
        or not np.isfinite(data["cost"]).all()
    ):
        raise ValueError("Invalid public afterstates or horizon targets")
    values, mask = normalized_targets(data)
    groups = data["seed"]
    rng = np.random.default_rng(args.seed)
    train, validate = split_groups(groups, mask.any(axis=(1, 2)), None, rng)
    train, validate = (
        split[mask[split].any(axis=(1, 2))] for split in (train, validate)
    )
    inputs = np.concatenate(
        [
            state_features(
                *(data[k][part] for k in ("board", "pieces", "bank", "combo", "cost"))
            )
            for part in batches(np.arange(len(groups)), 2048)
        ]
    )
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    network = tf.keras.Sequential(
        [
            tf.keras.layers.Input((inputs.shape[1],)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(len(HORIZONS) * len(HEADS)),
        ]
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)

    def predict(x):
        return tf.reshape(network(x), (-1, len(HORIZONS), len(HEADS)))

    @tf.function(reduce_retracing=True)
    def update(x, target, known):
        with tf.GradientTape() as tape:
            result = predict(x)
            error = tf.abs(result[..., :3] - target[..., :3])
            numeric = tf.where(error <= 0.25, 2 * error**2, error - 0.125)
            events = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=target[..., 3:], logits=result[..., 3:]
            )
            losses = tf.concat((numeric, events), axis=-1)
            weight = tf.cast(known, losses.dtype)
            loss = tf.math.divide_no_nan(
                tf.reduce_sum(weight * losses), tf.reduce_sum(weight)
            )
        optimizer.apply_gradients(
            zip(
                tape.gradient(loss, network.trainable_variables),
                network.trainable_variables,
            )
        )
        return loss

    for epoch in range(args.epochs):
        losses = [
            float(update(inputs[part], values[part], mask[part]))
            for part in batches(rng.permutation(train), args.batch)
        ]
        print(epoch + 1, float(np.mean(losses)), flush=True)
    result = np.concatenate(
        [
            predict(inputs[part]).numpy()
            for part in batches(np.arange(len(groups)), args.batch)
        ]
    )
    write_data(
        args.output,
        {f"w{i}": weight for i, weight in enumerate(network.get_weights())},
        dict(
            format=BUNDLE,
            dataset=str(args.dataset),
            dataset_sha256=source["sha256"],
            checkpoint=source["checkpoint"],
            checkpoint_sha256=source["checkpoint_sha256"],
            collect_seeds=source["collect_seeds"],
            horizons=HORIZONS.tolist(),
            features=inputs.shape[1],
            train_seeds=np.unique(groups[train]).tolist(),
            validation_seeds=np.unique(groups[validate]).tolist(),
            train_rows=len(train),
            validation_rows=len(validate),
            epochs=args.epochs,
            lr=args.lr,
            optimizer_steps=int(optimizer.iterations.numpy()),
            calibration=calibration(values, mask, result, validate),
            material_rate=MATERIAL_RATE,
        ),
    )


class ValueResidual:
    """Rank live keeps with a bounded CPU residual from the fitted continuation."""

    def __init__(self, weights, args):
        self.weights = weights
        self.args = args
        self.horizon = int(np.flatnonzero(HORIZONS == args.horizon)[0])

    def predict(self, board, pieces, bank, combo, cost):
        value = state_features(board, pieces, bank, combo, cost)
        for i in (0, 2, 4):
            value = value @ self.weights[i] + self.weights[i + 1]
            if i < 4:
                np.maximum(value, 0, out=value)
        return value.reshape(-1, len(HORIZONS), len(HEADS))[:, self.horizon]

    def shortlist(self, logits, effects, bank):
        live = np.flatnonzero((effects[:, 4] == 0) & (effects[:, 0] >= bank))
        if len(live) < 2:
            return np.empty(0, dtype=np.intp)
        ordered = live[np.argsort(-logits[live], kind="stable")]
        close = ordered[logits[ordered] >= logits[ordered[0]] - self.args.bound]
        return close[: self.args.proposals]

    def objective(self, predictions, root_board, after, before_bank, effects):
        horizon = self.args.horizon
        post_bank, _, _, attack, _ = effects.T
        immediate = (
            np.where(post_bank > before_bank, attack, 0)
            + payable(post_bank)
            - payable(before_bank)
        )
        after_cells = BITS[after].sum(axis=1)
        root_cells = BITS[root_board].sum(axis=-1)
        end_cells = np.clip(
            after_cells + np.clip(predictions[:, 2], -1, 1) * (4 * horizon), 0, 400
        )
        debt = np.maximum(root_cells - end_cells, 0)
        continuation = horizon * (
            np.clip(predictions[:, 0], 0, 4) + np.clip(predictions[:, 1], -4, 4)
        )
        return (
            (immediate + continuation - MATERIAL_RATE * debt / 4) / (horizon + 1)
            - self.args.death_cost * event_probability(predictions[:, 4])
            - self.args.break_cost * event_probability(predictions[:, 3])
        )

    def score(self, worlds, batch, logits):
        updated = logits.copy()
        selected, groups = [], []
        for i, world in enumerate(worlds):
            start, stop = batch.offsets[i : i + 2]
            if stop - start > logits.shape[1]:
                continue
            slots = self.shortlist(
                logits[i, : stop - start], batch.effects[start:stop], world.bank
            )
            if len(slots) > 1:
                selected.extend(slots + start)
                groups.append((i, slots))
        if not groups:
            return updated
        ids = np.asarray(selected)
        effects = batch.effects[ids]
        post = self.predict(
            batch.boards[ids],
            batch.next_pieces[ids],
            effects[:, 0],
            effects[:, 1],
            batch.board_cost[ids],
        )
        first = 0
        for i, slots in groups:
            extent = slice(first, first + len(slots))
            value = self.objective(
                post[extent],
                worlds[i].board,
                batch.boards[ids[extent]],
                worlds[i].bank,
                effects[extent],
            )
            updated[i, slots] += np.clip(
                self.args.blend * (value - value[0]), -self.args.bound, self.args.bound
            )
            first += len(slots)
        return updated

    def adjust(self, position, logits):
        observation = position.observation
        if (
            not position.coverage_complete
            or not position.features.known.all()
            or observation.pending
            or logits.shape != (len(position.candidates),)
        ):
            return logits
        effects = np.asarray(
            [
                (
                    c.b2b_bounds[0],
                    c.after.scalars[1],
                    c.after.scalars[5],
                    c.attack_bounds[0],
                    c.possibly_dies,
                )
                for c in position.candidates
            ]
        )
        if not len(effects):
            return logits
        slots = self.shortlist(logits, effects, observation.b2b)
        if len(slots) < 2:
            return logits
        candidates = [position.candidates[i] for i in slots]
        after = (np.stack([c.pre_push_board for c in candidates]) * BOARD_BITS).sum(
            axis=2, dtype=np.uint16
        )
        packed = (position.features.board * BOARD_BITS).sum(axis=1, dtype=np.uint16)
        chosen = effects[slots]
        predictions = self.predict(
            after,
            np.stack([c.after.pieces for c in candidates]),
            chosen[:, 0],
            chosen[:, 1],
            np.asarray([c.board_cost for c in candidates]),
        )
        value = self.objective(predictions, packed, after, observation.b2b, chosen)
        updated = logits.copy()
        updated[slots] += np.clip(
            self.args.blend * (value - value[0]), -self.args.bound, self.args.bound
        )
        return updated


def summarize(games, steps):
    total = sum(game["locks"] for game in games)
    realized = sum(game["attack"] for game in games)
    cashable = sum(int(payable(game["bank"])) for game in games if not game["died"])
    clears_target = sum(
        game["locks"] == steps
        and not game["died"]
        and not game["breaks"]
        and not game.get("deadline_misses", 0)
        and (game["attack"] + int(payable(game["bank"]))) / steps >= MATERIAL_RATE
        for game in games
    )
    return dict(
        locks=total,
        lives=sum(game["locks"] == steps and not game["died"] for game in games),
        breaks=sum(game["breaks"] for game in games),
        realized=realized,
        payable=cashable,
        pooled_app=(realized + cashable) / total if total else None,
        deadline_misses=sum(game.get("deadline_misses", 0) for game in games),
        target_games=clears_target,
        games=games,
    )


def compare(args):
    arrays, metadata = read_data(args.value, BUNDLE)
    weights = [arrays[f"w{i}"] for i in range(6)]
    shapes = ((metadata["features"], 64), (64,), (64, 32), (32,), (32, 15), (15,))
    if any(
        w.dtype != np.float32 or w.shape != shape or not np.isfinite(w).all()
        for w, shape in zip(weights, shapes, strict=True)
    ):
        raise ValueError("Invalid NumPy value weights")
    ranker = ValueResidual(weights, args)
    seeds = (
        np.random.default_rng(args.seed).choice(
            2**31 - 2, size=args.games, replace=False
        )
        + 1
    ).tolist()
    if set(seeds) & set(metadata["collect_seeds"]):
        raise ValueError("Held-out games overlap rollout collection")
    if args.real_keys or args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from qtris.training.attack_risk import resolve_checkpoint

    checkpoint = resolve_checkpoint(args.checkpoint.resolve())
    if checkpoint_fingerprint(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError(
            "Value predictions are calibrated to a different frozen continuation"
        )
    results = {}
    started = perf_counter()
    if args.real_keys:
        from qtris.survival.experiment import run_episode
        from qtris.survival.game import MatchedEnv, PressureLaw
        from qtris.survival.legacy_attention import open_legacy_controllers

        with ExitStack() as stack:
            players, _ = open_legacy_controllers(stack, checkpoint, checkpoint)
            players[1].geometry_residual = ranker
            for arm, player in zip(("parent", "residual"), players, strict=True):
                games = []
                for seed in seeds:
                    row = run_episode(
                        player, MatchedEnv(seed, PressureLaw(), args.steps), args.steps
                    )
                    games.append(
                        dict(
                            seed=seed,
                            locks=row["locks"],
                            attack=row["realized_attack"],
                            bank=row["terminal_bank"],
                            breaks=row["breaks"],
                            died=row["own_death"],
                            deadline_misses=sum(ms > 100 for ms in row["timings"]),
                            max_ms=max(row["timings"]),
                        )
                    )
                results[arm] = summarize(games, args.steps)
    else:
        from branches import Rollouts, reset

        player = Rollouts(checkpoint)
        for arm, residual in (("parent", None), ("residual", ranker)):
            player.geometry = residual
            worlds = [reset(seed, args.steps) for seed in seeds]
            player.play(worlds, args.steps)
            results[arm] = summarize(
                [
                    dict(seed=seed, **w.summary())
                    for seed, w in zip(seeds, worlds, strict=True)
                ],
                args.steps,
            )
    parent, improved = (results[arm]["games"] for arm in ("parent", "residual"))
    paired_regressions = [
        better["seed"]
        for better, worse in zip(parent, improved, strict=True)
        if (better["locks"] == args.steps and not better["died"])
        and (worse["locks"] != args.steps or worse["died"])
    ]
    added_breaks = [
        better["seed"]
        for better, worse in zip(parent, improved, strict=True)
        if worse["breaks"] > better["breaks"]
    ]
    with args.output.open("x") as output:
        json.dump(
            dict(
                checkpoint=checkpoint,
                value=str(args.value),
                value_sha256=metadata["sha256"],
                seeds=seeds,
                cap=args.steps,
                real_keys=args.real_keys,
                horizon=args.horizon,
                paired_survival_regressions=paired_regressions,
                paired_added_breaks=added_breaks,
                strict_nonregression=not paired_regressions
                and not added_breaks
                and results["residual"]["deadline_misses"]
                <= results["parent"]["deadline_misses"],
                arms=results,
                seconds=perf_counter() - started,
            ),
            output,
            indent=2,
            allow_nan=False,
        )


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("collect")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=52000)
    p.add_argument("--games", type=positive, default=128)
    p.add_argument("--steps", type=positive, default=384)
    p.add_argument("--batch-games", type=positive, default=128)
    p.add_argument("--stride", type=positive, default=1)
    p.add_argument(
        "--alternatives", type=int, default=0, help="Sparse forced branches per game"
    )
    p.add_argument("--alternative-stride", type=positive, default=64)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p = commands.add_parser("fit")
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=54000)
    p.add_argument("--epochs", type=positive, default=8)
    p.add_argument("--batch", type=positive, default=256)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p = commands.add_parser("compare")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("value", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=49000)
    p.add_argument("--games", type=positive, default=24)
    p.add_argument("--steps", type=positive, default=384)
    p.add_argument("--horizon", type=int, choices=HORIZONS.tolist(), default=48)
    p.add_argument("--proposals", type=positive, default=12)
    p.add_argument("--blend", type=float, default=2)
    p.add_argument("--bound", type=float, default=0.5)
    p.add_argument("--death-cost", type=float, default=1.5)
    p.add_argument("--break-cost", type=float, default=1)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--real-keys", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or (
        args.command != "compare" and args.output.with_suffix(".json").exists()
    ):
        parser.error("Output and audit paths must be fresh")
    if args.seed < 0 or getattr(args, "alternatives", 0) < 0:
        parser.error("Seed and alternative count must be nonnegative")
    if args.command == "fit" and not 0 < args.lr < np.inf:
        parser.error("Learning rate must be positive and finite")
    if args.command == "compare" and not all(
        0 <= value < np.inf
        for value in (args.blend, args.bound, args.death_cost, args.break_cost)
    ):
        parser.error("Residual weights must be nonnegative and finite")
    {"collect": collect, "fit": fit, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
