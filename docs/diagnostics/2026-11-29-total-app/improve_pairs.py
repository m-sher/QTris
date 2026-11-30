"""Generate paired public-observation returns around the frozen policy's own play."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class Root:
    seed: int
    lock: int
    board: np.ndarray
    pieces: np.ndarray
    bank: int
    combo: int
    remaining: int
    baseline: np.ndarray

    def world(self, world_class, tail):
        return world_class(
            self.board.copy(),
            self.pieces.copy(),
            self.bank,
            self.combo,
            tail,
        )

    def audit(self):
        return {
            "seed": self.seed,
            "lock": self.lock,
            "bank": self.bank,
            "combo": self.combo,
            "occupied": sum(int(row).bit_count() for row in self.board),
            "remaining": self.remaining,
            "baseline": self.baseline.tolist(),
        }


@dataclass
class Candidate:
    slot: int
    descriptor: np.ndarray
    label: str
    prior: float


def reveal(mask, draws):
    for piece in draws:
        bit = 1 << (int(piece) - 1)
        if not mask:
            mask = 127
        if not mask & bit:
            raise ValueError(
                "Observed draw conflicts with the public seven-bag history"
            )
        mask ^= bit
    return mask


def evenly_sample(roots, n):
    if not n or not roots:
        return []
    count = min(n, len(roots))
    indices = np.linspace(0, len(roots) - 1, count, dtype=int)
    return [roots[i] for i in indices]


def choose_roots(sampled, cap):
    inactive = [root for root in sampled if root.bank < 0]
    active = [root for root in sampled if root.bank >= 0]
    inactive_count = min(len(inactive), (cap + 1) // 2)
    active_count = min(len(active), cap - inactive_count)
    inactive_count = min(len(inactive), cap - active_count)
    return evenly_sample(inactive, inactive_count) + evenly_sample(active, active_count)


def collect(player, branches, args, coverage):
    seeds = list(range(args.seed, args.seed + args.games))
    worlds = [branches.reset(seed, args.roll_in_steps) for seed in seeds]
    remaining = [
        reveal(0, np.r_[world.pieces[0], world.pieces[2:]]) for world in worlds
    ]
    eligible = defaultdict(list)
    for step in range(args.roll_in_steps):
        living = [i for i, world in enumerate(worlds) if not world.died]
        if not living:
            break
        active = [worlds[i] for i in living]
        batch, actions = player.decide(active)
        for batch_idx, (i, world, action) in enumerate(
            zip(living, active, actions, strict=True)
        ):
            coverage["roll_in_locks"] += 1
            if step % args.stride == 0:
                coverage["sampled_at_stride"] += 1
                start, end = batch.offsets[batch_idx : batch_idx + 2]
                if end - start > 128:
                    coverage["capacity_at_sampling"] += 1
                else:
                    eligible[i].append(
                        Root(
                            seeds[i],
                            step,
                            world.board.copy(),
                            world.pieces.copy(),
                            world.bank,
                            world.combo,
                            remaining[i],
                            batch.moves[action].copy(),
                        )
                    )
            held_empty = bool(batch.moves[action, 0] and not world.pieces[1])
            world.play(batch, action)
            count = 2 if held_empty else 1
            remaining[i] = reveal(remaining[i], world.pieces[-count:])
    selected = [
        root
        for roots in eligible.values()
        for root in choose_roots(roots, args.max_roots)
    ]
    coverage["eligible_sampled_roots"] = sum(map(len, eligible.values()))
    coverage["roll_in_deaths"] = sum(world.died for world in worlds)
    coverage["roll_in_breaks"] = sum(world.breaks for world in worlds)
    coverage["selected_inactive"] = sum(root.bank < 0 for root in selected)
    coverage["selected_active"] = sum(root.bank >= 0 for root in selected)
    return selected, [
        dict(seed=seed, **world.summary())
        for seed, world in zip(seeds, worlds, strict=True)
    ]


def distinct_candidates(
    batch, start, end, baseline, logits, bank, search=None, root=None
):
    banks, _, clears, attack, died = batch.effects[start:end].T
    valid = (died == 0) & (banks >= bank)
    if not valid[baseline]:
        return []
    policy_order = sorted(
        np.flatnonzero(valid).tolist(), key=lambda slot: (-logits[slot], slot)
    )

    def identity(slot):
        idx = start + slot
        return (
            batch.boards[idx].tobytes(),
            batch.next_pieces[idx].tobytes(),
            batch.effects[idx].tobytes(),
        )

    seen = set()
    selected = []

    def take(options, label):
        for slot in options:
            key = identity(slot)
            if key in seen:
                continue
            seen.add(key)
            selected.append(
                Candidate(
                    int(slot),
                    batch.moves[start + slot].copy(),
                    label,
                    float(logits[slot]),
                )
            )
            return

    take([baseline], "baseline")
    take((slot for slot in policy_order if not clears[slot]), "nonclear")
    difficult = [slot for slot in policy_order if clears[slot] and banks[slot] > bank]
    difficult.sort(
        key=lambda slot: (
            -attack[slot],
            -banks[slot],
            batch.board_cost[start + slot],
            -logits[slot],
            slot,
        )
    )
    take(difficult, "immediate_difficult")
    close = sorted(
        policy_order[:8],
        key=lambda slot: (batch.board_cost[start + slot], -logits[slot], slot),
    )
    take(close + policy_order, "alternative")
    if search is not None:
        slots = np.flatnonzero(valid)
        active, held, *queue = root.pieces
        board = ((root.board[:, None] >> np.arange(10)) & 1).astype(bool)
        depth, values = search.preview_scores(
            board,
            active,
            held,
            queue,
            root.bank,
            root.combo,
            50,
            batch.moves[start:end][slots],
            5,
            16,
            -1,
        )
        if depth:
            take([slots[np.argmax(values)]], "preview")

    return selected


def inspect(player, branches, roots, search=None):
    worlds = [root.world(branches.World, np.zeros(0, np.int64)) for root in roots]
    batch = player.engine.enumerate(
        np.stack([w.board for w in worlds]),
        np.stack([w.pieces for w in worlds]),
        np.asarray([w.bank for w in worlds]),
        np.asarray([w.combo for w in worlds]),
    )
    inputs = branches.visible_inputs(worlds, batch)
    logits = player.logits(inputs)
    candidates = []
    for i, root in enumerate(roots):
        start, end = batch.offsets[i : i + 2]
        match = np.flatnonzero(np.all(batch.moves[start:end] == root.baseline, axis=1))
        if len(match) != 1:
            raise ValueError("The collected policy action has no unique native slot")
        candidates.append(
            distinct_candidates(
                batch, start, end, int(match[0]), logits[i], root.bank, search, root
            )
        )
    return inputs, candidates


def outcome(world, root, horizon):
    result = world.summary()
    alive = world.locks == horizon and not world.died
    bank_intact = alive and world.breaks == 0 and world.bank >= 0
    credit = (
        world.attack
        + (world.bank if alive and world.bank >= 4 else 0)
        - (root.bank if root.bank >= 4 else 0)
    )
    debt = max(root.audit()["occupied"] - result["occupied"], 0)
    return {
        **result,
        "alive": alive,
        "bank_intact": bank_intact,
        "credit": credit,
        "cell_debt": debt,
        "app": credit / (world.locks + debt / 4),
    }


def compare(left, right, min_gain):
    if left["alive"] != right["alive"]:
        return 1 if left["alive"] else -1
    if not left["alive"]:
        return 0
    if left["bank_intact"] != right["bank_intact"]:
        return 1 if left["bank_intact"] else -1
    if not left["bank_intact"]:
        return 0
    gap = left["app"] - right["app"]
    if gap >= min_gain and gap > 0:
        return 1
    if gap <= -min_gain and gap < 0:
        return -1
    return 0


def outcome_rank(outcomes):
    return (
        sum(row["alive"] for row in outcomes),
        sum(row["bank_intact"] for row in outcomes),
        sum(row["app"] for row in outcomes if row["bank_intact"]),
    )


def choose_pair(outcomes, min_gain):
    ranking = sorted(
        range(len(outcomes)), key=lambda arm: outcome_rank(outcomes[arm]), reverse=True
    )
    minimum = (len(outcomes[0]) + 1) // 2
    comparisons = []
    pairs = []
    for winner in ranking:
        for loser in ranking:
            if winner == loser:
                continue
            results = [
                compare(left, right, min_gain)
                for left, right in zip(outcomes[winner], outcomes[loser], strict=True)
            ]
            wins, losses = results.count(1), results.count(-1)
            comparisons.append(
                {
                    "winner_candidate": winner,
                    "loser_candidate": loser,
                    "tail_wins": wins,
                    "tail_losses": losses,
                }
            )
            if wins >= minimum and not losses:
                score = (
                    0 in (winner, loser),
                    ranking.index(winner) * -1,
                    wins,
                    ranking.index(loser) * -1,
                )
                pairs.append((score, winner, loser, wins / len(results)))
    pair = max(pairs)[1:] if pairs else None
    return pair, comparisons


def shared_rollouts(player, branches, legal_tail, roots, candidates, args):
    worlds, forced, indices = [], [], []
    for i, (root, actions) in enumerate(zip(roots, candidates, strict=True)):
        if len(actions) < 2:
            continue
        for tail_index in range(args.tails):
            tail = legal_tail(
                root.remaining,
                [args.tail_seed, root.seed, root.lock, tail_index],
                args.horizon + 2,
            )
            for j, candidate in enumerate(actions):
                worlds.append(root.world(branches.World, tail))
                forced.append(candidate.descriptor)
                indices.append((i, j))
    if worlds:
        player.play(worlds, args.horizon, forced)
    results = [[[] for _ in actions] for actions in candidates]
    for (i, j), world in zip(indices, worlds, strict=True):
        results[i][j].append(outcome(world, roots[i], args.horizon))
    return results


def save_pairs(output, rows):
    schema = {
        "board": ((24, 10, 1), np.float32),
        "pieces": ((7,), np.int64),
        "state": ((3,), np.float32),
        "placements": ((128, 18), np.float32),
        "mask": ((128,), np.bool_),
        "winner": ((), np.int32),
        "loser": ((), np.int32),
        "weight": ((), np.float32),
        "group": ((), np.int64),
    }
    arrays = {
        name: np.asarray([row[name] for row in rows], dtype=dtype).reshape(
            (len(rows), *shape)
        )
        for name, (shape, dtype) in schema.items()
    }
    if rows:
        indices = np.arange(len(rows))
        if (
            not arrays["mask"][indices, arrays["winner"]].all()
            or not arrays["mask"][indices, arrays["loser"]].all()
        ):
            raise ValueError("Pair refers to a masked placement")
    np.savez_compressed(output, **arrays)


def generate(args):
    import branches
    from study_archive import legal_tail

    from TetrisEnv.CB2BSearch import CB2BSearch

    search = CB2BSearch() if args.beam_candidate else None
    player = branches.Rollouts(args.checkpoint)
    coverage = Counter()
    rows, audits = [], []
    roots, roll_in = collect(player, branches, args, coverage)
    print(f"Collected {len(roots)} on-policy roots", flush=True)
    for start in range(0, len(roots), args.batch_roots):
        group = roots[start : start + args.batch_roots]
        inputs, candidates = inspect(player, branches, group, search)
        outcomes = shared_rollouts(
            player, branches, legal_tail, group, candidates, args
        )
        for i, (root, actions, results) in enumerate(
            zip(group, candidates, outcomes, strict=True)
        ):
            audit = root.audit()
            audit["candidates"] = [
                {
                    "label": c.label,
                    "slot": c.slot,
                    "descriptor": c.descriptor.tolist(),
                    "prior": c.prior,
                    "outcomes": result,
                }
                for c, result in zip(actions, results, strict=True)
            ]
            audits.append(audit)
            if len(actions) < 2:
                coverage[
                    "no_preserving_baseline"
                    if not actions
                    else "single_distinct_action"
                ] += 1
                continue
            coverage["compared_roots"] += 1
            coverage["compared_worlds"] += len(actions) * args.tails
            coverage.update(f"candidate_{candidate.label}" for candidate in actions)
            pair, comparisons = choose_pair(results, args.min_gain)
            audit["comparisons"] = comparisons
            if pair is None:
                coverage["no_consistent_pair"] += 1
                continue
            winner, loser, weight = pair
            audit["pair"] = {"winner": winner, "loser": loser, "weight": weight}
            coverage["pairs"] += 1
            coverage["new_action_beats_baseline"] += int(winner != 0 and loser == 0)
            coverage["baseline_beats_alternative"] += int(winner == 0)
            coverage["alternative_pair"] += int(winner != 0 and loser != 0)
            row = dict(
                zip(
                    ("board", "pieces", "state", "placements", "mask"),
                    (t[i] for t in inputs),
                    strict=True,
                )
            )
            row.update(
                winner=actions[winner].slot,
                loser=actions[loser].slot,
                weight=weight,
                group=root.seed,
            )
            rows.append(row)
        print(
            f"Compared {min(start + args.batch_roots, len(roots))}/{len(roots)} roots, {len(rows)} pairs",
            flush=True,
        )
    config = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
    }
    summary = {
        "config": config,
        "coverage": dict(coverage),
        "roll_in": roll_in,
        "roots": audits,
        "label_rule": (
            "Paired tails prioritize survival to the horizon, retaining an active bank "
            "without any break, and then generated attack plus bank growth with one "
            "equivalent placement charged per four occupied cells spent. A label has "
            "strict wins on at least half the tails and no losses. A tie in a higher "
            "priority makes a lower priority eligible only if both arms pass it. "
            "Only one pair is saved per root. Pairs involving the actual policy "
            "placement receive priority where available. Tail seed components were "
            "[tail_seed, environment seed, lock index, tail index]."
        ),
    }
    audit_json = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    save_pairs(args.output, rows)
    args.output.with_suffix(".json").write_text(audit_json)
    print(json.dumps(dict(coverage)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--checkpoint", default="checkpoints/1v1_placement_az/ckpt-1325"
    )
    parser.add_argument("--seed", type=int, default=41000)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--roll-in-steps", type=int, default=96)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--max-roots", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--tails", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--beam-candidate", action="store_true")
    parser.add_argument("--tail-seed", type=int, default=717371)
    parser.add_argument("--min-gain", type=float, default=0.04)
    parser.add_argument("--batch-roots", type=int, default=8)
    args = parser.parse_args()
    if (
        min(
            args.games,
            args.roll_in_steps,
            args.stride,
            args.max_roots,
            args.horizon,
            args.batch_roots,
        )
        < 1
    ):
        parser.error("Game counts, lengths and strides must be positive")
    if args.seed < 1 or args.seed + args.games > 2**31 - 1 or args.tail_seed < 0:
        parser.error("Seeds must identify distinct positive native RNG states")
    if not np.isfinite(args.min_gain) or args.min_gain < 0:
        parser.error("Minimum gain must be finite and nonnegative")
    if args.output.suffix != ".npz":
        parser.error("Output path must have the .npz suffix")
    generate(args)


if __name__ == "__main__":
    main()
