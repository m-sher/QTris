"""Generate outcome-verified beam preferences from student-visited public roots."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from improve_pairs import (
    Candidate,
    collect,
    compare,
    outcome_rank,
    reveal,
    save_pairs,
    shared_rollouts,
)

INPUT_NAMES = ("board", "pieces", "state", "placements", "mask")
ROOT_CAPACITY = 512
UNREACHED_SCORE = -1e19


def descriptor(action, row):
    hold, pose = divmod(int(action), 160)
    rotation, pose = divmod(pose, 40)
    col, spin = divmod(pose, 4)
    return hold, rotation, col, int(row), spin


def public_queue(root, args, scenario, legal_tail):
    queue = root.pieces[2:].astype(np.int32, copy=True)
    remaining = root.remaining
    if args.teacher_depth == 10:
        guessed = legal_tail(
            remaining,
            [args.proposal_seed, root.seed, root.lock, scenario],
            5,
        )
        queue = np.concatenate((queue, guessed)).astype(np.int32)
        remaining = reveal(remaining, guessed)
    seen = ((127 ^ remaining) << 1) if remaining else 0
    return queue, seen


def action_representatives(batch, start, stop, bank, baseline):
    maps, outcomes = {}, {}
    baseline_index = None
    eligible = []
    for slot, move in enumerate(batch.moves[start:stop]):
        index = start + slot
        if tuple(move) == baseline:
            baseline_index = slot
        effects = batch.effects[index]
        if effects[4] or effects[0] < bank:
            continue
        fingerprint = (
            batch.boards[index].tobytes(),
            batch.next_pieces[index].tobytes(),
            effects.tobytes(),
        )
        eligible.append((slot, move, fingerprint))
    if baseline_index is None:
        raise ValueError("Collected student root has no matching executable action")
    for slot, _, key in eligible:
        if slot == baseline_index:
            outcomes[key] = slot
            break
    else:
        return {}, baseline_index

    for slot, move, key in eligible:
        maps[tuple(move)] = outcomes.setdefault(key, slot)
    return maps, baseline_index


def scenario_ranks(search, board, root, queue, seen, matches, args):
    options = {}
    if getattr(args, "teacher_exact_locks", False):
        options["exact_locks"] = True
    if getattr(args, "teacher_keep_bank", False):
        options["keep_bank"] = True
    if getattr(args, "teacher_max_holes", None) is not None:
        options["max_holes"] = args.teacher_max_holes
    _, _, actions, scores, _, rows = search.search_with_scores(
        board,
        int(root.pieces[0]),
        int(root.pieces[1]),
        queue,
        int(root.bank),
        int(root.combo),
        0,
        garbage_push_delay=1,
        bag_seen=seen,
        search_depth=args.teacher_depth,
        beam_width=args.teacher_width,
        max_len=15,
        max_roots=ROOT_CAPACITY,
        **options,
    )
    if len(actions) >= ROOT_CAPACITY:
        return {}, {"exported": len(actions), "truncated": True}
    mapped = {}
    finite = 0
    for action, row, score in zip(actions, rows, scores, strict=True):
        if not np.isfinite(score) or score <= UNREACHED_SCORE:
            continue
        finite += 1
        slot = matches.get(descriptor(action, row))
        if slot is not None:
            mapped[slot] = max(float(score), mapped.get(slot, -np.inf))
    ordered = sorted(mapped, key=lambda slot: (-mapped[slot], slot))
    ranks = {}
    previous = None
    for index, slot in enumerate(ordered, start=1):
        if mapped[slot] != previous:
            rank = index
        ranks[slot] = rank
        previous = mapped[slot]
    return ranks, {
        "exported": len(actions),
        "deepest_frontier_descriptors": finite,
        "matched_live_preserving_equivalence_classes": len(ranks),
        "top_slots": [slot for slot, rank in ranks.items() if rank == 1],
    }


def choose_proposals(search, inputs, batch, logits, root, row, args, legal_tail):
    start, stop = batch.offsets[row : row + 2]
    if stop - start > inputs[-1].shape[1]:
        return [], {"reason": "native_root_exceeds_encoding_capacity"}
    matches, baseline = action_representatives(
        batch, start, stop, root.bank, tuple(root.baseline)
    )
    if not matches:
        return [], {"reason": "student_move_natively_inadmissible"}

    board = ((root.board[:, None] >> np.arange(10)) & 1).astype(bool)
    scenarios = args.hypothetical_tails if args.teacher_depth == 10 else 1
    proposal_score = Counter()
    appearances = Counter()
    audits = []
    for scenario in range(scenarios):
        queue, seen = public_queue(root, args, scenario, legal_tail)
        ranks, audit = scenario_ranks(search, board, root, queue, seen, matches, args)
        for slot, rank in ranks.items():
            appearances[slot] += 1
            proposal_score[slot] += 1 / rank
        audits.append(audit)
    ordered = sorted(
        proposal_score,
        key=lambda slot: (-proposal_score[slot], -appearances[slot], slot),
    )
    substitutes = [slot for slot in ordered if slot != baseline][: args.proposals]
    slots = [baseline, *substitutes]
    labels = ["student", *["beam"] * len(substitutes)]
    result = [
        Candidate(
            int(slot),
            batch.moves[start + slot].copy(),
            label,
            float(logits[row, slot]),
        )
        for slot, label in zip(slots, labels, strict=True)
    ]
    return result, {
        "scenarios": audits,
        "native_admissible_root_equivalence_classes": len(set(matches.values())),
        "beam_agrees_with_student": bool(ordered) and ordered[0] == baseline,
        "proposal_order": [
            {
                "slot": int(slot),
                "mean_reciprocal_rank": proposal_score[slot] / scenarios,
                "deepest_frontier_support": appearances[slot],
            }
            for slot in ordered[:8]
        ],
    }


def prepare_batch(player, branches, search, roots, args, legal_tail):
    worlds = [root.world(branches.World, np.empty(0, np.int64)) for root in roots]
    batch = player.engine.enumerate(
        np.stack([w.board for w in worlds]),
        np.stack([w.pieces for w in worlds]),
        np.asarray([w.bank for w in worlds]),
        np.asarray([w.combo for w in worlds]),
    )
    inputs = branches.visible_inputs(worlds, batch)
    logits = player.logits(inputs)
    slates, audits = [], []
    for row, root in enumerate(roots):
        slate, audit = choose_proposals(
            search, inputs, batch, logits, root, row, args, legal_tail
        )
        slates.append(slate)
        audits.append(audit)
    return inputs, slates, audits


def validated_pair(outcomes, args):
    comparisons = []
    candidates = []
    student = outcomes[0]
    for index, outcomes_of_beam in enumerate(outcomes[1:], start=1):
        results = [
            compare(beam, current, args.min_gain)
            for beam, current in zip(outcomes_of_beam, student, strict=True)
        ]
        wins = results.count(1)
        losses = results.count(-1)
        comparisons.append(
            {
                "alternative": index,
                "beam_wins": wins,
                "student_wins": losses,
                "unresolved_or_tied": results.count(0),
                "beam_survives": sum(row["alive"] for row in outcomes_of_beam),
                "student_survives": sum(row["alive"] for row in student),
                "beam_preserves": sum(row["bank_intact"] for row in outcomes_of_beam),
                "student_preserves": sum(row["bank_intact"] for row in student),
            }
        )
        minimum = (len(results) + 1) // 2
        if wins >= minimum and not losses:
            order = (True, *outcome_rank(outcomes_of_beam), wins, -index)
            candidates.append((order, index, 0, wins))
        elif args.keep_baseline_wins and losses >= minimum and not wins:
            order = (False, *outcome_rank(student), losses, -index)
            candidates.append((order, 0, index, losses))
    if not candidates:
        return None, comparisons
    _, winner, loser, support = max(candidates)
    return (winner, loser, support / len(student)), comparisons


def train_row(inputs, i, actions, pair, seed):
    winner, loser, weight = pair
    row = dict(zip(INPUT_NAMES, (array[i] for array in inputs), strict=True))
    row.update(
        winner=actions[winner].slot,
        loser=actions[loser].slot,
        weight=weight,
        group=seed,
    )
    return row


def generate(args):
    import branches
    from study_archive import legal_tail

    from TetrisEnv.CB2BSearch import CB2BSearch

    search = CB2BSearch()
    player = branches.Rollouts(args.checkpoint)
    coverage = Counter()
    rows, audits = [], []
    roots, roll_in = collect(player, branches, args, coverage)
    if len(roots) > args.roots:
        indices = np.linspace(0, len(roots) - 1, args.roots, dtype=int)
        roots = [roots[index] for index in indices]
    coverage["selected_for_teacher"] = len(roots)
    coverage["selected_for_teacher_active"] = sum(root.bank >= 0 for root in roots)
    coverage["selected_for_teacher_inactive"] = sum(root.bank < 0 for root in roots)
    print(f"Collected {len(roots)} on-policy comparison roots", flush=True)

    for first in range(0, len(roots), args.batch_roots):
        group = roots[first : first + args.batch_roots]
        inputs, slates, rankings = prepare_batch(
            player, branches, search, group, args, legal_tail
        )
        outcomes = shared_rollouts(player, branches, legal_tail, group, slates, args)
        for i, (root, actions, results, ranks) in enumerate(
            zip(group, slates, outcomes, rankings, strict=True)
        ):
            audit = {**root.audit(), "beam": ranks}
            audits.append(audit)
            if "reason" in ranks:
                coverage[ranks["reason"]] += 1
                continue
            coverage["beam_agrees_with_student"] += ranks["beam_agrees_with_student"]
            for scenario in ranks["scenarios"]:
                coverage["teacher_searches"] += 1
                if scenario.get("truncated"):
                    coverage["teacher_exports_truncated"] += 1
                if not scenario.get("top_slots"):
                    coverage["teacher_searches_without_matched_keep"] += 1
            if len(actions) < 2:
                coverage["no_distinct_beam_proposal"] += 1
                continue
            coverage["compared_roots"] += 1
            coverage["compared_worlds"] += len(actions) * args.tails
            audit["actions"] = [
                {
                    "slot": candidate.slot,
                    "descriptor": candidate.descriptor.tolist(),
                    "student_logit": candidate.prior,
                    "outcomes": result,
                }
                for candidate, result in zip(actions, results, strict=True)
            ]
            pair, comparisons = validated_pair(results, args)
            audit["paired_comparisons_against_student"] = comparisons
            coverage["beam_pair_tail_wins"] += sum(c["beam_wins"] for c in comparisons)
            coverage["student_pair_tail_wins"] += sum(
                c["student_wins"] for c in comparisons
            )
            if pair is None:
                coverage["no_exported_preference"] += 1
                continue
            audit["pair"] = {
                "winner_index": pair[0],
                "loser_index": pair[1],
                "weight": pair[2],
            }
            coverage["beam_wins_exported"] += pair[0] != 0
            coverage["student_wins_exported"] += pair[0] == 0
            rows.append(train_row(inputs, i, actions, pair, root.seed))
        print(
            f"Compared {min(first + args.batch_roots, len(roots))}/{len(roots)} roots, "
            f"{len(rows)} validated pairs",
            flush=True,
        )

    save_pairs(args.output, rows)
    summary = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "coverage": dict(coverage),
        "roll_in": roll_in,
        "roots": audits,
        "proposal_rule": (
            "Use the existing C beam's final-frontier ranking only to propose actions. "
            "Map every descriptor to the current executable zero-pressure root gate. "
            "Equal afterstates share one action, favoring the student representative. "
            "Aggregate reciprocal rank over all proposal draws, scoring a missing leaf "
            "as zero. Depth five uses only five published previews. Depth ten reveals "
            "five hypothetical draws within each offline beam; they are sampled from "
            "public history and never expose the roll-in game's actual future."
        ),
        "label_rule": (
            "Use distinct RNG namespaces for hypothetical proposal draws and paired "
            "validation draws. The frozen student continues both arms from each "
            "forced first action. Require strict wins on at least half the validation "
            "tails, with no losses under the configured margin. Prioritize survival, "
            "then unbroken active B2B, then generated attack plus payable bank change "
            "with a charge for net cells spent. Keep at most one pair per root."
        ),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(coverage)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--checkpoint", default="checkpoints/1v1_placement_az/ckpt-1325"
    )
    parser.add_argument("--seed", type=int, default=51000)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--roll-in-steps", type=int, default=96)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--max-roots", type=int, default=5)
    parser.add_argument("--roots", type=int, default=200)
    parser.add_argument("--teacher-depth", type=int, choices=(5, 10), default=5)
    parser.add_argument("--teacher-width", type=int, default=96)
    parser.add_argument("--hypothetical-tails", type=int, default=3)
    parser.add_argument("--proposal-seed", type=int, default=712303)
    parser.add_argument("--proposals", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--tails", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--tail-seed", type=int, default=114011)
    parser.add_argument("--min-gain", type=float, default=0.04)
    parser.add_argument("--batch-roots", type=int, default=8)
    parser.add_argument("--keep-baseline-wins", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("Output path must have the .npz suffix")
    if not 1 <= args.seed <= 2**31 - 1 - args.games:
        parser.error("Expected distinct positive native piece seeds")
    if (
        min(args.proposal_seed, args.tail_seed) < 0
        or args.proposal_seed == args.tail_seed
    ):
        parser.error(
            "Proposal and validation seed namespaces must be distinct and nonnegative"
        )
    if (
        min(
            args.games,
            args.roll_in_steps,
            args.stride,
            args.max_roots,
            args.roots,
            args.teacher_width,
            args.horizon,
            args.batch_roots,
        )
        < 1
    ):
        parser.error("Expected positive counts, horizons, strides and width")
    if args.teacher_depth == 10 and not 2 <= args.hypothetical_tails <= 16:
        parser.error("Depth ten requires between 2 and 16 hypothetical suffixes")
    if not np.isfinite(args.min_gain) or args.min_gain < 0:
        parser.error("Expected a finite nonnegative minimum gain")
    generate(args)


if __name__ == "__main__":
    main()
