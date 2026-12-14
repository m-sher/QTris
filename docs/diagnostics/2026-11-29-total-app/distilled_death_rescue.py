"""Test single-lock alternatives from an exact archived attention death."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np


COLS = 1 << np.arange(10)


def hash_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def canonical(path):
    return tuple(int(k) for k in path if k != 11)


def record(env, before, lock, action):
    return dict(
        keys=np.asarray(action).tolist(),
        pieces_before=before["pieces"].tolist(),
        pieces_after=lock.observation["pieces"].tolist(),
        board=((env._board != 0) * COLS).sum(axis=1).tolist(),
        effect=[
            lock.bank,
            int(lock.observation["b2b_combo_garbage"][1]),
            lock.lines,
            lock.attack,
            int(lock.died),
        ],
    )


@dataclass(frozen=True)
class Root:
    number: int
    env: object
    policy: object
    position: object
    actual: object


def archived_roots(game, env, player, first, last):
    roots = []
    player.reset()
    for n, expected in enumerate(game["trajectory"], 1):
        before = env.public()
        action = np.asarray(expected["keys"], dtype=np.int64)
        if n <= last:
            position = player.collect(before)
            move = next(
                (c for c in position.candidates if c.keys == canonical(action)), None
            )
            if move is None or not position.coverage_complete:
                raise ValueError(
                    f"Archived action does not identify a complete live root at {n}"
                )
            if n >= first:
                roots.append(Root(n, env.fork(), player.fork(), position, move))
            player.commit(position, move)
        transition = env.play(action)
        if record(env, before, transition, action) != expected:
            raise ValueError(
                f"Archived death disagrees with real key replay at lock {n}"
            )
    if (
        not game["trajectory"][-1]["effect"][-1]
        or len(game["trajectory"]) != game["locks"]
    ):
        raise ValueError("Expected a complete archived death trace")
    return roots


def identity(candidate):
    return (
        candidate.pre_push_board.tobytes(),
        candidate.after.pieces.tobytes(),
        candidate.after.scalars.tobytes(),
    )


def height(candidate):
    occupied = candidate.pre_push_board.any(axis=1)
    return len(occupied) - int(occupied.argmax()) if occupied.any() else 0


def alternatives(root, n):
    p = root.position
    pool = [i for i, c in enumerate(p.candidates) if c.is_keep and not c.possibly_dies]
    reason = root.policy.select_fallback(p)[1]
    admitted, _ = root.policy.inference_admission(p, reason)
    forecast = (
        root.policy.predictor.predict(
            root.policy.inference_inputs(p), perf_counter() + 0.096
        )
        if admitted
        else None
    )
    logits = (
        forecast.ranking_logits if forecast is not None else np.zeros(len(p.candidates))
    )
    order = sorted(pool, key=lambda i: (-logits[i], p.candidates[i].keys))
    shape = sorted(
        pool,
        key=lambda i: (p.candidates[i].board_cost, height(p.candidates[i]), -logits[i]),
    )
    short = sorted(
        pool,
        key=lambda i: (height(p.candidates[i]), p.candidates[i].board_cost, -logits[i]),
    )
    difficult = [i for i in pool if (p.candidates[i].immediate_productive or 0) > 0]
    difficult.sort(
        key=lambda i: (
            -p.candidates[i].immediate_productive,
            p.candidates[i].board_cost,
            -logits[i],
        )
    )
    used = {identity(root.actual)}
    result = []
    for label, candidates in (
        ("top attention", order),
        ("best geometry", shape),
        ("lowest height", short),
        ("immediate difficult", difficult),
        ("next attention", order),
        ("next geometry", shape),
    ):
        for i in candidates:
            candidate = p.candidates[i]
            key = identity(candidate)
            if key in used:
                continue
            used.add(key)
            result.append((label, candidate, float(logits[i])))
            break
        if len(result) == n:
            break
    if n is None:
        for i in order:
            candidate = p.candidates[i]
            key = identity(candidate)
            if key in used:
                continue
            used.add(key)
            result.append(("remaining ranked keep", candidate, float(logits[i])))
    return result, len({identity(p.candidates[i]) for i in pool}), forecast is not None


def play(root, first, cap, deadline, tail=None):
    from TetrisEnv.Pieces import PieceType
    from qtris.survival.game import serialize, timed_choice

    env, policy = root.env.fork(), root.policy.fork()
    if tail is not None:
        env._next_bag = [PieceType(int(p)) for p in tail]
    steps, times = [], []
    died = False
    stop = "cap"
    breaks = fallbacks = 0
    before = env.public()
    for lock in range(root.number, cap + 1):
        if perf_counter() >= deadline:
            stop = "trial_budget"
            break
        forced = lock == root.number and first is not None
        if forced:
            policy.commit(root.position, first)
            action = serialize(first.keys)
        else:
            decision, action, elapsed = timed_choice(policy, before)
            times.append(elapsed)
            fallbacks += not decision.used_inference
            if action is None:
                stop = "decision_deadline" if elapsed > 100 else "no_keys"
                break
        effect = env.play(action)
        observed = record(env, before, effect, action)
        if forced and (
            effect.died
            or effect.broke
            or not np.array_equal(first.pre_push_board, env._board != 0)
            or effect.attack != first.attack_bounds[0]
            or effect.bank != first.b2b_bounds[0]
        ):
            raise ValueError(
                "Forced key did not execute its admitted preserving effect"
            )
        steps.append(observed)
        before = effect.observation
        breaks += effect.broke
        died = effect.died
        if died:
            stop = "death"
            break
    bank = int(before["b2b_combo_garbage"][0])
    return dict(
        locks=root.number - 1 + len(steps),
        suffix_locks=len(steps),
        completed=stop == "cap" and len(steps) == cap - root.number + 1,
        died=died,
        stop=stop,
        breaks=breaks,
        terminal_bank=bank,
        suffix_attack=sum(s["effect"][3] for s in steps),
        max_decision_ms=max(times, default=0),
        fallback_decisions=fallbacks,
    ), steps


def original_search(player, saved, args):
    from qtris.survival.game import MatchedEnv, PressureLaw
    from study_archive import legal_tail

    env = MatchedEnv(saved["seed"], PressureLaw(), args.cap)
    roots = archived_roots(saved, env, player, args.first, args.last)
    print(
        f"Replayed {saved['locks']} archived locks and retained {len(roots)} roots",
        flush=True,
    )
    began = perf_counter()
    deadline = began + args.seconds
    cases, best, fresh, longest = [], None, [], None
    for root in reversed(roots):
        if perf_counter() >= deadline:
            break
        options, legal, ranked = alternatives(
            root, None if args.all_alternatives else args.alternatives
        )
        case = dict(lock=root.number, admitted_classes=legal, ranked=ranked, trials=[])
        cases.append(case)
        for label, move, logit in options:
            if perf_counter() >= deadline:
                break
            result, steps = play(root, move, args.cap, deadline)
            trial = dict(label=label, keys=move.keys, logit=logit, **result)
            case["trials"].append(trial)
            if longest is None or trial["locks"] > longest["trial"]["locks"]:
                longest = dict(root_lock=root.number, trial=trial, trajectory=steps)
            if result["completed"] and not result["breaks"]:
                best = root, move, trial, steps
                break
        print(
            root.number,
            [(t["label"], t["locks"], t["breaks"]) for t in case["trials"]],
            flush=True,
        )
        if best is not None:
            break
    winner = None
    if best is not None:
        root, move, trial, steps = best
        control, control_steps = play(root, None, args.cap, deadline)
        verified_baseline = control_steps == saved["trajectory"][root.number - 1 :]
        winner = dict(
            root_lock=root.number,
            first_keys=move.keys,
            public_pieces=root.position.observation.pieces,
            public_bag_remainders=root.position.bag_remainders,
            board_start=((root.env._board != 0) * COLS).sum(axis=1).tolist(),
            result=trial,
            baseline=control,
            verified_baseline=verified_baseline,
            trajectory=saved["trajectory"][: root.number - 1] + steps,
        )
        if not verified_baseline and control["stop"] != "trial_budget":
            raise ValueError(
                "Unmodified attention no longer reproduces the archived death"
            )
        masks = root.position.bag_remainders
        if len(masks) != 1:
            raise ValueError(
                "Matched fresh suffix requires a known public bag remainder"
            )
        for j in range(args.fresh):
            if perf_counter() >= deadline:
                break
            tail = legal_tail(
                masks[0],
                [321773, saved["seed"], root.number, j],
                args.cap - root.number + 8,
            )
            baseline, _ = play(root, None, args.cap, deadline, tail)
            chosen, _ = play(root, move, args.cap, deadline, tail)
            fresh.append(dict(trial=j, baseline=baseline, forced=chosen))
    return dict(
        status="found"
        if winner
        else ("budget" if perf_counter() >= deadline else "exhausted shortlist"),
        scope="Forced first lock then frozen real-key attention; original suffix selected offline",
        seconds=perf_counter() - began,
        tested_roots=len(cases),
        tested_alternatives=sum(len(row["trials"]) for row in cases),
        cases=cases,
        winner=winner,
        fresh_matched=fresh,
        longest_suffix=longest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=110)
    parser.add_argument("--last", type=int, default=145)
    parser.add_argument("--alternatives", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--all-alternatives", action="store_true")
    parser.add_argument("--cap", type=int, default=192)
    parser.add_argument("--seconds", type=float, default=50)
    parser.add_argument("--fresh", type=int, default=3)
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 1 <= args.first <= args.last < args.cap
        or not 0 < args.seconds < np.inf
        or args.fresh < 0
    ):
        parser.error("Expected a fresh output and positive bounded search")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from qtris.survival.legacy_attention import open_legacy_controllers

    source = json.loads(args.source.read_bytes())
    with ExitStack() as stack:
        (player,), (checkpoint,) = open_legacy_controllers(stack, source["checkpoint"])
        result = original_search(player, source, args)
    with args.output.open("x") as output:
        json.dump(
            dict(
                checkpoint=checkpoint,
                source_sha256=hash_file(args.source),
                seed=source["seed"],
                first=args.first,
                last=args.last,
                cap=args.cap,
                **result,
            ),
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")
    print(
        {
            k: result[k]
            for k in ("status", "seconds", "tested_roots", "tested_alternatives")
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
