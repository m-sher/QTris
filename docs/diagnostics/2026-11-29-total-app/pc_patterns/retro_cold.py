"""Evaluate cold public PC10 decisions using the compiled Bellman recurrence."""

import argparse
import ctypes
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from known_book_keycheck import core
from retro_bellman import Bellman
from retro_book import LOCKS, payable, revealed, score_lock
from retro_close import load_overlay
from retro_merge import MergedBook
from retro_warm import NativeWarm, PackedBook, load_library


class NativePublic(NativeWarm):
    """Solve a graph suffix using public counters and the remaining seven-bag mask."""

    def __init__(self, library, packed, cache_bits=19):
        solve = library.public_bellman_solve
        arguments = list(library.warm_bellman_solve.argtypes)
        arguments.insert(5, ctypes.c_int)
        solve.argtypes = arguments
        solve.restype = ctypes.c_int
        super().__init__(library, packed, cache_bits=cache_bits)

    def decide(
        self,
        states,
        preview,
        remainder,
        hold,
        bank,
        combo,
        target,
        *,
        deadline,
        nodes,
        fallback_rate=1.2,
    ):
        action, evidence = self._query(
            self.library.public_bellman_solve,
            states,
            preview,
            remainder,
            hold,
            (bank, combo, max(0, target)),
            nodes=nodes,
            deadline=deadline,
            fallback_rate=fallback_rate,
        )
        if action is not None and perf_counter() >= deadline:
            return None, dict(stopped="deadline", milliseconds=evidence["milliseconds"])
        if evidence["stopped"] is None:
            evidence["completion_probability"] = (
                evidence["completed_suffixes"] / evidence["total_future_suffixes"]
            )
        return action, evidence


def compare_exact(candidate, expected):
    keys = (
        "total_future_suffixes",
        "completed_suffixes",
        "target_suffixes",
        "conditional_credit",
        "attempted_credit",
        "attempted_locks",
        "keys",
    )
    if candidate["stopped"] is not None or expected["stopped"] is not None:
        raise RuntimeError("Exact comparison hit a budget limit")
    for key in keys:
        left, right = candidate[key], expected[key]
        if key == "keys" and left is not None:
            left = list(left)
        if key == "keys" and right is not None:
            right = list(right)
        if left != right:
            raise RuntimeError(f"Public parity differs for {key}: {left} vs {right}")


def gauge(library, packed, label, source, args):
    cold_bounded, cold_exact = {}, {}
    python_completion = (
        Bellman(packed.book, profit_first=True) if args.python_completion else None
    )
    for seed, row in source["roots"].items():
        preview = tuple(row["visible"])
        context = (packed.book.roots, preview, revealed(0, preview), 0, -1, -1)
        cold_bounded[seed], cold_exact[seed] = {}, {}
        for target in (12, 0):
            with NativePublic(library, packed, cache_bits=args.cache_bits) as native:
                action, result = native.decide(
                    *context,
                    target,
                    deadline=perf_counter() + args.exact_ms / 1000,
                    nodes=args.nodes,
                )
            if target == source["settings"]["target"]:
                compare_exact(result, row[label])
            elif python_completion is not None:
                _, expected = python_completion.decide(
                    *context,
                    target,
                    nodes=args.nodes,
                    seconds=10,
                )
                compare_exact(result, expected)
            with NativePublic(library, packed, cache_bits=args.cache_bits) as native:
                limited_action, bounded = native.decide(
                    *context,
                    target,
                    deadline=perf_counter() + args.ms / 1000,
                    nodes=args.nodes,
                )
            if bounded["stopped"] is None:
                compare_exact(bounded, result)
                if action != limited_action:
                    raise RuntimeError("Bounded measure changed an exact root choice")
            elif limited_action is not None:
                raise RuntimeError("A capped search returned an uncertified action")
            cold_exact[seed][target] = result
            cold_bounded[seed][target] = bounded
            print(
                label,
                seed,
                target,
                "exact",
                round(result["milliseconds"], 2),
                "bounded",
                round(bounded["milliseconds"], 2),
                bounded["stopped"],
                "mass",
                result["completed_suffixes"],
                result["target_suffixes"],
                "from",
                result["total_future_suffixes"],
                "keys",
                result["keys"],
                flush=True,
            )
    return dict(exact=cold_exact, bounded=cold_bounded)


def play(environment, library, packed, seed, target, args):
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
    states = packed.book.roots
    cumulative = 0
    mask = 0
    new_draws = 6
    steps = []
    last = None
    bitcols = 1 << np.arange(10, dtype=np.uint16)
    reason = "completed"
    with NativePublic(library, packed, args.cache_bits) as planner:
        for _ in range(LOCKS):
            started = perf_counter()
            deadline = started + args.ms / 1000
            obs = state.observation
            active, held, *preview = map(int, obs["pieces"])
            bank, combo, pending = map(int, obs["b2b_combo_garbage"])
            visible = (active, *preview)
            mask = revealed(mask, visible[-new_draws:])
            real_board = (np.asarray(obs["board"])[..., 0] != 0) @ bitcols
            known = packed.book.nodes[states[0]][1]
            if (
                pending
                or real_board.size < len(known)
                or tuple(real_board) != ((0,) * (real_board.size - len(known)) + known)
            ):
                raise RuntimeError(
                    "Observed board or garbage differs from known graph node"
                )
            action, last = planner.decide(
                states,
                visible,
                mask,
                held,
                bank,
                combo,
                target - cumulative - payable(bank),
                deadline=deadline,
                nodes=args.nodes,
            )
            if action is None:
                reason = last["stopped"] or "no_book_continuation"
                break
            keys = np.full(15, 11, dtype=np.int64)
            keys[: len(action.keys)] = action.keys
            latency = (perf_counter() - started) * 1000
            if latency > args.ms:
                reason = "serialization_deadline"
                break
            state = env._step(keys)
            after_bank, after_combo, attack = score_lock(
                bank, combo, action.lines, action.base
            )
            result = state.observation
            physical = tuple(map(int, (env._board != 0) @ bitcols))
            effect = [
                int(result["b2b_combo_garbage"][0]),
                int(result["b2b_combo_garbage"][1]),
                int(state.reward["clear"]),
                int(state.reward["attack"]),
                int(env._episode_ended),
            ]
            if (
                effect != [after_bank, after_combo, action.lines, attack, 0]
                or after_bank < bank
                or physical != (0,) * (40 - len(action.board)) + action.board
                or int(result["pieces"][1]) != action.held
            ):
                raise RuntimeError(
                    "Physical key playback differs from public prediction"
                )
            steps.append(
                dict(
                    pieces=list(map(int, obs["pieces"])),
                    remainder=mask,
                    keys=action.keys,
                    board=physical,
                    effects=effect,
                    decision=last,
                    keys_ready_ms=latency,
                )
            )
            cumulative += attack
            states = action.states
            new_draws = action.consumed
    bank, combo, _ = map(int, state.observation["b2b_combo_garbage"])
    completed = packed.book.done(states) and len(steps) == LOCKS
    if completed != (reason == "completed"):
        raise RuntimeError("Unexpected public episode termination")
    return dict(
        seed=seed,
        target=target,
        locks=len(steps),
        completed=completed,
        reason=reason,
        generated=cumulative,
        bank=bank,
        payable=payable(bank),
        total_credit=cumulative + payable(bank),
        hold=int(state.observation["pieces"][1]),
        combo=combo,
        steps=steps,
        last_query=last,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for filename in ("book", "overlay", "reference", "library", "output"):
        parser.add_argument(filename, type=Path)
    parser.add_argument("--ms", type=float, default=90)
    parser.add_argument("--exact-ms", type=float, default=2000)
    parser.add_argument("--nodes", type=int, default=750_000)
    parser.add_argument("--cache-bits", type=int, default=19)
    parser.add_argument("--python-completion", action="store_true")
    parser.add_argument("--play", nargs="+", type=int, default=[])
    args = parser.parse_args()
    if (
        args.output.exists()
        or not isfinite(args.ms)
        or not isfinite(args.exact_ms)
        or not 0 < args.ms <= 100
        or not args.exact_ms > 0
        or args.nodes < 1
        or not 4 <= args.cache_bits <= 23
    ):
        parser.error("Expected a fresh output file, valid budgets and cache size")
    source = json.loads(args.reference.read_bytes())
    data = args.book.read_bytes()
    book_hash = sha256(data).hexdigest()
    overlay_hash = sha256(args.overlay.read_bytes()).hexdigest()
    if (book_hash, overlay_hash) != (source["book_sha256"], source["overlay_sha256"]):
        parser.error("Python reference was generated from a different base or overlay")
    environment = core() if args.play else None
    library = load_library(args.library)
    book = MergedBook(json.loads(data))
    reports = {}
    all_played = []
    for arm in ("base", "closed"):
        if arm == "closed":
            load_overlay(book, args.overlay, book_hash)
        packed = PackedBook(book)
        reports[arm] = gauge(library, packed, arm, source, args)
        if arm == "closed" and args.play:
            for seed in args.play:
                for target in (0, 12):
                    outcome = play(environment, library, packed, seed, target, args)
                    all_played.append(outcome)
                    print(
                        "played",
                        seed,
                        target,
                        outcome["locks"],
                        outcome["reason"],
                        outcome["generated"],
                        outcome["bank"],
                        outcome["payable"],
                        outcome["hold"],
                        flush=True,
                    )
        del packed
    if "tensorflow" in sys.modules:
        raise RuntimeError("Cold solve unexpectedly loaded TensorFlow")
    with args.output.open("x") as destination:
        json.dump(
            dict(
                scope=__doc__,
                book_sha256=book_hash,
                overlay_sha256=overlay_hash,
                reference_sha256=sha256(args.reference.read_bytes()).hexdigest(),
                native_sha256=sha256(args.library.read_bytes()).hexdigest(),
                bounded_ms=args.ms,
                exact_ms=args.exact_ms,
                node_budget=args.nodes,
                cache_bits=args.cache_bits,
                python_completion_parity=args.python_completion,
                reports=reports,
                played=all_played,
            ),
            destination,
            indent=2,
        )
        destination.write("\n")


if __name__ == "__main__":
    main()
