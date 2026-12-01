"""Continue exact public placements from a common archived prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from public_mcts import run_episode
from qtris.survival.controller import Decision
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.live_pc10 import open_live_pc10
from visible_survival_follow import core, landing, lock_keys, real_replay, restore
from visible_survival_follow import shapes_and_kicks


class PrescribedPlacements:
    def __init__(self, player, game, prefix, sequence, rules):
        self.player, self.game, self.prefix = player, game, prefix
        self.sequence, self.rules = sequence, rules

    def reset(self):
        self.player.reset()
        restore(self.player.fallback, self.game, self.prefix, self.rules)
        self.player.reasons.extend(["archived"] * len(self.prefix))
        self.index = 0

    @property
    def last_completed_simulations(self):
        return self.player.last_completed_simulations

    def decide(self, observation):
        if self.index >= len(self.sequence):
            return self.player.decide(observation)
        keys = self.sequence[self.index]
        self.index += 1
        start = perf_counter()
        position = self.player.fallback.collect(observation, deadline=start + 0.090)
        assert position.coverage_complete and position.features.known.all()
        active, hold = map(int, observation["pieces"][:2])
        assert hold
        swap = keys[0] == 1
        pose, _ = landing(
            tuple(map(int, position.features.board @ (1 << np.arange(10)))),
            hold if swap else active,
            keys[swap:],
            self.rules,
        )
        (candidate,) = (
            c
            for c in position.candidates
            if c.placement == pose and c.is_hold == swap and not c.possibly_dies
        )
        self.player.fallback.commit(position, candidate)
        self.player.reasons.append("forced_public_first")
        self.player.last_completed_simulations = 0
        ms = (perf_counter() - start) * 1000
        return Decision(
            candidate, "forced_public_first", ms, True, ms > 100, False, False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=1975973)
    parser.add_argument("--arm", default="puct_15")
    parser.add_argument("--lock", type=int, default=144)
    parser.add_argument("--keys", type=int, nargs="+", default=[6, 7, 8, 8, 2, 10])
    parser.add_argument("--recovery-receipt", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    source = args.trace.read_bytes()
    data = json.loads(source)
    (original,) = [g for g in data[args.arm] if g["seed"] == args.seed]
    p = args.lock - 1
    prefix = original["trajectory"][:p]
    first = original["trajectory"][p]
    cap = data["cap"]
    rules = shapes_and_kicks()
    if args.recovery_receipt:
        receipt = json.loads(args.recovery_receipt.read_bytes())
        assert receipt["source_sha256"] == sha256(source).hexdigest()
        (case,) = [r for r in receipt["results"] if r["lock"] == args.lock]
        assert case["status"] == 0 and case["keys"][0] == first["keys"]
        choices = [
            ("factual_public_six", [lock_keys(k) for k in case["factual_keys"]]),
            ("visible_recovery_six", [lock_keys(k) for k in case["keys"]]),
        ]
    else:
        choices = [
            ("factual_first", [lock_keys(first["keys"])]),
            ("alternate_first", [tuple(args.keys)]),
        ]
    if args.reverse:
        choices.reverse()
    episodes = {}
    with open_live_pc10(
        Path(data["checkpoint"]),
        cap=cap,
        planner="closed2649",
        known_zero_garbage=True,
        cpuct=data["arms"][args.arm],
    ) as player:
        for label, sequence in choices:
            game = MatchedEnv(args.seed, PressureLaw(), cap)
            fork = PrescribedPlacements(player, game, prefix, sequence, rules)
            suffix = []
            result = run_episode(fork, game, cap - p, True, suffix)
            assert suffix
            if label.startswith("factual"):
                assert all(
                    actual[k] == expected[k]
                    for actual, expected in zip(
                        suffix[: len(sequence)],
                        original["trajectory"][p : p + len(sequence)],
                        strict=True,
                    )
                    for k in ("board", "effect", "pieces_after")
                )
            elif label == "alternate_first":
                assert suffix[0]["board"] != first["board"]
            elif label == "visible_recovery_six":
                assert [e["effect"] for e in suffix[: len(sequence)]] == case["effects"]
            checked = real_replay(
                original,
                p,
                [row["keys"] for row in suffix],
                rules,
                core(),
                legal=False,
            )
            assert all(
                (a["board"], a["hold"], a["effect"])
                == (b["board"], b["pieces_after"][1], b["effect"])
                for a, b in zip(checked, suffix, strict=True)
            )
            generated = result["realized_attack"] + sum(e["effect"][3] for e in prefix)
            payable = result["cashable_terminal_surge_potential"]
            horizon = p + result["locks"]
            episodes[label] = dict(
                seed=args.seed,
                completed_locks=horizon,
                whole_generated=generated,
                whole_payable=payable,
                whole_app=(generated + payable) / horizon
                if payable is not None
                else None,
                **result,
                trajectory=suffix,
                book=player.report([*prefix, *suffix]),
            )
            print(
                label,
                horizon,
                result["own_death"],
                result["misses"],
                generated,
                payable,
                flush=True,
            )
    args.out.write_text(
        json.dumps(
            dict(
                source_sha256=sha256(source).hexdigest(),
                profile=data["checkpoint_sha256"],
                prefix=p,
                lock=args.lock,
                cap=cap,
                c_puct=data["arms"][args.arm],
                **(
                    {
                        "recovery_sha256": sha256(
                            args.recovery_receipt.read_bytes()
                        ).hexdigest()
                    }
                    if args.recovery_receipt
                    else {}
                ),
                episodes=episodes,
            ),
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
