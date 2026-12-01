"""Play matched public continuations after one frozen high-risk placement."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / "pc_patterns"))

DOMAIN = "qtris-prospective-hazard-contrasts-v1"
ARMS = ("chosen", "alternate")


def world(seed, lock, trial, prefix, pieces, n, capacity):
    from public_pressure_verify import pressure_events
    from retro_book import revealed
    from retro_boundary_hold_value import raw_tail

    raw = (pieces[0], *pieces[2:])
    remainder = 0
    for i, e in enumerate(prefix):
        if i == 0:
            u = e["pieces_before"]
            remainder = revealed(remainder, (u[0], *u[2:]))
        advance = 1 + int(e["keys"][0] == 1 and not e["pieces_before"][1])
        remainder = revealed(remainder, e["pieces_after"][-advance:])
    if not prefix:
        remainder = revealed(0, raw)
    root = dict(seed=seed, lock=lock, public=(raw, remainder, pieces[1], 0, 0))
    draws = raw_tail(root, trial, n + 20, DOMAIN + "/draws")
    arrivals = list(pressure_events(seed, capacity, 0.15))[: lock - 1]
    prng = Random(str((DOMAIN + "/arrivals", seed, lock, trial)))
    for _ in range(capacity - len(arrivals)):
        rows = prng.randint(1, 4) if prng.random() < 0.15 else 0
        arrivals.append((rows, prng.randrange(10)))
    return draws, remainder, arrivals


class ForcedFirst:
    def __init__(self, player, keys, *, spend=False):
        from mcts_pc_options import lock_keys

        self.player = player
        self.spend = spend
        self.keys = tuple(lock_keys(keys))

    def decide(self, obs):
        from qtris.survival.controller import Decision

        if self.keys is None:
            return self.player.decide(obs)
        position = self.player.fallback.collect(obs)
        matches = [c for c in position.candidates if c.keys == self.keys]
        if (
            len(matches) != 1
            or matches[0].possibly_dies
            or not (matches[0].breaks if self.spend else matches[0].is_keep)
        ):
            raise ValueError("Frozen keys fail public survival or bank requirements")
        self.player.fallback.commit(position, matches[0])
        self.player.reasons.append("forced_hazard_comparison")
        self.player.last_completed_simulations = 0
        self.keys = None
        return Decision(
            matches[0],
            "forced_hazard_comparison",
            0.0,
            position.coverage_complete,
            False,
            False,
            False,
        )


def one_arm(player, source, root, trial, arm, horizon, rules, law):
    from chain_audit import payable
    from mcts_pc_options import lock_keys
    from hybrid_recovery_forks import install_bags
    from public_pressure_rescue_follow import restore, step
    from qtris.survival.game import MatchedEnv

    seed, lock = root["seed"], root["lock"]
    g = next(g for g in source["selected"] if g["seed"] == seed)
    prefix = g["trajectory"][: lock - 1]
    event = g["trajectory"][lock - 1]
    if root.get("factual_spend"):
        assert root["intervention"] == "spend"
        assert event["keys"] == root["alternate_keys"]
        assert event["decision_reason"] == "anytime_emergency_surge"
        activation = next(item for item in g["emergency_surge"] if item["lock"] == lock)
        assert tuple(activation["chosen_keys"]) == lock_keys(root["chosen_keys"])
        assert activation["chosen_h24"] == root["chosen_h24"]
    else:
        assert tuple(lock_keys(event["keys"])) == tuple(lock_keys(root["chosen_keys"]))
        assert event["decision_reason"].startswith("anytime_")
    origin_bank = prefix[-1]["effect"][0] if prefix else -1
    length = min(horizon, root["horizon"], source["cap"] - lock + 1)
    draws, remainder, arrivals = world(
        seed, lock, trial, prefix, event["pieces_before"], length, source["cap"]
    )
    player.reset()
    game = MatchedEnv(seed, law, source["cap"])
    restore(player.fallback, game, prefix, rules)
    player.reasons = [e["decision_reason"] for e in prefix]
    public = game.public()
    hidden = Random(str((DOMAIN + "/holes", seed, lock, trial)))
    packets = [
        (int(r), hidden.randrange(10), int(timer))
        for r, _, timer in game._garbage_queue
    ]
    game._garbage_queue.clear()
    game._garbage_queue.extend(packets)
    game.arrivals = tuple((((r,) if r else ()), h) for r, h in arrivals)
    install_bags(game, draws, remainder)
    import numpy as np

    assert all(np.array_equal(public[k], game.public()[k]) for k in public)
    runner = ForcedFirst(
        player,
        root[arm + "_keys"],
        spend=arm == "alternate" and root.get("intervention") == "spend",
    )
    steps = []
    reason = None
    times = []
    while len(steps) < length and reason is None:
        ev, ms, reason = step(runner, game, arrivals, rules)
        times.append(ms)
        if ev:
            steps.append(ev)
    stopped = reason not in (None, "death")
    bank = int(game._scorer._b2b)
    return dict(
        seed=seed,
        lock=lock,
        trial=trial,
        arm=arm,
        origin_bank=origin_bank,
        split=root["split"],
        scheduled=length,
        steps=steps,
        stop=reason or "horizon",
        times=times,
        attack=sum(e["effect"][3] for e in steps),
        end_bank=bank,
        ending_payable=None if stopped else 0 if reason == "death" else payable(bank),
        breaks=sum(e["broke"] for e in steps),
        draws=draws,
        pending_world=packets,
        arrivals=arrivals[lock - 1 : lock - 1 + length],
    )


def summarize(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["seed"], row["lock"], row["trial"]][row["arm"]] = row
    results = []
    for (seed, lock, trial), pair in grouped.items():
        if set(pair) != set(ARMS):
            continue
        a, b = (pair[k] for k in ARMS)
        assert all(
            a[k] == b[k]
            for k in ("scheduled", "origin_bank", "draws", "arrivals", "pending_world")
        )
        resolved = all(x["stop"] in ("horizon", "death") for x in pair.values())
        results.append(
            dict(
                seed=seed,
                lock=lock,
                trial=trial,
                saved=(int(a["stop"] == "death") - int(b["stop"] == "death"))
                if resolved
                else None,
                locks_gained=len(b["steps"]) - len(a["steps"]) if resolved else None,
                delta_credit=None
                if None in (a["ending_payable"], b["ending_payable"])
                else b["attack"]
                + b["ending_payable"]
                - a["attack"]
                - a["ending_payable"],
            )
        )
    return results


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("source", "cohort", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--tails", type=int, default=4)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    from chain_audit import shapes_and_kicks
    from qtris.survival.game import PressureLaw
    from qtris.survival.live_pc10 import open_live_pc10

    source = json.loads(args.source.read_bytes())
    plan = json.loads(args.cohort.read_bytes())
    assert plan["source_sha256"] == sha256(args.source.read_bytes()).hexdigest()
    arms = plan["roots"]
    assert len({(r["seed"], r["lock"]) for r in arms}) == len(arms) > 0
    output = dict(
        source_sha256=sha256(args.source.read_bytes()).hexdigest(),
        cohort_sha256=sha256(args.cohort.read_bytes()).hexdigest(),
        domain=DOMAIN,
        horizon=args.horizon,
        tails=args.tails,
        rows=[],
    )
    law = PressureLaw(0.15)
    rules = shapes_and_kicks()
    with open_live_pc10(
        Path("checkpoints/survival_sold_pc18_distill_01"),
        cap=source["cap"],
        planner="closed2649",
        single_packet_limit=4,
    ) as player:
        assert player.fallback.search_pending_packets
        for i, r in enumerate(arms):
            for trial in range(args.tails):
                order = ARMS if (i + trial) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    row = one_arm(
                        player, source, r, trial, arm, args.horizon, rules, law
                    )
                    output["rows"].append(row)
                output["pairs"] = summarize(output["rows"])
                tmp = args.output.with_suffix(".partial")
                tmp.write_text(json.dumps(output, separators=(",", ":")) + "\n")
                tmp.replace(args.output)
                print(r["seed"], r["lock"], trial, output["pairs"][-1], flush=True)


if __name__ == "__main__":
    main()
