"""Reconstruct root eligibility at each archived search's committed simulation count."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from queue import SimpleQueue
import sys
from time import perf_counter
from unittest.mock import patch

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / "pc_patterns"))


def replay(player, source, root, rules):
    from public_pressure_rescue_follow import restore
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.public_mcts import _public_root_seed

    game = next(g for g in source["selected"] if g["seed"] == root["seed"])
    env = MatchedEnv(game["seed"], PressureLaw(0.15), source["cap"])
    player.reset()
    bot = player.fallback
    restore(bot, env, game["trajectory"][: root["lock"] - 1], rules)
    position = bot.collect(env.public())
    assert _public_root_seed(position).hex() == root["world"]
    allowed = [
        i
        for i, c in enumerate(position.candidates)
        if c.is_keep and not c.possibly_dies
    ]
    slots = [root[k + "_native"]["native_slots"] for k in ("chosen", "alternate")]
    target = root["archived_simulations"]
    original = bot.searcher.search
    captured = {}

    def observe(*args, **kwargs):
        publish = kwargs["on_round"]

        def snapshot(result, done, eligibility):
            publish(result, done)
            if int(done[0]) != target:
                return
            pi, visits, descriptors, dead, _ = result
            assert not dead[0]
            for arm, ids in zip(("chosen", "alternate"), slots, strict=True):
                assert len(ids) == 1
                j = ids[0]
                action = position.candidates[root[arm + "_native"]["public_slots"][0]]
                mapped = bot.placement_key(
                    position.observation.pieces, descriptors[0, j]
                )
                assert mapped == bot.placement_key(
                    position.observation.pieces,
                    (int(action.is_hold), *action.placement),
                )
                captured[arm] = dict(
                    eligible=bool(eligibility[0, j]),
                    visits=int(visits[0, j]),
                    probability=float(pi[0, j]),
                )

        kwargs.update(on_round=snapshot, round_gate_masks=True)
        return original(*args, **kwargs)

    updates = SimpleQueue()
    with patch.object(bot.searcher, "search", observe):
        bot._search(position, allowed, perf_counter() + 10, updates)
    while not updates.empty():
        _, index, simulations = updates.get()
        if simulations == target:
            captured["replicated_choice"] = (
                index in root["chosen_native"]["public_slots"]
            )
    assert len(captured) == 3, captured
    return dict(seed=root["seed"], lock=root["lock"], simulations=target, **captured)


def main():
    from chain_audit import shapes_and_kicks
    from qtris.survival.live_pc10 import open_live_pc10

    p = ArgumentParser(description=__doc__)
    for key in ("source", "cohort", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output file")
    cohort = json.loads(args.cohort.read_bytes())
    assert sha256(args.source.read_bytes()).hexdigest() == cohort["source_sha256"]
    source = json.loads(args.source.read_bytes())
    rules = shapes_and_kicks()
    with open_live_pc10(
        Path("checkpoints/survival_sold_pc18_distill_01"),
        cap=source["cap"],
        planner="closed2649",
        single_packet_limit=4,
    ) as player:
        rows = [replay(player, source, r, rules) for r in cohort["roots"]]
    report = dict(cohort_sha256=sha256(args.cohort.read_bytes()).hexdigest(), rows=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
