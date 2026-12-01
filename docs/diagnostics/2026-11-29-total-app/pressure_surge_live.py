"""Evaluate the frozen public emergency-surge rule in matched from-reset games."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from live_fork_pressure import (
    CAP,
    CHANCE,
    HELD_OUT_FROM,
    PACKET_LIMIT,
    PARENT,
    ROOT,
    enable_patterns,
    output,
)
from pressure_risk_calibration import fingerprint


ARMS = ("control", "surge")
DOMAIN = "qtris-pressure-emergency-surge-live-v1"
LONG_DOMAIN = "qtris-pressure-emergency-surge-live512-v1"
LONG_CAP = 512
ORIGINAL = "live_fork_pressure15_fresh08.json"
COHORTS = ("pressure_surge_cohort01.json", "pressure_surge_replication_cohort01.json")


def read(path):
    return json.loads(path.read_bytes())


def plan(cap=CAP):
    references = (
        *HELD_OUT_FROM,
        ORIGINAL,
        "live_finish_polish512_08_plan.json",
    )
    if cap == LONG_CAP:
        references = (
            *references,
            "pressure_surge_live192_08.json",
            "live_fork_survival_confirm512_16_plan.json",
        )
    elif cap != CAP:
        raise ValueError("Choose the 192-lock pilot or 512-lock confirmation")
    domain = LONG_DOMAIN if cap == LONG_CAP else DOMAIN
    exclude = set()
    for name in references:
        panel = read(ROOT / name)
        for key in ("seeds", "train_seeds", "validation_seeds"):
            exclude.update(panel.get(key, ()))
    seeds = [
        int.from_bytes(sha256(f"{domain}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(8)
    ]
    assert len(set(seeds)) == 8 and not set(seeds) & exclude
    original = read(ROOT / ORIGINAL)
    for name, digest in original["checkpoints"]["selected"].items():
        assert fingerprint(PARENT / name) == digest
    return dict(
        domain=domain,
        cap=cap,
        seeds=seeds,
        order=[list(ARMS if i % 2 == 0 else ARMS[::-1]) for i in range(8)],
        checkpoint=original["checkpoints"]["selected"],
        pressure=original["pressure"],
        rule=dict(min_bank=4, chosen_h24=0.40, clearance_rows=2, geometry_ms=1.0),
        sources={name: fingerprint(ROOT / name) for name in (*references, *COHORTS)},
    )


def known_cases():
    original, replica = (read(ROOT / name) for name in COHORTS)
    assert original["source_sha256"] == fingerprint(ROOT / ORIGINAL)
    episodes = read(ROOT / ORIGINAL)["selected"]
    for origin in replica["source_inputs"].values():
        path = ROOT / origin["filename"]
        assert fingerprint(path) == origin["sha256"]
        episodes.extend(read(path)["episodes"])
    games = {game["seed"]: game for game in episodes}
    return [
        (root, games[root["seed"]]) for root in (*original["roots"], *replica["roots"])
    ]


def public_spend(position, slot, h24, spent_keys, bot):
    from mcts_pc_options import lock_keys
    from pressure_surge_screen import geometry_candidate
    from qtris.survival.emergency_surge import surge_choice

    safe, scalar = geometry_candidate(position, slot)
    assert safe and scalar is not None
    chosen = position.candidates[slot]
    with patch("qtris.survival.emergency_surge.perf_counter", return_value=0.0):
        selected = surge_choice(position, chosen, h24, bot._holes.count_holes, 0.003)
    assert selected is not None and selected.keys == lock_keys(spent_keys)
    assert scalar["alternate_keys"] == spent_keys
    return scalar


def input_fingerprint(arrays):
    digest = sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


def prove(path):
    enable_patterns()
    from pressure_risk_sample import BlockTensorFlow, public_helpers, replay_positions
    from verify_pressure_risk_forks import shapes_and_kicks

    sys.meta_path.insert(0, BlockTensorFlow())
    controller, attention_inputs = public_helpers()
    bot = controller(single_packet_limit=PACKET_LIMIT)
    rules = shapes_and_kicks()
    checked = []
    for root, game in known_cases():
        for lock, event, position, slot, _ in replay_positions(game, controller, rules):
            if lock != root["lock"]:
                continue
            assert event["keys"] == root["chosen_keys"]
            details = public_spend(
                position, slot, root["chosen_h24"], root["alternate_keys"], bot
            )
            checked.append(
                dict(
                    seed=root["seed"],
                    lock=lock,
                    slot=slot,
                    inputs_sha256=input_fingerprint(attention_inputs(position)),
                    **details,
                )
            )
            break
    assert len(checked) == 4 and "tensorflow" not in sys.modules
    output(path, dict(roots=checked))


def smoke(player, law, target):
    import numpy as np

    from pressure_risk_sample import chosen_slot
    from public_pressure_rescue_follow import restore, step
    from qtris.survival.game import MatchedEnv
    from qtris.survival.legacy_attention import attention_inputs
    from verify_pressure_risk_forks import shapes_and_kicks
    from mcts_pc_options import lock_keys

    bot = player.fallback
    cfg = bot.searcher.cfg
    sims, offsets, evaluate = (
        cfg.num_simulations,
        bot.root_offsets,
        bot.searcher._net_eval,
    )
    assert bot.emergency_surge
    proofs = {
        (r["seed"], r["lock"]): r
        for r in read(ROOT / "pressure_surge_live_known_roots01.json")["roots"]
    }
    rules = shapes_and_kicks()
    results = []
    try:
        cfg.num_simulations = 0
        for root, game in known_cases():
            player.reset()
            env = MatchedEnv(root["seed"], law, CAP)
            restore(bot, env, game["trajectory"][: root["lock"] - 1], rules)
            proof = proofs[root["seed"], root["lock"]]
            observed = {}

            def capture(*inputs):
                assert input_fingerprint(inputs) == proof["inputs_sha256"]
                logits, values, risks = evaluate(*inputs)
                observed["h24"] = float(risks[0, proof["slot"], -1])
                return logits, values, risks

            def select_prior(position):
                assert (
                    input_fingerprint(attention_inputs(position))
                    == proof["inputs_sha256"]
                )
                selection = np.zeros(len(position.candidates), dtype=np.float32)
                slot = chosen_slot(position, lock_keys(root["chosen_keys"]), rules)
                assert slot == proof["slot"]
                selection[slot] = 1e5
                return selection

            bot.root_offsets = select_prior
            bot.searcher._net_eval = capture
            arrivals = [(sum(rows), hole) for rows, hole in env.arrivals]
            played, elapsed, stop = step(bot, env, arrivals, rules)
            assert stop is None
            h24 = observed["h24"]
            spend = h24 >= 0.40
            assert played["reason"] == (
                "anytime_emergency_surge" if spend else "anytime_prior"
            )
            assert played["keys"] == lock_keys(
                root["alternate_keys" if spend else "chosen_keys"]
            )
            if spend:
                assert (
                    played["surge"] == root["bank"]
                    and played["effect"][3] == root["attack"]
                )
                assert bot.last_emergency_surge["chosen_keys"] == lock_keys(
                    root["chosen_keys"]
                )
                assert bot.last_emergency_surge["chosen_h24"] == h24
            results.append(
                dict(
                    seed=root["seed"],
                    lock=root["lock"],
                    archived_h24=root["chosen_h24"],
                    h24=h24,
                    spent=spend,
                    elapsed=elapsed,
                    played=played,
                )
            )
    finally:
        if bot._job is not None:
            bot._job.result()
        cfg.num_simulations, bot.root_offsets = sims, offsets
        bot.searcher._net_eval = evaluate
    output(target, dict(forced_prior=True, roots=results))


class ObserveActivations:
    def __init__(self, player):
        self.player = player
        self.activations = []

    def reset(self):
        self.player.reset()

    @property
    def last_completed_simulations(self):
        return self.player.last_completed_simulations

    def decide(self, observation):
        move = self.player.decide(observation)
        if move.reason == "anytime_emergency_surge":
            self.activations.append(
                dict(
                    lock=len(self.player.reasons),
                    **self.player.fallback.last_emergency_surge,
                )
            )
        return move


def run(plan_path, target, smoke_path):
    enable_patterns()
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.live_pc10 import open_live_pc10

    registered = read(plan_path)
    cap = registered["cap"]
    assert registered == plan(cap)
    if (smoke_path is None) != (cap == LONG_CAP):
        raise ValueError("Request the controlled smoke for the 192-lock pilot")
    if target.exists() or smoke_path is not None and smoke_path.exists():
        raise FileExistsError("Expected fresh run and smoke outputs")
    law = PressureLaw(CHANCE)
    assert registered["pressure"]["reference_id"] == law.reference_id
    result = dict(
        plan_sha256=fingerprint(plan_path), **registered, control=[], surge=[]
    )
    with open_live_pc10(
        PARENT,
        cap=cap,
        planner="closed2649",
        single_packet_limit=PACKET_LIMIT,
        emergency_surge=True,
    ) as player:
        bot = player.fallback
        cfg = bot.searcher.cfg
        assert bot.device == "/GPU:0" and bot.search_pending_packets
        assert (cfg.num_simulations, cfg.leaves_per_round, cfg.c_puct, cfg.gamma) == (
            256,
            16,
            1.5,
            0.97,
        )
        assert cfg.risk_gate and cfg.total_attack_credit and bot.search_budget == 0.088
        result["profile"] = dict(
            library_sha256=fingerprint(Path(player.library._name)),
            runner_sha256=fingerprint(Path(__file__)),
            planner_ms=player.args.planner_ms,
            hybrid_decision_ms=player.args.decision_ms,
            fallback_ms=1000 * bot.search_budget,
            deadline_ms=100,
        )
        if smoke_path is not None:
            smoke(player, law, smoke_path)
        for seed, order in zip(registered["seeds"], registered["order"], strict=True):
            for arm in order:
                if bot._job is not None:
                    bot._job.result()
                bot.emergency_surge = arm == "surge"
                observed = ObserveActivations(player)
                tape = []
                game = run_episode(
                    observed,
                    MatchedEnv(seed, law, cap),
                    cap,
                    True,
                    tape,
                    trace_pressure=True,
                )
                game.update(
                    seed=seed,
                    trajectory=tape,
                    book=player.report(tape),
                    emergency_surge=observed.activations,
                )
                result[arm].append(game)
                partial = target.with_suffix(".partial")
                partial.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                partial.replace(target)
                print(
                    arm,
                    seed,
                    game["locks"],
                    game["stop_reason"],
                    len(observed.activations),
                    game["realized_attack"],
                    game["cashable_terminal_surge_potential"],
                    flush=True,
                )


def verify(plan_path, raw_path, target, runner_source):
    enable_patterns()
    from mcts_pc_options import lock_keys
    from pressure_risk_sample import (
        BlockTensorFlow,
        chosen_slot,
        public_helpers,
        replay_positions,
    )
    from public_pressure_verify import (
        load_rollout,
        pressure_environment,
        replay,
        shapes_and_kicks,
        summarize,
    )

    sys.meta_path.insert(0, BlockTensorFlow())
    registered = read(plan_path)
    cap = registered["cap"]
    data = read(raw_path)
    assert registered == plan(cap) and all(data[k] == v for k, v in registered.items())
    assert fingerprint(plan_path) == data["plan_sha256"]
    assert data["profile"]["runner_sha256"] == fingerprint(runner_source)
    env, native, rules = pressure_environment(), load_rollout(), shapes_and_kicks()
    controller, _ = public_helpers()
    bot = controller(single_packet_limit=PACKET_LIMIT)
    result = dict(
        seeds=registered["seeds"],
        source_sha256=fingerprint(raw_path),
        plan_sha256=data["plan_sha256"],
    )
    for arm in ARMS:
        games = data[arm]
        assert [game["seed"] for game in games] == registered["seeds"]
        rows = []
        for game in games:
            row = replay(game, env, rules, native, cap, CHANCE, 100)
            activations = {event["lock"]: event for event in game["emergency_surge"]}
            assert len(activations) == len(game["emergency_surge"])
            assert arm == "surge" or not activations
            played = [
                i
                for i, event in enumerate(game["trajectory"], 1)
                if event["decision_reason"] == "anytime_emergency_surge"
            ]
            assert played == [i for i in activations if i <= game["locks"]]
            missed = [i for i in activations if i > game["locks"]]
            assert not missed or (
                missed == [game["locks"] + 1] and row["stop_reason"] == "deadline"
            )
            checked = []
            if played:
                for lock, event, position, _, _ in replay_positions(
                    game, controller, rules
                ):
                    if lock not in activations:
                        continue
                    activation = activations[lock]
                    assert activation["source"] in {"anytime_prior", "anytime_mcts"}
                    slot = chosen_slot(
                        position, tuple(activation["chosen_keys"]), rules
                    )
                    assert lock_keys(event["keys"]) != tuple(activation["chosen_keys"])
                    paid = public_spend(
                        position, slot, activation["chosen_h24"], event["keys"], bot
                    )
                    assert event["pressure"]["broke"] and not event["effect"][4]
                    assert (
                        paid["bank"] == event["pressure"]["surge"]
                        and paid["attack"] == event["effect"][3]
                    )
                    checked.append({**activation, **paid})
            assert len(checked) == len(played)
            row["activations"] = checked
            row["censored_activation"] = missed
            rows.append(row)
        result[arm] = dict(summary=summarize(rows, games, cap), games=rows)
    pairs = []
    for control, surge in zip(data["control"], data["surge"], strict=True):
        shared = tuple(zip(control["trajectory"], surge["trajectory"]))
        assert all(
            a["pressure"][k] == b["pressure"][k]
            for a, b in shared
            for k in ("incoming", "hole")
        )
        a, b = (game["cashable_terminal_surge_potential"] for game in (control, surge))
        pairs.append(
            dict(
                seed=control["seed"],
                matched_arrivals=len(shared),
                delta_generated=surge["realized_attack"] - control["realized_attack"],
                delta_payable=None if None in (a, b) else b - a,
            )
        )
    assert "tensorflow" not in sys.modules
    output(target, dict(**result, pairs=pairs))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode, names in (
        ("plan", ("output",)),
        ("prove", ("output",)),
        ("run", ("plan", "output")),
        ("verify", ("plan", "raw", "output")),
    ):
        command = sub.add_parser(mode)
        for name in names:
            command.add_argument(name, type=Path)
        if mode == "plan":
            command.add_argument(
                "--cap", type=int, choices=(CAP, LONG_CAP), default=CAP
            )
        elif mode == "run":
            command.add_argument("smoke", type=Path, nargs="?")
        elif mode == "verify":
            command.add_argument("--runner-source", type=Path, default=Path(__file__))
    args = parser.parse_args()
    if args.command == "plan":
        output(args.output, plan(args.cap))
    elif args.command == "prove":
        prove(args.output)
    elif args.command == "run":
        run(args.plan, args.output, args.smoke)
    else:
        verify(args.plan, args.raw, args.output, args.runner_source)


if __name__ == "__main__":
    main()
