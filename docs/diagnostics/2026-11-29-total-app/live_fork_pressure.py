"""Compare the selected and credit-weighted policies under live public packet search."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np

from verify_attention_fallback_fit import digest, fingerprints, variables

ROOT = Path(__file__).resolve().parent
PARENT = Path("checkpoints/survival_sold_pc18_distill_01")
CREDIT = Path("checkpoints/survival_live_fork_credit_01")
ARMS = ("selected", "paired_fit")
CAP = 192
CHANCE = 0.15
PACKET_LIMIT = 4
DOMAIN = "qtris-live-fork-pressure15-fresh-v1"
REFERENCE = "public_finish_retile_closed2649_pressure15_packets_rep08.json"
HELD_OUT_FROM = (
    REFERENCE,
    "public_finish_retile_closed2649_pressure15_packets_dev08.json",
    "public_finish_retile_closed2649_dev08.json",
    "public_finish_retile_closed2649_rep08.json",
    "public_finish_retile_closed2649_long512_08.json",
    "public_finish_salvage_replication_08.json",
    "public_finish_salvage_long512_08.json",
    "sparse_projection_192_08.json",
    "sparse_projection_512_08.json",
    "fork_projection_fresh512_08.json",
    "live_fork_weighted_fresh512_08.json",
    "live_fork_pairs01.json",
)


def output(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def plan():
    reserved = set()
    for name in HELD_OUT_FROM:
        panel = json.loads((ROOT / name).read_bytes())
        for key in ("seeds", "train_seeds", "validation_seeds"):
            reserved.update(panel.get(key, ()))
    seeds = [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(8)
    ]
    if len(set(seeds)) != 8 or reserved.intersection(seeds):
        raise ValueError("Pressure panel overlaps registered seeds")
    law = f"chance-{CHANCE}-uniform1to4-v1"
    check = {}
    for arm, path in zip(ARMS, (PARENT, CREDIT), strict=True):
        check[arm] = fingerprints(path / "ckpt-1")
    return dict(
        seed_domain=DOMAIN,
        cap=CAP,
        seeds=seeds,
        order=[list(ARMS if i % 2 == 0 else ARMS[::-1]) for i in range(8)],
        checkpoints=check,
        pressure=dict(
            chance=CHANCE,
            law=law,
            reference_id=sha256(law.encode()).hexdigest(),
            single_packet_limit=PACKET_LIMIT,
            search_pending_packets=True,
        ),
        disjoint_sources={name: digest(ROOT / name) for name in HELD_OUT_FROM},
    )


def read_plan(path):
    data = json.loads(path.read_bytes())
    if data != plan():
        raise ValueError("Registered pressure panel differs from the fixed inputs")
    return data


def enable_patterns():
    directory = str(ROOT / "pc_patterns")
    if directory not in sys.path:
        sys.path.insert(0, directory)


def smoke(plan_path, target):
    registered = read_plan(plan_path)
    enable_patterns()
    from known_book_keycheck import core
    from public_pressure_verify import (
        load_rollout,
        pressure_environment,
        pressure_events,
        replay,
        shapes_and_kicks,
    )

    original, fitted = (variables(path / "ckpt-1") for path in (PARENT, CREDIT))
    if original.keys() != fitted.keys() or [
        name for name in original if original[name] != fitted[name]
    ] != ["model/score_top/kernel"]:
        raise ValueError("Fitted checkpoint changes more than the policy projection")

    class WrappedCore(core()):
        def reset(self):
            return self._reset()

        def step(self, action):
            sample = self._step(action)
            sample.is_last = lambda: self._episode_ended
            return sample

    module = ModuleType("TetrisEnv.PyTetrisEnv")
    module.PyTetrisEnv = WrappedCore
    module._surge_segments = WrappedCore._reset.__globals__["_surge_segments"]
    with patch.dict(sys.modules, {module.__name__: module}):
        from qtris.survival.game import MatchedEnv, PressureLaw

    law = PressureLaw(CHANCE)
    assert law.reference_id == registered["pressure"]["reference_id"]
    for seed in registered["seeds"]:
        actual, source = law.events(seed, CAP)
        assert source is None
        assert [(sum(rows), hole) for rows, hole in actual] == list(
            pressure_events(seed, CAP, CHANCE)
        )
    old = json.loads((ROOT / REFERENCE).read_bytes())
    game = old["episodes"][0]
    env = MatchedEnv(game["seed"], law, CAP)
    altered = MatchedEnv(game["seed"], law, CAP)
    sample_lock = next(
        lock
        for lock, event in enumerate(game["trajectory"])
        if event["pressure"]["incoming"] > 0
        and game["trajectory"][lock + 1]["pressure"]["pushed"] > 0
        and not event["pressure"]["pending_before"]
    )
    tape = list(altered.arrivals)
    rows, hole = tape[sample_lock]
    tape[sample_lock] = rows, (hole + 1) % 10
    altered.arrivals = tuple(tape)
    for lock, event in enumerate(game["trajectory"][: sample_lock + 2]):
        real, counterfactual = env.public(), altered.public()
        assert set(real) == {"board", "pieces", "b2b_combo_garbage"}
        assert all(np.array_equal(real[k], counterfactual[k]) for k in real)
        assert real["pieces"].tolist() == event["pieces_before"]
        assert int(real["b2b_combo_garbage"][2]) == event["pressure"]["pending_before"]
        for side in (env, altered):
            side.play(np.asarray(event["keys"], dtype=np.int64))
        assert ((env._board != 0) @ (1 << np.arange(10))).tolist() == event["board"]
    assert not np.array_equal(env.public()["board"], altered.public()["board"])
    audit = replay(
        game,
        pressure_environment(),
        shapes_and_kicks(),
        load_rollout(),
        CAP,
        CHANCE,
        100,
    )
    assert "tensorflow" not in sys.modules
    output(
        target,
        dict(
            plan_sha256=digest(plan_path),
            pressure_events_checked=CAP * len(registered["seeds"]),
            live_source_sha256=digest(ROOT / REFERENCE),
            archive_keys_checked=audit["locks"],
            live_path_keys_checked=sample_lock + 2,
            sampled_hole_hidden_until_push=True,
            changed_checkpoint_tensor="model/score_top/kernel",
        ),
    )


def live(plan_path, target):
    from public_mcts import run_episode
    from qtris.demo.loading import load_placement_checkpoint
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.live_pc10 import open_live_pc10

    if target.exists():
        raise FileExistsError(target)
    registered = read_plan(plan_path)
    law = PressureLaw(CHANCE)
    assert law.reference_id == registered["pressure"]["reference_id"]
    adjusted, _, scale = load_placement_checkpoint(CREDIT)
    result = dict(
        plan_sha256=digest(plan_path), **registered, selected=[], paired_fit=[]
    )
    with open_live_pc10(
        PARENT, cap=CAP, planner="closed2649", single_packet_limit=PACKET_LIMIT
    ) as player:
        bot = player.fallback
        cfg = bot.searcher.cfg
        if (
            (cfg.num_simulations, cfg.leaves_per_round, cfg.c_puct, cfg.gamma)
            != (256, 16, 1.5, 0.97)
            or not bot.search_pending_packets
            or bot._single_packet_limit != PACKET_LIMIT
            or not cfg.risk_gate
            or not cfg.total_attack_credit
            or player.visible_survival is not None
            or bot.search_budget != 0.088
        ):
            raise ValueError(
                "Pressure profile differs from the live closed2649 defaults"
            )
        result["profile"] = dict(
            planner="closed2649",
            device=bot.device,
            sims=cfg.num_simulations,
            leaves=cfg.leaves_per_round,
            cpuct=cfg.c_puct,
            gamma=cfg.gamma,
            risk_threshold=cfg.risk_threshold,
            fallback_ms=1000 * bot.search_budget,
            decision_ms=player.args.decision_ms,
            planner_ms=player.args.planner_ms,
            deadline_ms=100,
            library_sha256=digest(Path(player.library._name)),
            source_sha256=digest(Path(__file__)),
        )
        net = bot.searcher.net
        kernel = net.score_top.kernel
        projections = dict(
            selected=kernel.numpy(), paired_fit=adjusted.score_top.kernel.numpy()
        )
        assert scale == bot.return_scale and not np.array_equal(*projections.values())
        for before, candidate in zip(net.weights, adjusted.weights, strict=True):
            if before is not kernel:
                np.testing.assert_array_equal(before.numpy(), candidate.numpy())
        for seed, order in zip(registered["seeds"], registered["order"], strict=True):
            for arm in order:
                if bot._job is not None:
                    bot._job.result()
                kernel.assign(projections[arm])
                np.testing.assert_array_equal(kernel.numpy(), projections[arm])
                tape = []
                game = run_episode(
                    player,
                    MatchedEnv(seed, law, CAP),
                    CAP,
                    True,
                    tape,
                    trace_pressure=True,
                )
                game.update(seed=seed, trajectory=tape, book=player.report(tape))
                result[arm].append(game)
                stage = target.with_suffix(".partial")
                stage.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                stage.replace(target)
                print(
                    arm,
                    seed,
                    game["locks"],
                    game["own_death"],
                    game["misses"],
                    game["realized_attack"],
                    game["cashable_terminal_surge_potential"],
                    flush=True,
                )


def verify(plan_path, source, target):
    registered = read_plan(plan_path)
    enable_patterns()
    from paired_seed_bootstrap import bootstrap
    from public_pressure_pending_search_audit import first_change, pending_search
    from public_pressure_verify import (
        load_rollout,
        pc_attack,
        pc_profile,
        pressure_environment,
        replay,
        shapes_and_kicks,
        summarize,
    )

    data = json.loads(source.read_bytes())
    if any(data[key] != value for key, value in registered.items()):
        raise ValueError("Live receipt does not match the registered pressure panel")
    if data["plan_sha256"] != digest(plan_path) or data["profile"][
        "source_sha256"
    ] != digest(Path(__file__)):
        raise ValueError("Live plan or controller runner differs")
    environment, engine, rules = (
        pressure_environment(),
        load_rollout(),
        shapes_and_kicks(),
    )
    result = dict(
        source_sha256=digest(source),
        plan_sha256=data["plan_sha256"],
        profile=data["profile"],
        seeds=registered["seeds"],
    )
    packet_history = {}
    for arm in ARMS:
        games = data[arm]
        if [g["seed"] for g in games] != registered["seeds"]:
            raise ValueError(
                "Pressure verification requires both complete session arms"
            )
        rows = []
        pressure_counts = Counter()
        for g in games:
            audit = replay(g, environment, rules, engine, CAP, CHANCE, 100)
            audit.update(pc_attack(g["trajectory"]))
            played = g["completed_simulations_by_decision"][: g["locks"]]
            lengths, _, admitted, reasons = pending_search(
                {**g, "completed_simulations_by_decision": played}
            )
            packet_history[arm, g["seed"]] = lengths, admitted
            pressure_counts.update(
                searched_pending=len(admitted),
                multi_packet_searches=sum(len(r["packets"]) > 1 for r in admitted),
                selected_search_key=sum(
                    r["reason"] == "anytime_mcts" for r in admitted
                ),
                searched_immediate_deaths=sum(r["died"] for r in admitted),
                searched_immediate_breaks=sum(r["broke"] for r in admitted),
            )
            audit["pending_reasons"] = reasons
            rows.append(audit)
        result[arm] = dict(
            summary=summarize(rows, games, CAP),
            pending_search=pressure_counts,
            pc_profile=pc_profile(rows),
            games=rows,
        )
    pairs = []
    for selected, treatment, before, after in zip(
        data["selected"],
        data["paired_fit"],
        result["selected"]["games"],
        result["paired_fit"]["games"],
        strict=True,
    ):
        shared = tuple(zip(selected["trajectory"], treatment["trajectory"]))
        for a, b in shared:
            assert all(
                a["pressure"][field] == b["pressure"][field]
                for field in ("incoming", "hole")
            )
        lengths, _ = packet_history["selected", before["seed"]]
        divergence, _ = first_change(selected, treatment, lengths)
        gain = None
        if before["cashable"] is not None and after["cashable"] is not None:
            gain = (after["generated"] + after["cashable"]) - (
                before["generated"] + before["cashable"]
            )
        pairs.append(
            dict(
                seed=before["seed"],
                gain=gain,
                matched_arrivals=len(shared),
                both_completed=all(
                    not g["own_death"] and g["locks"] == CAP
                    for g in (selected, treatment)
                ),
                first_physical_change=divergence,
                pending_search={
                    arm: packet_history[arm, before["seed"]][1] for arm in ARMS
                },
            )
        )
    gains = [row["gain"] for row in pairs if row["gain"] is not None]
    denominator = CAP * len(gains)
    result.update(
        pairs=pairs,
        resolved_pairs=len(gains),
        delta_credit_per_scheduled_lock=sum(gains) / denominator if gains else None,
        paired_seed_95=bootstrap(gains, denominator) if gains else None,
    )
    assert "tensorflow" not in sys.modules
    output(target, result)


def archive(source, receipt):
    from qtris.demo.replay_archive import archive_evaluation
    from qtris.survival.game import PressureLaw

    verified = json.loads(receipt.read_bytes())
    if verified["source_sha256"] != digest(source):
        raise ValueError("Archive requires the independent pressure receipt")
    data = json.loads(source.read_bytes())
    paths = []
    for arm, label in zip(
        ARMS, ("selected attention", "credit-weighted attention"), strict=True
    ):
        games = [
            dict(
                seed=g["seed"],
                trajectory=g["trajectory"],
                locks=g["locks"],
                died=g["own_death"],
                counts=dict(attack=g["realized_attack"], breaks=g["breaks"]),
                payable=g["cashable_terminal_surge_potential"],
            )
            for g in data[arm]
        ]
        record = archive_evaluation(
            games,
            title=f"QTris MCTS, {label}, 15% packet pressure, 192 locks",
            cap=CAP,
            source=f"{source}#{arm}",
            pressure=PressureLaw(CHANCE),
        )
        if record is not None:
            paths.append(str(record))
    print(json.dumps(paths))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode, arguments in (
        ("plan", ("output",)),
        ("smoke", ("plan", "output")),
        ("run", ("plan", "output")),
        ("verify", ("plan", "input", "output")),
        ("archive", ("input", "receipt")),
    ):
        command = sub.add_parser(mode)
        for argument in arguments:
            command.add_argument(argument, type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        output(args.output, plan())
    if args.command == "smoke":
        smoke(args.plan, args.output)
    if args.command == "run":
        live(args.plan, args.output)
    if args.command == "verify":
        verify(args.plan, args.input, args.output)
    if args.command == "archive":
        archive(args.input, args.receipt)


if __name__ == "__main__":
    main()
