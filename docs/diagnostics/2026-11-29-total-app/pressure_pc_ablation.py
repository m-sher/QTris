"""Measure the effect of enabling the specialized PC planner on matched pressure streams."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


def run(args):
    from public_mcts_closed_book import ClosedBookMCTS
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.survival.live_pc10 import open_live_pc10
    from qtris.training.attack_risk import resolve_checkpoint

    sources = [json.loads(source.read_bytes()) for source in args.reference]
    reference = sources[0]
    cap = reference["cap"]
    checkpoint = Path(reference["checkpoint"])
    law = PressureLaw(reference["pressure"]["chance"])
    fingerprints = checkpoint_hashes(resolve_checkpoint(checkpoint))
    seeds = []
    for source in sources:
        assert source["checkpoint_sha256"] == fingerprints
        assert source["pressure"] == reference["pressure"]
        assert (source["cap"], source["sims"], source["leaves"]) == (192, 256, 16)
        assert source["pressure"]["search_pending_packets"] and law.chance == 0.15
        seeds.extend(source["seeds"])
    assert len(set(seeds)) == len(seeds)
    result = dict(
        seeds=seeds,
        cap=cap,
        pressure=reference["pressure"],
        checkpoint=str(checkpoint),
        checkpoint_sha256=fingerprints,
        reference_sha256={
            path.name: sha256(path.read_bytes()).hexdigest() for path in args.reference
        },
        planner_on=[],
        planner_off=[],
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    with open_live_pc10(
        checkpoint, cap=cap, planner="closed2649", single_packet_limit=4
    ) as player:
        # Use the evaluation runner's control construction. Empty packed book and
        # no repair/finish factories leave exactly the same attention/MCTS fallback.
        control = ClosedBookMCTS(player.fallback, None, player.library, player.args)
        try:
            for index, seed in enumerate(seeds):
                arms = [("planner_on", player), ("planner_off", control)]
                for name, bot in reversed(arms) if index % 2 else arms:
                    trace = []
                    row = run_episode(
                        bot,
                        MatchedEnv(seed, law, cap),
                        cap,
                        True,
                        trace,
                        trace_pressure=True,
                    )
                    row.update(seed=seed, trajectory=trace, book=bot.report(trace))
                    result[name].append(row)
                    stage = args.output.with_suffix(".tmp")
                    stage.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                    stage.replace(args.output)
                    print(
                        name,
                        seed,
                        row["locks"],
                        row["own_death"],
                        row["realized_plus_cashable_app"],
                        flush=True,
                    )
        finally:
            control.close()


def payable_levels_built_on_pc(game):
    """Count increments on PC moves within the surviving, payable final B2B chain."""
    bank = -1
    pc_levels = 0
    for event in game["trajectory"]:
        next_bank, _, lines, _, _ = event["effect"]
        if next_bank < 0:
            pc_levels = 0
        elif next_bank > bank >= 0 and lines and not any(event["board"]):
            pc_levels += 1
        bank = next_bank
    return pc_levels if game["cashable_terminal_surge_potential"] else 0


def verify(args):
    sys.path.insert(0, str(Path(__file__).parent / "pc_patterns"))
    from pc_attack_share import ledger
    from paired_seed_bootstrap import bootstrap
    from public_pressure_verify import (
        load_rollout,
        pressure_environment,
        replay,
        shapes_and_kicks,
        summarize,
    )

    data = json.loads(args.input.read_bytes())
    env, engine, rules = pressure_environment(), load_rollout(), shapes_and_kicks()
    verified = {}
    for name in ("planner_on", "planner_off"):
        games = data[name]
        assert [g["seed"] for g in games] == data["seeds"]
        rows = []
        for game in games:
            row = replay(
                game, env, rules, engine, data["cap"], data["pressure"]["chance"], 100
            )
            pc = ledger(game, rules)
            row["perfect_clears"] = pc.get("pcs", 0)
            row["on_pc"] = pc.get("on_pc", 0)
            row["pc_premium"] = pc.get("pc_scoring_premium", 0)
            row["payable_levels_built_on_pc"] = payable_levels_built_on_pc(game)
            if name == "planner_off":
                assert (
                    not game["book"]["attempts"]
                    and not game["book"]["fallback_finishes"]
                )
            rows.append(row)
        summary = summarize(rows, games, data["cap"])
        for key in ("on_pc", "pc_premium", "payable_levels_built_on_pc"):
            summary[key] = sum(row[key] for row in rows)
        verified[name] = dict(summary=summary, games=rows)
    paired = {}
    for on, off in zip(
        verified["planner_on"]["games"], verified["planner_off"]["games"], strict=True
    ):
        assert on["seed"] == off["seed"]
        if on["censored"] or off["censored"]:
            continue
        paired[on["seed"]] = (
            on["generated"] + on["cashable"] - off["generated"] - off["cashable"]
        )
    verified["resolved_seed_pairs"] = list(paired)
    verified["on_minus_off_credit_by_resolved_seed"] = paired
    for name in ("planner_on", "planner_off"):
        resolved_games = [g for g in data[name] if g["seed"] in paired]
        resolved_rows = [g for g in verified[name]["games"] if g["seed"] in paired]
        if resolved_games:
            verified[name]["resolved_pair_summary"] = summarize(
                resolved_rows, resolved_games, data["cap"]
            )
    if paired:
        verified["resolved_pairs_on_minus_off_scheduled_app_95"] = bootstrap(
            list(paired.values()), len(paired) * data["cap"]
        )
    verified["source_sha256"] = sha256(args.input.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(verified, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_args = sub.add_parser("run")
    run_args.add_argument("output", type=Path)
    run_args.add_argument("reference", type=Path, nargs="+")
    audit_args = sub.add_parser("verify")
    audit_args.add_argument("input", type=Path)
    audit_args.add_argument("output", type=Path)
    args = parser.parse_args()
    (run if args.command == "run" else verify)(args)
