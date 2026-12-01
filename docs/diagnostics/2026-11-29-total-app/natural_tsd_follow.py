"""Continue the factual and charged six-lock TSD branches through live search."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import ledger, lock_keys
from pc10_early_pc5 import draw_positions, public, read
from retro_retile_closure import digest
from visible_survival_audit import real_replay


SEED = 937950368
LOCK = 425
PREFIX = LOCK - 1
FIXED = 6
CAP = 512
ARMS = ("factual", "charged")
ASSETS = {
    "book_sha256": "retro_capture192_book.json",
    "overlay_sha256": "retro_closure_full01.json.gz",
    "boundary_overlay_sha256": "retro_retile_closed2649_01.json.gz",
    "opening_table_sha256": "retro_public_reset5040_01.json.gz",
}


def fixed_keys(events):
    return [lock_keys(event["keys"]) for event in events]


def check_events(events, audited, raw, draw, hold):
    for i, (event, check) in enumerate(zip(events, audited, strict=True)):
        active = raw[draw + i]
        before = [active, hold, *raw[draw + i + 1 : draw + i + 6]]
        if event["keys"][0] == 1:
            hold = active
        after = [raw[draw + i + 1], hold, *raw[draw + i + 2 : draw + i + 7]]
        if (
            event["board"],
            event["effect"],
            event["pieces_before"],
            event["pieces_after"],
            hold,
        ) != (
            check["board"],
            check["effect"],
            before,
            after,
            check["hold"],
        ):
            raise ValueError(f"Independent playback differs at lock {LOCK + i}")


def prepare(source, study):
    data, receipt = read(source), read(study)
    trace_hash = digest(source)
    if (
        data["cap"] != CAP
        or data.get("pressure")
        or receipt["hashes"].get(source.name) != trace_hash
    ):
        raise ValueError(
            "The charge certificate requires its pinned zero-pressure source"
        )
    checkpoint = Path(data["checkpoint"])
    for name, expected in data["checkpoint_sha256"].items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f"Archived attention checkpoint differs at {name}")
    patterns = Path(__file__).resolve().parent / "pc_patterns"
    for field, name in ASSETS.items():
        if digest(patterns / name) != data[field]:
            raise ValueError(f"Archived graph input differs at {name}")
    (game,) = (item for item in data["episodes"] if item["seed"] == SEED)
    (anchor,) = (
        row
        for row in receipt["reports"][source.name]["anchors"]
        if (row["seed"], row["lock"]) == (SEED, LOCK)
    )
    (charged,) = (
        item
        for item in anchor["delay"]
        if item["length"] == FIXED and item.get("witness")
    )
    rules, environment = shapes_and_kicks(), core()
    states, raw, cursors = draw_positions(game, rules)
    draw = cursors[PREFIX]
    starting_hold, bank = public(states[PREFIX])[2:4]
    if (
        list(public(states[PREFIX])[0]) != anchor["public"][0]
        or states[PREFIX][1] != anchor["before"]
    ):
        raise ValueError("Archived and certified root observations differ")

    choices = {"factual": game["trajectory"][PREFIX : PREFIX + FIXED]}
    play = charged["witness"]
    prefix_proof = real_replay(game, PREFIX, fixed_keys(play), rules, environment)
    hold = starting_hold
    alternative = []
    for i, (certified, checked) in enumerate(zip(play, prefix_proof, strict=True)):
        active = raw[draw + i]
        before = [active, hold, *raw[draw + i + 1 : draw + i + 6]]
        hold = checked["hold"]
        after = [raw[draw + i + 1], hold, *raw[draw + i + 2 : draw + i + 7]]
        if (checked["board"], checked["effect"], hold) != (
            certified["board"],
            certified["effect"],
            certified["hold"],
        ):
            raise ValueError(
                "The charged certificate differs on recursive game playback"
            )
        keys = lock_keys(certified["keys"])
        alternative.append(
            dict(
                keys=[*keys, *((11,) * (15 - len(keys)))],
                board=checked["board"],
                effect=checked["effect"],
                pieces_before=before,
                pieces_after=after,
                decision_reason="forced_charged",
            )
        )
    choices["charged"] = alternative
    evidence = {}
    for label, events in choices.items():
        audited = real_replay(game, PREFIX, fixed_keys(events), rules, environment)
        check_events(events, audited, raw, draw, starting_hold)
        measured = ledger(events, bank)
        if measured != charged["factual" if label == "factual" else "ledger"]:
            raise ValueError("The forced path ledger differs from its certificate")
        evidence[label] = dict(
            verified_locks=PREFIX + len(audited),
            **measured,
            ending_hold=audited[-1]["hold"],
            height=audited[-1]["height"],
            holes=audited[-1]["holes"],
        )
    return data, game, choices, evidence, raw, draw, starting_hold, rules, environment


class ForcedSuffix:
    def __init__(self, player, game, common, fixed, label, rules, restore):
        self.player, self.game, self.common, self.fixed = player, game, common, fixed
        self.label, self.rules, self.restore = label, rules, restore

    def reset(self):
        self.player.reset()
        self.restore(
            self.player.fallback, self.game, self.common + self.fixed, self.rules
        )
        self.player.reasons.extend(["archived"] * len(self.common))
        self.player.reasons.extend([f"forced_{self.label}"] * len(self.fixed))

    def decide(self, observation):
        return self.player.decide(observation)

    @property
    def last_completed_simulations(self):
        return self.player.last_completed_simulations


def record(path, receipt):
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(json.dumps(receipt, separators=(",", ":")) + "\n")
    stage.replace(path)


def follow(prepared, args):
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.survival.live_pc10 import open_live_pc10
    from qtris.training.attack_risk import resolve_checkpoint
    from visible_survival_follow import restore

    data, original, choices, verified, raw, draw, hold, rules, environment = prepared
    checkpoint = Path(data["checkpoint"])
    if checkpoint_hashes(resolve_checkpoint(checkpoint)) != data["checkpoint_sha256"]:
        raise ValueError("The actual selected checkpoint differs from the archive")
    ordered = ARMS[::-1] if args.reverse else ARMS
    receipt = dict(
        source_sha256=digest(args.trace),
        study_sha256=digest(args.study),
        checkpoint=data["checkpoint_sha256"],
        seed=SEED,
        prefix=PREFIX,
        first_live_lock=LOCK + FIXED,
        cap=CAP,
        order=ordered,
        c_puct=args.cpuct,
        prefix_audit=verified,
        episodes={},
        **{name: data[name] for name in ASSETS},
    )
    common = original["trajectory"][:PREFIX]
    with open_live_pc10(
        checkpoint,
        cap=CAP,
        planner="closed2649",
        known_zero_garbage=True,
        cpuct=args.cpuct,
        sims=data["sims"],
        leaves=data["leaves"],
        search_budget_ms=data["fallback_ms"],
        pc_prior_bonus=data["pc_prior_bonus"],
    ) as player:
        expected = (
            data["graph"]["merged_nodes"],
            data["planner_nodes"],
            data["planner_ms"],
            data["decision_ms"],
            data["warm_credit_target"],
        )
        observed = (
            len(player.packed.book.nodes),
            player.args.nodes,
            player.args.planner_ms,
            player.args.decision_ms,
            player.args.warm_credit_target,
        )
        if observed != expected:
            raise ValueError("The live closed2649 profile differs from the source")
        cfg = player.fallback.searcher.cfg
        if cfg.c_puct != args.cpuct or not cfg.total_attack_credit:
            raise ValueError("The selected live MCTS profile differs")
        receipt["live"] = dict(
            library_sha256=digest(Path(player.library._name)),
            salvage_library_sha256=digest(Path(player.salvage.library._name)),
            visible_survival_library_sha256=digest(
                player.args.visible_survival_library
            ),
            gamma=float(cfg.gamma),
            sims=data["sims"],
            leaves=data["leaves"],
            fallback_ms=data["fallback_ms"],
            planner="closed2649",
        )
        for label in ordered:
            game = MatchedEnv(SEED, PressureLaw(), CAP)
            fixed = choices[label]
            policy = ForcedSuffix(player, game, common, fixed, label, rules, restore)
            suffix = []
            result = run_episode(policy, game, CAP - PREFIX - FIXED, True, suffix)
            for event, reason in zip(
                suffix,
                player.reasons[PREFIX + FIXED : PREFIX + FIXED + len(suffix)],
                strict=True,
            ):
                event["decision_reason"] = reason
            branch = [*fixed, *suffix]
            checked = real_replay(
                original, PREFIX, fixed_keys(branch), rules, environment, legal=False
            )
            check_events(branch, checked, raw, draw, hold)
            total = PREFIX + len(branch)
            generated = sum(row["effect"][3] for row in [*common, *branch])
            payable = result["cashable_terminal_surge_potential"]
            receipt["episodes"][label] = dict(
                completed_locks=total,
                whole_generated=generated,
                whole_payable=payable,
                whole_app=(generated + payable) / total
                if payable is not None
                else None,
                independently_verified_locks=total,
                forced=fixed,
                trajectory=suffix,
                book=player.report([*common, *branch]),
                **result,
            )
            record(args.output, receipt)
            print(
                label,
                total,
                generated,
                payable,
                result["stop_reason"],
                result["misses"],
                flush=True,
            )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--verify-prefix-only", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--cpuct", type=float, default=1.5)
    args = parser.parse_args()
    if not args.verify_prefix_only and (args.output is None or args.output.exists()):
        parser.error("Set a fresh result path for live continuation")
    prepared = prepare(args.trace, args.study)
    print(json.dumps(prepared[3], separators=(",", ":")), flush=True)
    if not args.verify_prefix_only:
        follow(prepared, args)


if __name__ == "__main__":
    main()
