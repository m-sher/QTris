"""Compare three real-key interventions from the common seed 626294333 prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import PIECES, payable, seed_draws
from mcts_pc_options import lock_keys
from revealed_survival_audit import masks, offers
from seed626_parent_death import archived, signature
from visible_survival_audit import (
    core,
    holes,
    occupies_spawn_or_height,
    place,
    real_replay,
    scalar_locks,
    shapes_and_kicks,
)

SEED = 626294333
START = 126
N = START - 1
ARMS = ("factual_first", "cash_first", "public_h8_prefix")
ORDERS = (ARMS, ARMS[::-1])


def keys_of(events):
    return [lock_keys(event["keys"]) for event in events]


def same_physical(a, b):
    return (a["board"], a["effect"], a["hold"]) == (
        b["board"],
        b["effect"],
        b["pieces_after"][1],
    )


class Interventions:
    def __init__(self, source, proof):
        self.source_sha = sha256(source).hexdigest()
        self.proof_sha = sha256(proof).hexdigest()
        original = json.loads(source)
        evidence = json.loads(proof)
        self.game = next(g for g in original["selected"] if g["seed"] == SEED)
        self.checkpoint = original["arms"]["selected"]
        self.fingerprint = original["fingerprints"]["selected"]
        self.cap = original["cap"]
        self.prefix = self.game["trajectory"][:N]
        self.factual = self.game["trajectory"][N]
        self.factual_keys = lock_keys(self.factual["keys"])

        assert (evidence["seed"], evidence["sha256"]) == (SEED, self.source_sha)
        assert self.cap > START + 7 and self.game["locks"] == START + 7
        proof = evidence["public_cash"]
        assert proof["status"] == 0 and proof["first_effect"] == [-1, 0, 1, 25, 0]
        self.cash = lock_keys(proof["keys"])
        self.branches = {
            tuple(branch["reveals"]): branch for branch in proof["branches"]
        }
        self.plans = {
            draws: [lock_keys(k) for k in branch["keys"]]
            for draws, branch in self.branches.items()
        }
        self.common = tuple(next(iter(self.plans.values()))[:2])
        assert self.common[0] == self.cash
        assert all(
            tuple(plan[:2]) == self.common and len(plan) == 8
            for plan in self.plans.values()
        )
        public_mask = list(masks(self.game["trajectory"]))[N]
        (self.inferred,) = offers(public_mask)
        assert set(self.plans) == {(self.inferred, k) for k in range(1, 8)}

    def check_keys(self, rules, env):
        factual = real_replay(self.game, N, [self.factual_keys], rules, env)[0]
        assert same_physical(factual, self.factual) and not factual["break_bank"]
        tape = tuple(self.game["trajectory"][k]["pieces_after"][-1] for k in (N, N + 1))
        path = real_replay(self.game, N, self.plans[tape], rules, env)
        assert (
            len(path) == 8
            and [p["effect"] for p in path] == self.branches[tape]["effects"]
        )
        assert [p["break_bank"] for p in path] == [True, *([False] * 7)]
        return dict(
            prefix=N,
            seed=SEED,
            cash_keys=self.cash,
            common_keys=self.common,
            lawful_reveals=list(self.plans),
        )


def terminal_options(previous, event, rules):
    board = tuple(previous["board"])
    bank, combo = previous["effect"][:2]
    active, hold, *_ = event["pieces_before"]
    assert hold
    actions = set()
    for swap, played, kept in ((False, active, hold), (True, hold, active)):
        if swap and active == hold:
            continue
        for footprint, spin in scalar_locks(board, played, swap, rules):
            after, effect = place(board, footprint, spin, bank, combo)
            actions.add((after, effect, kept))
    return dict(
        physical_choices=len(actions),
        surviving=sum(
            not occupies_spawn_or_height(after) and holes(after) <= 50
            for after, *_ in actions
        ),
    )


def verify(data, interventions, rules, env):
    assert (data["source_sha256"], data["proof_sha256"]) == (
        interventions.source_sha,
        interventions.proof_sha,
    )
    assert data["selected_fingerprint"] == interventions.fingerprint
    assert (
        data["seed"] == SEED
        and data["cap"] == interventions.cap
        and data["prefix"] == N
    )
    expected = [(i, arm) for i, order in enumerate(ORDERS) for arm in order]
    assert [(r["round"], r["arm"]) for r in data["runs"]] == expected
    prefix_attack = sum(e["effect"][3] for e in interventions.prefix)
    cash_choice = real_replay(interventions.game, N, [interventions.cash], rules, env)[
        0
    ]
    checked_locks = 0
    results = []
    raw = tuple(map(PIECES.index, seed_draws(SEED, interventions.cap + 8)))
    prefix_cursor = N + sum(
        lock_keys(e["keys"])[0] == 1 and not e["pieces_before"][1]
        for e in interventions.prefix
    )
    for run in data["runs"]:
        trace = run["trajectory"]
        replay = real_replay(
            interventions.game, N, keys_of(trace), rules, env, legal=False
        )
        checked_locks += N + len(replay)
        assert all(same_physical(a, b) for a, b in zip(replay, trace, strict=True))
        assert run["final_lock"] == N + run["locks"] == N + len(trace)
        assert all(ms <= 100 for ms in run["timings"][: len(trace)])
        assert run["misses"] == int(run["stop_reason"] == "deadline")
        terminal = (
            trace[-1]["effect"][0] if trace else interventions.prefix[-1]["effect"][0]
        )
        died = bool(trace and trace[-1]["effect"][-1])
        assert run["own_death"] == died
        assert run["censored"] == (not died and run["final_lock"] < interventions.cap)
        expected_payable = 0 if died else None if run["censored"] else payable(terminal)
        assert run["whole_generated"] == prefix_attack + sum(
            r["effect"][3] for r in trace
        )
        assert run["whole_payable"] == expected_payable
        assert run["whole_bank"] == terminal
        assert run["breaks"] == sum(r["break_bank"] for r in replay)
        planned = 0
        if trace:
            if run["arm"] == "factual_first":
                assert signature(archived(trace[0])) == signature(
                    archived(interventions.factual)
                )
                planned = 1
            else:
                assert same_physical(cash_choice, trace[0])
                assert trace[0]["effect"] == [-1, 0, 1, 25, 0]
                planned = 1
                if run["arm"] == "public_h8_prefix":
                    planned = min(len(trace), 8)
                    if planned == 8:
                        draws = tuple(event["pieces_after"][-1] for event in trace[:2])
                        assert run["observed_branch"] == list(draws)
                        assert [
                            p["effect"] for p in replay[:8]
                        ] == interventions.branches[draws]["effects"]
                        reference = real_replay(
                            interventions.game,
                            N,
                            interventions.plans[draws],
                            rules,
                            env,
                        )
                        assert replay[:8] == reference
        assert run["reasons"].get("forced_public_first", 0) == planned
        held = interventions.prefix[-1]["pieces_after"][1]
        assert held
        for j, (event, played) in enumerate(zip(trace, replay, strict=True)):
            cursor = prefix_cursor + j
            assert event["pieces_before"] == [
                raw[cursor],
                held,
                *raw[cursor + 1 : cursor + 6],
            ]
            held = played["hold"]
            assert event["pieces_after"] == [
                raw[cursor + 1],
                held,
                *raw[cursor + 2 : cursor + 7],
            ]
        assert run["completed_simulations_by_decision"][:planned] == [0] * planned
        result = {
            name: run[name]
            for name in (
                "round",
                "arm",
                "final_lock",
                "stop_reason",
                "whole_generated",
                "whole_bank",
                "whole_payable",
                "breaks",
                "misses",
            )
        }
        result["prescribed_max_ms"] = max(run["timings"][:planned], default=None)
        result["ordinary_max_ms"] = max(run["timings"][planned:], default=None)
        old_death_index = START + 7 - N - 1
        result["alive_at_133"] = (
            len(replay) > old_death_index and not replay[old_death_index]["effect"][-1]
        )
        if result["alive_at_133"]:
            final = replay[old_death_index]
            result["at_133"] = dict(
                bank=final["effect"][0],
                height=final["height"],
                holes=final["holes"],
                generated=prefix_attack
                + sum(r["effect"][3] for r in replay[: old_death_index + 1]),
            )
        if replay:
            result["terminal_geometry"] = {
                k: replay[-1][k] for k in ("height", "holes")
            }
        if died:
            previous = trace[-2] if len(trace) > 1 else interventions.prefix[-1]
            result["terminal_options"] = terminal_options(previous, trace[-1], rules)
            assert run["reasons"].get("forced_loss", 0) == 1
            assert result["terminal_options"]["surviving"] == 0
        results.append(result)
    return dict(checked_locks=checked_locks, results=results)


def run_live(interventions, rules, out):
    from chosen_survival_fork import PrescribedPlacements
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.survival.live_pc10 import open_live_pc10
    from qtris.training.attack_risk import resolve_checkpoint

    class DiagnosticPrefix(PrescribedPlacements):
        def __init__(self, player, game, arm):
            self.arm = arm
            single = (
                interventions.factual_keys if arm == ARMS[0] else interventions.cash
            )
            sequence = interventions.common if arm == ARMS[2] else (single,)
            super().__init__(player, game, interventions.prefix, sequence, rules)
            self.observed_branch = None

        def decide(self, observation):
            if self.arm == ARMS[2] and self.observed_branch is None:
                if self.index == 1:
                    assert int(observation["pieces"][-1]) == interventions.inferred
                if self.index == 2:
                    self.observed_branch = tuple(map(int, observation["pieces"][-2:]))
                    self.sequence = interventions.plans[self.observed_branch]
            return super().decide(observation)

    checkpoint = Path(interventions.checkpoint)
    fingerprint = checkpoint_hashes(resolve_checkpoint(checkpoint.resolve()))
    assert fingerprint == interventions.fingerprint
    report = dict(
        seed=SEED,
        source_sha256=interventions.source_sha,
        proof_sha256=interventions.proof_sha,
        selected_fingerprint=fingerprint,
        prefix=N,
        cap=interventions.cap,
        mode="receipt_selected_prefix_then_ordinary",
        order=ORDERS,
        runs=[],
    )
    prefix_attack = sum(row["effect"][3] for row in interventions.prefix)
    with open_live_pc10(
        checkpoint, cap=interventions.cap, planner="closed2649", known_zero_garbage=True
    ) as player:
        for round_index, order in enumerate(ORDERS):
            for arm in order:
                game = MatchedEnv(SEED, PressureLaw(), interventions.cap)
                fork = DiagnosticPrefix(player, game, arm)
                trace = []
                result = run_episode(fork, game, interventions.cap - N, True, trace)
                final_lock = N + result["locks"]
                generated = prefix_attack + result["realized_attack"]
                bank = (
                    trace[-1]["effect"][0]
                    if trace
                    else interventions.prefix[-1]["effect"][0]
                )
                report["runs"].append(
                    dict(
                        round=round_index,
                        arm=arm,
                        final_lock=final_lock,
                        whole_generated=generated,
                        whole_bank=bank,
                        whole_payable=result["cashable_terminal_surge_potential"],
                        observed_branch=fork.observed_branch,
                        trajectory=trace,
                        **result,
                    )
                )
                pending = out.with_suffix(".partial")
                pending.write_text(json.dumps(report, separators=(",", ":")) + "\n")
                pending.replace(out)
                print(
                    round_index,
                    arm,
                    final_lock,
                    result["stop_reason"],
                    generated,
                    bank,
                    result["breaks"],
                    result["latency_ms"]["max"],
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("proof", type=Path)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--preflight", action="store_true")
    options.add_argument("--live", type=Path)
    options.add_argument("--verify", nargs=2, type=Path, metavar=("LIVE", "OUT"))
    args = p.parse_args()
    study = Interventions(args.source.read_bytes(), args.proof.read_bytes())
    rules, env = shapes_and_kicks(), core()
    if args.preflight:
        print(study.check_keys(rules, env), flush=True)
    elif args.live:
        if args.live.exists():
            p.error("A fresh output path is required")
        run_live(study, rules, args.live)
    else:
        source, output = args.verify
        receipt = source.read_bytes()
        result = verify(json.loads(receipt), study, rules, env)
        with output.open("x") as stream:
            json.dump(
                dict(live_sha256=sha256(receipt).hexdigest(), **result),
                stream,
                indent=2,
            )
            stream.write("\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
