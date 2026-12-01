"""Run and verify paired from-reset finish-polish trials on frozen fresh seeds."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
DOMAIN = "qtris-fallback-finish-polish-heldout-v1"
COUNT = 8
CAP = 512
ARMS = ("default", "polish")
FILES = (
    "fallback_finish.py",
    "public_mcts_closed_book.py",
    "pc_patterns/retro_retile_closed2649_01.json.gz",
    "pc_patterns/retro_public_reset5040_01.json.gz",
)
CHECKPOINT = ROOT / "checkpoints/survival_sold_pc18_distill_01"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def weights(directory):
    meta = (directory / "checkpoint").read_text()
    name = re.search(r'^model_checkpoint_path: "([^"]+)"$', meta, re.M)[1]
    stem = directory / name
    parts = sorted(stem.parent.glob(stem.name + ".data-*"))
    assert parts
    parts.extend((stem.with_suffix(".index"), stem.with_suffix(".objective.json")))
    return {path.name.removeprefix(stem.name): digest(path) for path in parts}


def fingerprint_paths():
    return {
        str(path.relative_to(ROOT)): digest(path)
        for path in (
            Path(__file__).resolve(),
            *(D / name for name in FILES),
            ROOT / "src/qtris/survival/live_pc10.py",
        )
    }


def excluded():
    earlier = json.loads(
        (D / "live_fork_survival_confirm512_16_plan.json").read_bytes()
    )
    names = {*earlier["excluded_panel_sha256"]}
    names.update(
        name
        for pattern in (
            "live_fork_survival*.json",
            "paired_search*.json",
            "public_finish*long512*.json",
        )
        for path in D.glob(pattern)
        if (name := path.name) and "_verified" not in name
    )
    hashes, seeds = {}, set()
    for name in sorted(names):
        path = D / name
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict):
            continue
        observed = {
            int(seed)
            for field in ("seeds", "train_seeds", "validation_seeds")
            for seed in data.get(field, [])
        }
        observed.update(row["seed"] for row in data.get("roots", []) if "seed" in row)
        if observed:
            hashes[name] = sha256(raw).hexdigest()
            seeds.update(observed)
    return hashes, seeds


def seed_stream():
    return [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(COUNT)
    ]


def register(path):
    denied, prior = excluded()
    seeds = seed_stream()
    assert len(set(seeds)) == COUNT and not set(seeds) & prior
    selected, latest = weights(CHECKPOINT), weights(ROOT / "checkpoints/latest")
    assert selected == latest
    anchor = json.loads((D / "public_finish_retile_closed2649_dev08.json").read_bytes())
    plan = dict(
        domain=DOMAIN,
        seeds=seeds,
        cap=CAP,
        order=[ARMS[i % 2 :] + ARMS[: i % 2] for i in range(COUNT)],
        checkpoint=str(CHECKPOINT.relative_to(ROOT)),
        fingerprints=selected,
        excluded_sha256=denied,
        excluded_unique_seeds=len(prior),
        sources_sha256=fingerprint_paths(),
        strict_library_sha256=anchor["repair_library_sha256"],
        profile=dict(
            planner="closed2649",
            garbage_chance=0,
            sims=256,
            leaves=16,
            deadline_ms=100,
            fallback_ms=88,
            finish_ms=8,
        ),
    )
    with path.open("x") as file:
        json.dump(plan, file, indent=2)
        file.write("\n")


def check_plan(plan, verify_latest=False):
    assert plan["domain"] == DOMAIN and plan["seeds"] == seed_stream()
    assert plan["cap"] == CAP
    assert plan["order"] == [list(ARMS[i % 2 :] + ARMS[: i % 2]) for i in range(COUNT)]
    assert plan["sources_sha256"] == fingerprint_paths()
    assert plan["fingerprints"] == weights(ROOT / plan["checkpoint"])
    if verify_latest:
        assert plan["fingerprints"] == weights(ROOT / "checkpoints/latest")
    for name, saved in plan["excluded_sha256"].items():
        assert digest(D / name) == saved


def run(plan, plan_hash, out):
    check_plan(plan, verify_latest=True)
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.live_pc10 import archived_repair, open_live_pc10

    library = archived_repair(ROOT / "build" / "pc10", plan["strict_library_sha256"])
    assert digest(library) == plan["strict_library_sha256"]
    sys.path.insert(0, str(D / "pc_patterns"))
    from fallback_finish import FallbackFinish

    class FinishLog(FallbackFinish):
        def __init__(self, finish):
            super().__init__(self, polish=finish.polish)
            self.native = finish.solver
            self.queries = []
            self.phase = "initial"

        def solve(self, *args, **kwargs):
            left = (kwargs["deadline"] - perf_counter()) * 1000
            result = self.native.solve(*args, **kwargs)
            self.queries.append(
                dict(
                    lock=self.lock,
                    phase=self.phase,
                    start=self.events[-1]["start"]
                    if self.phase == "polish"
                    else self.lock,
                    horizon=kwargs["locks"],
                    minimum_credit=kwargs["min_credit"],
                    spent_ms=result.milliseconds,
                    allowance_ms=left,
                    nodes=result.nodes,
                    status=result.status,
                )
            )
            return result

        def choose(self, position, lock, *args):
            self.lock = lock
            return super().choose(position, lock, *args)

        def _polish(self, position, lock, queue, deadline, match):
            first = len(self.queries)
            self.phase = "polish"
            try:
                result = super()._polish(position, lock, queue, deadline, match)
                if len(self.queries) == first:
                    self.queries.append(
                        dict(
                            lock=lock,
                            phase="polish",
                            start=self.events[-1]["start"],
                            status="no_query",
                            accepted=False,
                        )
                    )
                else:
                    self.queries[-1]["accepted"] = result is not None
                return result
            finally:
                self.phase = "initial"

    class TrackedPlayer:
        def __init__(self, player, enabled):
            self.player = player
            self.enabled = enabled

        def reset(self):
            self.player.args.polish_finish = self.enabled
            self.player.reset()
            assert self.player.finish.polish == self.enabled
            self.player.finish = FinishLog(self.player.finish)

        def decide(self, observation):
            return self.player.decide(observation)

        @property
        def last_completed_simulations(self):
            return self.player.last_completed_simulations

    report = dict(
        plan_sha256=plan_hash,
        cap=CAP,
        seeds=plan["seeds"],
        arms=ARMS,
        order=plan["order"],
        checkpoint=plan["checkpoint"],
        fingerprints=plan["fingerprints"],
        strict_library_sha256=plan["strict_library_sha256"],
        default=[],
        polish=[],
    )
    temporary = out.with_suffix(".partial")
    with open_live_pc10(
        ROOT / plan["checkpoint"],
        cap=CAP,
        planner="closed2649",
        known_zero_garbage=True,
        polish_finish=False,
    ) as player:
        for seed, order in zip(plan["seeds"], plan["order"], strict=True):
            for arm in order:
                trace = []
                game = run_episode(
                    TrackedPlayer(player, arm == "polish"),
                    MatchedEnv(seed, PressureLaw(), CAP),
                    CAP,
                    True,
                    trace,
                )
                game.update(
                    seed=seed,
                    trajectory=trace,
                    book=player.report(trace),
                    finish_queries=player.finish.queries,
                )
                report[arm].append(game)
                temporary.write_text(json.dumps(report, separators=(",", ":")) + "\n")
                temporary.replace(out)
                print(
                    arm,
                    seed,
                    game["locks"],
                    game["stop_reason"],
                    game["realized_attack"],
                    game["cashable_terminal_surge_potential"],
                    flush=True,
                )


def verify(plan, plan_hash, source, output):
    check_plan(plan)
    from verify_live_fork_survival_panel import summarize_pairs, survival_status
    from verify_search_discount import payable, summarize

    sys.path.insert(0, str(D / "pc_patterns"))
    from visible_survival_audit import core, real_replay, shapes_and_kicks

    raw = source.read_bytes()
    data = json.loads(raw)
    assert data["plan_sha256"] == plan_hash and tuple(data["arms"]) == ARMS
    for field in (
        "cap",
        "seeds",
        "order",
        "fingerprints",
        "strict_library_sha256",
        "checkpoint",
    ):
        assert data[field] == plan[field]
    rules, env = shapes_and_kicks(), core()
    result = dict(source_sha256=sha256(raw).hexdigest(), plan_sha256=plan_hash)
    for arm in ARMS:
        assert [g["seed"] for g in data[arm]] == plan["seeds"]
        activity = Counter()
        for game in data[arm]:
            t = game["trajectory"]
            assert len(t) == game["locks"]
            real_replay(game, len(t), [], rules, env, legal=False)
            assert sum(row["effect"][3] for row in t) == game["realized_attack"]
            bank = t[-1]["effect"][0] if t else -1
            assert bank == game["terminal_bank"]
            outcome = survival_status(game, CAP)
            final_payable = (
                None
                if outcome == "censored"
                else 0
                if outcome == "death"
                else payable(bank)
            )
            assert game["cashable_terminal_surge_potential"] == final_payable
            assert sum(x > 100 for x in game["timings"]) == game["misses"]
            assert all(x <= 100 for x in game["timings"][: len(t)])
            assert game["keys_ready_within_deadline"] == len(t)
            chosen = {
                (row["start"], step["lock"])
                for row in game["book"]["fallback_finishes"]
                for step in row.get("polishes", [])
            }
            tagged = {
                (q["start"], q["lock"])
                for q in game["finish_queries"]
                if q.get("accepted")
            }
            assert chosen == tagged
            assert game["breaks"] == sum(
                b["effect"][0] < a["effect"][0] for a, b in zip(t, t[1:])
            )
            for finish in game["book"]["fallback_finishes"]:
                start = finish["start"] - 1
                segment = t[start : start + finish["length"]]
                if finish["completed"] and len(segment) == finish["length"]:
                    assert not any(segment[-1]["board"])
                    assert all(
                        row["decision_reason"] == "public_pc_finish" for row in segment
                    )
                    credit = sum(row["effect"][3] for row in segment)
                    credit += payable(segment[-1]["effect"][0]) - payable(
                        t[start - 1]["effect"][0]
                    )
                    assert credit == finish["credit"]
                    if finish.get("polishes"):
                        activity["completed_polished_finishes"] += 1
                        for step in finish["polishes"]:
                            activity["completed_generated_gain"] += step[
                                "generated_gain"
                            ]
                            activity["completed_bank_gain"] += step["bank_gain"]
            assert not (
                arm == "default"
                and any(q["phase"] == "polish" for q in game["finish_queries"])
            )
            activity.update((q["phase"], q["status"]) for q in game["finish_queries"])
            activity["improvements"] += len(chosen)
        result[arm] = dict(
            **summarize(data[arm]),
            max_ms=max(g["latency_ms"]["max"] for g in data[arm]),
            queries={
                k if isinstance(k, str) else "/".join(k): v for k, v in activity.items()
            },
        )
    pairs = []
    for base, polished in zip(*(data[arm] for arm in ARMS), strict=True):
        outcomes = [survival_status(g, CAP) for g in (base, polished)]
        difference = (
            None
            if "censored" in outcomes
            else (
                polished["realized_attack"]
                + polished["cashable_terminal_surge_potential"]
                - base["realized_attack"]
                - base["cashable_terminal_surge_potential"]
            )
        )
        first = next(
            (
                i
                for i, (x, y) in enumerate(
                    zip(base["trajectory"], polished["trajectory"]), 1
                )
                if any(x[key] != y[key] for key in ("board", "pieces_after", "effect"))
            ),
            None,
        )
        pairs.append(
            dict(
                seed=base["seed"],
                outcomes=outcomes,
                gain=difference,
                first_physical_difference=first,
            )
        )
    result["paired"] = summarize_pairs(pairs, CAP)
    result["pairs"] = pairs
    assert "tensorflow" not in sys.modules
    with output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(result["paired"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    options = p.add_mutually_exclusive_group(required=True)
    options.add_argument("--register", action="store_true")
    options.add_argument("--live", type=Path)
    options.add_argument("--verify", type=Path, nargs=2, metavar=("LIVE", "OUT"))
    options.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.register:
        return register(a.plan)
    raw = a.plan.read_bytes()
    plan, plan_hash = json.loads(raw), sha256(raw).hexdigest()
    if a.check:
        return check_plan(plan, verify_latest=True)
    if a.live:
        if a.live.exists():
            p.error("Choose a fresh live output path")
        return run(plan, plan_hash, a.live)
    return verify(plan, plan_hash, *a.verify)


if __name__ == "__main__":
    main()
