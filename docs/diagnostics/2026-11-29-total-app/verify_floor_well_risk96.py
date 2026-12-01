"""Verify zero-garbage floor-well forks from reset through independent key replay."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from gzip import decompress
from hashlib import sha256
from itertools import takewhile
import json
from math import isfinite, lcm
from pathlib import Path
from random import Random
import sys

import numpy as np

from verify_pressure_risk_forks import (
    FULL,
    PIECES,
    State,
    endpoint,
    install,
    key_record,
    lock_keys,
    payable,
    pressure_environment,
    seed_draws,
    shapes_and_kicks,
)
from paired_seed_bootstrap import bootstrap


D = Path(__file__).resolve().parent
CAP = 512
HORIZONS = (24, 48, 96)
ARMS = ("usual", "spend")
DOMAIN = "qtris-pocket-held-I-risk-96-v1"
NO_ARRIVAL = (0, 0)
SAMPLES = 8


def read(path):
    raw = path.read_bytes()
    return json.loads(decompress(raw) if path.suffix == ".gz" else raw)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_floor(root, state):
    rows = state.board
    gap = 1 << root["column"]
    height = len(rows) - next(i for i, row in enumerate(rows) if row)
    depth = sum(1 for _ in takewhile(lambda row: row == FULL ^ gap, rows[-2::-1]))
    assert depth == root["depth"] >= 4 and height == root["height"] >= 12
    assert rows[-1] and not rows[-1] & gap and (FULL ^ rows[-1]).bit_count() >= 2


def restore(root, game, environment, rules):
    seed, index = root["seed"], root["index"]
    assert root["lock"] == index + 1 <= CAP - HORIZONS[-1] + 1
    assert game["seed"] == seed
    draws = [PIECES.index(p) for p in seed_draws(seed, CAP + 9)]
    env = environment(seed, [NO_ARRIVAL] * CAP)
    obs = env._reset().observation
    state = State()
    prefix = game["trajectory"][:index]
    assert len(prefix) == index
    for event in prefix:
        if "pressure" not in event:
            broke = state.bank >= 0 > event["effect"][0]
            event = dict(
                event,
                pending=0,
                incoming=0,
                hole=None,
                pushed=0,
                cancelled=0,
                broke=broke,
                surge=payable(state.bank) if broke else 0,
                death=None,
            )
        state, obs, _, _ = key_record(event, state, draws, env, obs, NO_ARRIVAL, rules)
        assert not env._episode_ended and not state.packets
    assert list(state.board) == root["board"] and state.held == root["hold"]
    assert (state.bank, state.combo) == (root["bank"], root["combo"])
    assert state.held and state.bank >= 4
    seen = draws[: state.cursor + 6]
    bag_offset = len(seen) % 7
    missed = set(range(1, 8)) - set(seen[-bag_offset:]) if bag_offset else set()
    remainder = sum(1 << (p - 1) for p in missed)
    known = draws[state.cursor : state.cursor + 6]
    assert known == root["known"] and remainder == root["mask"]
    assert obs["pieces"].tolist() == game["trajectory"][index]["pieces_before"]
    check_floor(root, state)
    return env, obs, replace(state, cursor=0)


def public_draws(root, trial):
    generator = Random(f"{DOMAIN}/{root['seed']}/{root['lock']}/{trial}")
    mask = root["mask"] or 127
    remainder = [p for p in range(1, 8) if mask & (1 << (p - 1))]
    generator.shuffle(remainder)
    draws = root["known"] + remainder
    while len(draws) < HORIZONS[-1] + 20:
        bag = list(range(1, 8))
        generator.shuffle(bag)
        draws.extend(bag)
    assert root["worlds"][trial] == draws
    return draws


def verify_arm(label, record, root, draws, source, environment, rules):
    env, before, state = restore(root, source, environment, rules)
    install(env, draws, root["mask"], [])
    obs = env._create_observation()
    assert all(np.array_equal(before[field], obs[field]) for field in before)
    assert record["arm"] == label
    steps, times = record["steps"], record["times"]
    assert 0 < len(times) and all(isfinite(ms) and ms >= 0 for ms in times)
    assert 0 <= len(steps) <= HORIZONS[-1] and len(steps) == record["locks"]
    attack = breaks = 0
    first = None
    for offset, event in enumerate(steps):
        assert event["serialized_ms"] == times[offset] <= 100
        assert event["lock"] == root["lock"] + offset
        state, obs, score, _ = key_record(
            event, state, draws, env, obs, NO_ARRIVAL, rules
        )
        assert not env._episode_ended or offset == len(steps) - 1
        attack += event["effect"][3]
        breaks += score["broke"]
        forced = event["reason"] == "forced_public_first"
        assert forced == (offset == 0 and label == "spend")
        if offset == 0:
            first = dict(
                keys=lock_keys(event["keys"]),
                broke=score["broke"],
                surge=score["surge"],
                attack=event["effect"][3],
                same_effect_as_prescription=(
                    event["board"] == root["after"]
                    and event["effect"] == root["effect"]
                    and state.held == root["after_hold"]
                ),
            )
            if forced:
                assert first["keys"] == lock_keys(root["keys"])
                assert first["same_effect_as_prescription"]
                assert first["broke"] and first["surge"] == root["bank"]
                assert event["pieces_before"][int(first["keys"][0] == 1)] == 1
                assert event["effect"][2] == 3
                assert event["board"][-1] & (1 << root["column"])
    stop = (
        "death"
        if env._episode_ended
        else "horizon"
        if len(steps) == HORIZONS[-1]
        else "deadline"
        if times[-1] > 100
        else "no_keys"
    )
    censored = stop in ("deadline", "no_keys")
    bank = None if censored else 0 if stop == "death" else payable(state.bank)
    assert len(times) == len(steps) + int(censored)
    assert (stop, attack, breaks, bank, max(times)) == (
        record["stop"],
        record["generated"],
        record["breaks"],
        record["bank"],
        record["max_ms"],
    )
    measure = dict(**record, scheduled=HORIZONS[-1], origin_bank=root["bank"])
    return dict(
        locks=len(steps),
        stop=stop,
        first=first,
        breaks=breaks,
        end_bank=state.bank,
        max_ms=max(times),
        endpoints={str(h): endpoint(measure, h) for h in HORIZONS},
    )


def paired_summary(rows, h):
    h = str(h)
    metrics = ("survival", "death", "locks", "realized_attack", "payable_bank")
    observed = []
    for row in rows:
        pair = {a: row["arms"][a]["endpoints"][h] for a in ARMS}
        if all(pair[a]["resolved"] for a in ARMS):
            observed.append(pair)
    totals = {a: {m: sum(p[a][m] for p in observed) for m in metrics} for a in ARMS}
    joint = [p for p in observed if all(p[a]["survival"] for a in ARMS)]
    usual, spend = ARMS
    return dict(
        paired=len(observed),
        unresolved=len(rows) - len(observed),
        arms=totals,
        usual_only=sum(p[usual]["survival"] and p[spend]["death"] for p in observed),
        spend_only=sum(p[spend]["survival"] and p[usual]["death"] for p in observed),
        jointly_survived=len(joint),
        jointly_survived_credit_delta=sum(
            p[spend]["realized_attack"]
            + p[spend]["payable_bank"]
            - p[usual]["realized_attack"]
            - p[usual]["payable_bank"]
            for p in joint
        ),
    )


def equal_seed_summary(groups, h):
    clusters = [paired_summary(rows, h) for rows in groups.values()]
    clusters = [c for c in clusters if c["paired"]]
    if not clusters:
        return None
    scale = lcm(*(c["paired"] for c in clusters))
    weights = [
        (c["spend_only"] - c["usual_only"]) * (scale // c["paired"]) for c in clusters
    ]
    total = scale * len(clusters)
    return dict(
        seeds=len(clusters),
        positive_seeds=sum(w > 0 for w in weights),
        negative_seeds=sum(w < 0 for w in weights),
        mean_delta=sum(weights) / total,
        seed_bootstrap_95=bootstrap(weights, total),
    )


def verify(plan_path, raw_path, allow_partial):
    plan = read(plan_path)
    raw_bytes = raw_path.read_bytes()
    raw = json.loads(decompress(raw_bytes) if raw_path.suffix == ".gz" else raw_bytes)
    assert raw["plan"] == digest(plan_path)
    assert raw["runner"] == digest(D / "floor_well_risk96.py")
    assert plan["domain"] == DOMAIN and plan["horizon"] == HORIZONS[-1]
    assert plan["samples"] == SAMPLES and plan["arms"] == list(ARMS)
    assert all(digest(D / k) == v for k, v in plan["inputs"].items())
    expected = [(i, w) for i in range(len(plan["roots"])) for w in range(SAMPLES)]
    records = raw["rows"]
    assert [(row["root"], row["world"]) for row in records] == expected[: len(records)]
    assert len(records) == len(expected) or allow_partial
    env, rules = pressure_environment(), shapes_and_kicks()
    source = {}
    groups = defaultdict(list)
    by_root = defaultdict(list)
    rows = []
    for row in records:
        i, world = row["root"], row["world"]
        root = plan["roots"][i]
        if i not in source:
            path, arm = root["origins"][0]
            (game,) = [g for g in read(D / path)[arm] if g["seed"] == root["seed"]]
            source[i] = game
        draws = public_draws(root, world)
        order = ARMS if (i + world) % 2 == 0 else ARMS[::-1]
        assert tuple(row["arms"]) == order
        checked = dict(
            root=i, world=world, seed=root["seed"], lock=root["lock"], arms={}
        )
        for a in ARMS:
            checked["arms"][a] = verify_arm(
                a, row["arms"][a], root, draws, source[i], env, rules
            )
        groups[root["seed"]].append(checked)
        by_root[i].append(checked)
        rows.append(checked)
    assert "tensorflow" not in sys.modules
    proof = dict(
        plan=raw["plan"],
        raw=sha256(raw_bytes).hexdigest(),
        worlds=len(rows),
        expected=len(expected),
        checked_prefix_locks=sum(plan["roots"][i]["index"] for i in source),
        replayed_prefix_locks=2 * sum(row["lock"] - 1 for row in rows),
        checked_continuation_locks=sum(
            a["locks"] for row in rows for a in row["arms"].values()
        ),
        stops={a: Counter(row["arms"][a]["stop"] for row in rows) for a in ARMS},
        breaks={a: sum(row["arms"][a]["breaks"] for row in rows) for a in ARMS},
        max_ms={
            a: max((row["arms"][a]["max_ms"] for row in rows), default=0) for a in ARMS
        },
        usual_first_spends=sum(
            bool(
                row["arms"]["usual"]["first"] and row["arms"]["usual"]["first"]["broke"]
            )
            for row in rows
        ),
        usual_matches_prescription=sum(
            bool(
                row["arms"]["usual"]["first"]
                and row["arms"]["usual"]["first"]["same_effect_as_prescription"]
            )
            for row in rows
        ),
        all_pairs={str(h): paired_summary(rows, h) for h in HORIZONS},
        seed_weighted={str(h): equal_seed_summary(groups, h) for h in HORIZONS},
        per_seed={
            seed: {str(h): paired_summary(group, h) for h in HORIZONS}
            for seed, group in groups.items()
        },
        per_root={
            i: {str(h): paired_summary(group, h) for h in HORIZONS}
            for i, group in by_root.items()
        },
        rows=rows,
    )
    return proof


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "raw", "verified"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.verified.exists():
        parser.error("Choose a fresh output")
    proof = verify(args.plan, args.raw, args.allow_partial)
    with args.verified.open("x") as f:
        json.dump(proof, f, indent=2)
        f.write("\n")
    print(proof["worlds"], proof["checked_continuation_locks"], proof["stops"])


if __name__ == "__main__":
    main()
