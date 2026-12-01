"""Pair forced fourth placements and causal follow-up on matched lawful futures."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
import gzip
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import numpy as np

from hybrid_recovery_forks import (
    PIECES,
    State,
    action_effect,
    advance,
    install_bags,
    seed_draws,
    selected_fingerprints,
    shapes_and_kicks,
)
from mcts_pc_options import lock_keys
from pressure_risk_calibration import CHECKPOINT, fingerprint
from pressure_surge_replication import write
from verify_departure_contingency import root_supply, verify_path


ARMS = ("factual", "proposed")
DOMAIN = "qtris-fourth-placement-exhaustive-forks-v1"
UNIVERSAL_DOMAIN = "qtris-fourth-placement-universal-forks-v1"
HORIZON = 48
CAP = 512
FIRST_REASON = "departure_forced_fourth"
FOLLOW_REASON = "departure_certified_finish"


def read(path):
    return json.loads(path.read_bytes())


def supply(seed, lock, known, mask, reveal, domain=DOMAIN):
    choices = [p for p in range(1, 8) if (mask or 127) & (1 << (p - 1))]
    choices.remove(reveal)
    rng = Random(f"{domain}/{seed}/{lock}/{reveal}")
    rng.shuffle(choices)
    result = [*known, reveal, *choices]
    while len(result) < HORIZON + 20:
        bag = list(range(1, 8))
        rng.shuffle(bag)
        result.extend(bag)
    return result


def state_at(game, lock, rules):
    raw = tuple(map(PIECES.index, seed_draws(game["seed"], CAP + 12)))
    state = State()
    for event in game["trajectory"][: lock - 1]:
        state, _, _ = advance(state, event, raw, rules)
        assert not event["effect"][4]
    return state, raw


def typed_movements(pieces, reveal, keys):
    hold = pieces[1]
    assert hold
    result = []
    for piece, movement in zip([pieces[0], *pieces[2:], reveal], keys, strict=True):
        if movement[0] == 1:
            piece, hold = hold, piece
            movement = movement[1:]
        result.append((piece, tuple(movement)))
    return tuple(result)


def universal_oracle(partial):
    assert partial["include_zero"] and partial["per_seed"] == 0
    counts = Counter()
    arms = {}
    for arm, games in partial["arms"].items():
        selected = arms[arm] = []
        for game in games:
            for item in game["roots"]:
                row = item["physical"]
                counts["arm_roots"] += 1
                if row["best_wins"] <= row["factual_upper"]:
                    continue
                counts["strict_improvements"] += 1
                if row["best_wins"] != len(row["draws"]):
                    continue
                best = next(
                    c for c in row["candidates"] if c["keys"] == row["best_keys"]
                )
                paths = {
                    typed_movements(
                        row["pieces"],
                        reveal,
                        [best["keys"], *best["branches"][str(reveal)]["keys"]],
                    )
                    for reveal in row["draws"]
                }
                common = len(paths) == 1
                counts["universal_arm_roots"] += 1
                counts["common_arm_roots"] += common
                selected.append(
                    dict(seed=game["seed"], root=row, common_typed_path=common)
                )
    return dict(inputs={"source": partial["source"]}, arms=arms, universal=counts)


def make_plan(source, exhaustive, hashes):
    assert source["cap"] == CAP and exhaustive["inputs"]["source"] == hashes["source"]
    rules = shapes_and_kicks()
    assert set(exhaustive["arms"]) == {"selected", "paired_fit"}
    universal = exhaustive.get("universal")
    domain = UNIVERSAL_DOMAIN if universal is not None else DOMAIN
    seen, worlds, roots = {}, [], []
    duplicate_roots = []
    screen = Counter(universal or {})
    prefix_count = duplicates = 0
    for arm in ("selected", "paired_fit"):
        games = {g["seed"]: g for g in source[arm]}
        for item in exhaustive["arms"][arm]:
            receipt = item["root"]
            if receipt is None or receipt["best_wins"] <= receipt["factual_upper"]:
                continue
            seed, lock = item["seed"], receipt["lock"]
            game = games[seed]
            state, raw = state_at(game, lock, rules)
            known, _, mask, draws = root_supply(game, lock - 1)
            assert tuple(state.visible(raw)) == known and mask == receipt["mask"]
            assert (
                state.pieces(raw) == receipt["pieces"]
                and list(draws) == receipt["draws"]
            )
            identity = seed, lock, state, mask, receipt["sunk"]
            if universal is not None:
                # The same geometry and mature phase can carry a different bank
                # after different historical prefixes. Keep the selected source
                # when the entire oracle receipt agrees.
                identity = (
                    seed,
                    lock,
                    replace(state, bank=4),
                    mask,
                    receipt["sunk"],
                )
            if identity in seen:
                duplicates += 1
                if universal is not None:
                    prior_arm, prior_bank, prior_receipt = seen[identity]
                    assert receipt == prior_receipt
                    duplicate_roots.append(
                        dict(
                            seed=seed,
                            lock=lock,
                            kept_arm=prior_arm,
                            kept_bank=prior_bank,
                            excluded_arm=arm,
                            excluded_bank=state.bank,
                        )
                    )
                continue
            seen[identity] = arm, state.bank, receipt
            if universal is not None:
                screen["distinct_public_roots"] += 1
                screen["distinct_common_paths"] += item["common_typed_path"]
                if lock + HORIZON - 1 > CAP:
                    screen["over_cap"] += 1
                    screen["over_cap_common_paths"] += item["common_typed_path"]
                    continue
            assert lock + HORIZON - 1 <= CAP
            prefix_count += lock - 1
            archived = tuple(lock_keys(game["trajectory"][lock - 1]["keys"]))
            actions = {}
            for decision, field in zip(
                ARMS, ("factual_keys", "best_keys"), strict=True
            ):
                choices = [
                    c for c in receipt["candidates"] if c["keys"] == receipt[field]
                ]
                assert len(choices) == 1
                row = choices[0]
                first = archived if decision == "factual" else tuple(row["keys"])
                after, _, _, effect = action_effect(state, first, raw, rules)
                assert not effect[4] and after.bank >= state.bank
                if decision == "factual":
                    expected, _, _, scored = action_effect(
                        state, tuple(row["keys"]), raw, rules
                    )
                    assert (expected, scored) == (after, effect)
                branches = {}
                for p in draws:
                    branch = row["branches"][str(p)]
                    if "keys" in branch:
                        path = (first, *branch["keys"])
                        verify_path(
                            state.board,
                            state.bank,
                            state.combo,
                            state.held,
                            (*known, p),
                            path,
                            receipt["sunk"],
                            branch["cycle_credit"],
                            rules,
                        )
                        branches[str(p)] = dict(
                            follow=branch["keys"], credit=branch["cycle_credit"]
                        )
                    else:
                        assert branch["status"] in {"no_completion", "below_threshold"}
                actions[decision] = dict(first=list(first), branches=branches)
            assert len(actions["proposed"]["branches"]) > len(
                actions["factual"]["branches"]
            )
            index = len(roots)
            roots.append(
                dict(
                    index=index,
                    seed=seed,
                    lock=lock,
                    source_arm=arm,
                    picks=list(draws),
                    board=state.board,
                    cursor=state.cursor,
                    sunk=receipt["sunk"],
                    public=(known, mask, state.held, state.bank, state.combo),
                    actions=actions,
                    improvement=str(
                        Fraction(
                            receipt["best_wins"] - receipt["factual_wins"], len(draws)
                        )
                    ),
                    **(
                        {"common_typed_path": item["common_typed_path"]}
                        if universal is not None
                        else {}
                    ),
                )
            )
            worlds.extend(
                dict(
                    root=index,
                    reveal=p,
                    draws=supply(seed, lock, known, mask, p, domain),
                    order=list(ARMS if (index + j) % 2 == 0 else ARMS[::-1]),
                )
                for j, p in enumerate(draws)
            )
    assert len(worlds) == len({tuple(w["draws"]) for w in worlds})
    return dict(
        hashes=hashes,
        domain=domain,
        horizon=HORIZON,
        cap=CAP,
        checkpoint=selected_fingerprints(),
        one_tail_per_reveal=True,
        roots=roots,
        worlds=worlds,
        prefix_count=prefix_count,
        duplicates=duplicates,
        **(
            dict(screen=screen, duplicate_roots=duplicate_roots)
            if universal is not None
            else {}
        ),
    )


def inputs(source_path, oracle_path):
    oracle = (
        universal_oracle(json.loads(gzip.decompress(oracle_path.read_bytes())))
        if oracle_path.suffix == ".gz"
        else read(oracle_path)
    )
    return (
        read(source_path),
        oracle,
        dict(source=fingerprint(source_path), exhaustive=fingerprint(oracle_path)),
    )


def validated(source_path, oracle_path, plan_path):
    source, exhaustive, hashes = inputs(source_path, oracle_path)
    plan = read(plan_path)
    assert json.loads(json.dumps(make_plan(source, exhaustive, hashes))) == plan
    return source, plan


class Teacher:
    def __init__(self, player, action, rules):
        self.player, self.action, self.rules = player, action, rules
        self.phase, self.tail, self.done = 0, (), False

    def decide(self, observation):
        from pressure_risk_sample import chosen_slot
        from qtris.survival.controller import Decision

        if self.done:
            return self.player.decide(observation)
        start = perf_counter()
        if self.phase == 0:
            reason, recipe = FIRST_REASON, self.action["first"]
        else:
            if self.phase == 1:
                reveal = int(observation["pieces"][-1])
                self.tail = (
                    self.action["branches"].get(str(reveal), {}).get("follow", ())
                )
            if self.phase > len(self.tail):
                self.done = True
                return self.player.decide(observation)
            reason, recipe = FOLLOW_REASON, self.tail[self.phase - 1]
        self.phase += 1
        bot = self.player.fallback
        position = bot.collect(observation, deadline=start + 0.094)
        if (
            not position.coverage_complete
            or not position.features.known.all()
            or position.observation.pending
        ):
            raise RuntimeError("Exact public admission failed on a forced certificate")
        keys = tuple(recipe)
        chosen = position.candidates[chosen_slot(position, keys, self.rules)]
        assert chosen.is_keep and not chosen.possibly_dies
        chosen = replace(chosen, keys=keys)
        bot.commit(position, chosen)
        self.player.reasons.append(reason)
        self.player.last_completed_simulations = 0
        elapsed = (perf_counter() - start) * 1000
        return Decision(chosen, reason, elapsed, True, False, False, False)


def play(player, game, root, world, arm, rules):
    from public_pressure_rescue_follow import restore, step
    from qtris.survival.game import MatchedEnv, PressureLaw

    if player.fallback._job is not None:
        player.fallback._job.result()
    player.reset()
    env = MatchedEnv(root["seed"], PressureLaw(), CAP)
    prefix = game["trajectory"][: root["lock"] - 1]
    restore(player.fallback, env, prefix, rules)
    player.reasons = [e["decision_reason"] for e in prefix]
    before = env.public()
    known, mask, hand, bank, combo = root["public"]
    assert before["pieces"].tolist() == [known[0], hand, *known[1:]]
    assert before["b2b_combo_garbage"].tolist() == [bank, combo, 0]
    install_bags(env, world["draws"], mask)
    assert all(np.array_equal(before[k], env.public()[k]) for k in before)
    teacher = Teacher(player, root["actions"][arm], rules)
    recorded, timing, stop = [], [], None
    arrivals = [(0, 0)] * CAP
    while len(recorded) < HORIZON and stop is None:
        event, ms, stop = step(teacher, env, arrivals, rules)
        timing.append(ms)
        if event:
            recorded.append(event)
    return dict(
        arm=arm,
        scheduled=HORIZON,
        origin_bank=bank,
        stop=stop or "horizon",
        steps=recorded,
        times=timing,
    )


def run(source_path, oracle_path, plan_path, target):
    from qtris.survival.live_pc10 import open_live_pc10

    source, plan = validated(source_path, oracle_path, plan_path)
    if target.exists():
        raise FileExistsError(target)
    games = {
        (arm, game["seed"]): game
        for arm in ("selected", "paired_fit")
        for game in source[arm]
    }
    rules = shapes_and_kicks()
    results = dict(plan_sha256=fingerprint(plan_path), rows=[])
    with open_live_pc10(
        CHECKPOINT, cap=CAP, planner="closed2649", known_zero_garbage=True
    ) as player:
        bot = player.fallback
        assert bot.device == "/GPU:0" and not bot.emergency_surge
        results["library_sha256"] = fingerprint(Path(player.library._name))
        for world in plan["worlds"]:
            root = plan["roots"][world["root"]]
            game = games[root["source_arm"], root["seed"]]
            pair = {
                arm: play(player, game, root, world, arm, rules)
                for arm in world["order"]
            }
            results["rows"].append(
                dict(
                    root=root["index"],
                    reveal=world["reveal"],
                    order=world["order"],
                    arms=pair,
                )
            )
            temp = target.with_suffix(".partial")
            temp.write_text(json.dumps(results, separators=(",", ":")) + "\n")
            temp.replace(target)
            print(
                root["seed"],
                root["lock"],
                world["reveal"],
                [(arm, len(pair[arm]["steps"]), pair[arm]["stop"]) for arm in ARMS],
                flush=True,
            )


def clean_archive_event(event, bank, truth):
    broke = bank >= 0 > event["effect"][0]
    return dict(
        **event,
        pressure=dict(
            incoming=0,
            hole=None,
            pending_before=0,
            pending_after=0,
            cancelled=0,
            pushed=0,
            uncancelled=event["effect"][3],
            surge=truth.payable(bank) if broke else 0,
            broke=broke,
        ),
    )


def audit_arm(row, root, world, game, truth, env_type, rules):
    seed, lock = root["seed"], root["lock"]
    draw = tuple(map(PIECES.index, seed_draws(seed, CAP + 12)))
    arrivals = [(0, 0)] * CAP
    env = env_type(seed, arrivals)
    observation = env._reset().observation
    state = truth.State()
    for i, archived in enumerate(game["trajectory"][: lock - 1]):
        state, observation, _, _ = truth.key_record(
            clean_archive_event(archived, state.bank, truth),
            state,
            draw,
            env,
            observation,
            arrivals[i],
            rules,
        )
        assert not env._episode_ended
    known, mask, hand, bank, combo = root["public"]
    assert (state.board, state.held, state.bank, state.combo, state.cursor) == (
        tuple(root["board"]),
        hand,
        bank,
        combo,
        root["cursor"],
    )
    assert state.pieces(draw) == [known[0], hand, *known[1:]]
    future = world["draws"]
    assert len(future) >= HORIZON + 20 and future[:7] == [*known, world["reveal"]]
    truth.install(env, future, mask, [])
    state = truth.State(state.board, 0, hand, bank, combo)
    after = env._create_observation()
    assert all(
        np.array_equal(observation[k], after[k])
        for k in ("board", "pieces", "b2b_combo_garbage")
    )

    arm = row["arm"]
    action = root["actions"][arm]
    branch = action["branches"].get(str(world["reveal"]))
    expected_forced = [action["first"], *(branch["follow"] if branch else ())]
    steps, timings = row["steps"], row["times"]
    assert row["scheduled"] == HORIZON and row["origin_bank"] == bank
    counts = Counter()
    for i, event in enumerate(steps):
        assert event["lock"] == lock + i and event["serialized_ms"] == timings[i] <= 100
        if i < len(expected_forced):
            assert tuple(lock_keys(event["keys"])) == tuple(expected_forced[i])
            assert event["reason"] == (FIRST_REASON if i == 0 else FOLLOW_REASON)
        else:
            assert event["reason"] not in (FIRST_REASON, FOLLOW_REASON)
        state, observation, effect, empty = truth.key_record(
            event, state, future, env, observation, (0, 0), rules
        )
        counts.update(
            attack=event["effect"][3], breaks=effect["broke"], perfect_clears=empty
        )
        if i < len(expected_forced):
            assert not effect["broke"] and not env._episode_ended
        if branch and i == 6:
            assert (
                empty
                and root["sunk"]
                + counts["attack"]
                + truth.payable(state.bank)
                - truth.payable(bank)
                == branch["credit"]
            )
        if env._episode_ended:
            assert i + 1 == len(steps)
    died = env._episode_ended
    expected_stop = (
        "death"
        if died
        else "horizon"
        if len(steps) == HORIZON
        else "deadline"
        if timings[-1] > 100
        else "no_keys"
    )
    assert row["stop"] == expected_stop
    assert len(timings) == len(steps) + int(expected_stop in {"deadline", "no_keys"})
    return dict(
        endpoint={str(h): truth.endpoint(row, h) for h in (24, 32, HORIZON)},
        prefix=lock - 1,
        locks=len(steps),
        max_ms=max(timings),
        stop=expected_stop,
        followed=bool(branch and len(steps) >= 7),
        **counts,
    )


def totals(entries):
    result = {}
    for h in (24, 32, HORIZON):
        eligible = [
            pair
            for pair in entries
            if all(pair["arms"][arm]["endpoint"][str(h)]["resolved"] for arm in ARMS)
        ]
        counts = {arm: Counter() for arm in ARMS}
        for pair in eligible:
            for arm in ARMS:
                row = pair["arms"][arm]["endpoint"][str(h)]
                counts[arm].update(
                    survival=row["survival"],
                    realized=row["realized_attack"],
                    bank=row["payable_bank"],
                    played=row["locks"],
                )
        gain = sum(
            counts["proposed"][k] - counts["factual"][k] for k in ("realized", "bank")
        )
        result[str(h)] = dict(
            pairs=len(eligible),
            censored=len(entries) - len(eligible),
            gain=gain,
            arms=counts,
        )
    return result


def verify(source_path, oracle_path, plan_path, input_path, output):
    import verify_pressure_risk_forks as truth

    source, plan = validated(source_path, oracle_path, plan_path)
    result = read(input_path)
    assert result["plan_sha256"] == fingerprint(plan_path)
    games = {
        (arm, game["seed"]): game
        for arm in ("selected", "paired_fit")
        for game in source[arm]
    }
    rules, environment = shapes_and_kicks(), truth.pressure_environment()
    roots, seeds, pairs = defaultdict(list), defaultdict(list), []
    for world, pair in zip(plan["worlds"], result["rows"], strict=True):
        assert all(pair[name] == world[name] for name in ("root", "reveal", "order"))
        root = plan["roots"][pair["root"]]
        game = games[root["source_arm"], root["seed"]]
        audited = {
            arm: audit_arm(
                pair["arms"][arm], root, world, game, truth, environment, rules
            )
            for arm in ARMS
        }
        out = dict(
            root=root["index"],
            seed=root["seed"],
            lock=root["lock"],
            reveal=world["reveal"],
            arms=audited,
        )
        roots[root["index"]].append(out)
        seeds[root["seed"]].append(out)
        pairs.append(out)
    assert "tensorflow" not in sys.modules
    write(
        output,
        dict(
            raw_sha256=fingerprint(input_path),
            plan_sha256=fingerprint(plan_path),
            aggregate=totals(pairs),
            by_root={i: totals(r) for i, r in roots.items()},
            by_seed={i: totals(r) for i, r in seeds.items()},
            pairs=pairs,
        ),
    )


def smoke(source_path, oracle_path, plan_path, output):
    import verify_pressure_risk_forks as truth

    source, plan = validated(source_path, oracle_path, plan_path)
    rules, environment = shapes_and_kicks(), truth.pressure_environment()
    games = {
        (arm, game["seed"]): game
        for arm in ("selected", "paired_fit")
        for game in source[arm]
    }
    arrivals = [(0, 0)] * CAP
    counts = Counter()
    for world in plan["worlds"]:
        root = plan["roots"][world["root"]]
        game = games[root["source_arm"], root["seed"]]
        source_draws = tuple(map(PIECES.index, seed_draws(root["seed"], CAP + 12)))
        for arm in ARMS:
            env = environment(root["seed"], arrivals)
            observed = env._reset().observation
            state = truth.State()
            for archived in game["trajectory"][: root["lock"] - 1]:
                state, observed, _, _ = truth.key_record(
                    clean_archive_event(archived, state.bank, truth),
                    state,
                    source_draws,
                    env,
                    observed,
                    (0, 0),
                    rules,
                )
                counts["historical_keys"] += 1
            known, remainder, hand, bank, combo = root["public"]
            assert state.pieces(source_draws) == [known[0], hand, *known[1:]]
            assert (state.board, state.held, state.bank, state.combo, state.cursor) == (
                tuple(root["board"]),
                hand,
                bank,
                combo,
                root["cursor"],
            )
            truth.install(env, world["draws"], remainder, [])
            restored = env._create_observation()
            assert all(
                np.array_equal(observed[k], restored[k])
                for k in ("board", "pieces", "b2b_combo_garbage")
            )
            state = truth.State(state.board, 0, hand, bank, combo)
            recipe = root["actions"][arm]
            branch = recipe["branches"].get(str(world["reveal"]))
            keys = [recipe["first"], *(branch["follow"] if branch else ())]
            gross = 0
            for i, k in enumerate(keys):
                previous_bank = state.bank
                state, effects, _, _, _ = truth.apply(
                    state, world["draws"], tuple(k), (0, 0), rules
                )
                actual = env._step(
                    np.array([*k, *([11] * (15 - len(k)))], dtype=np.int64)
                )
                b, c = map(int, actual.observation["b2b_combo_garbage"][:2])
                assert effects == [
                    b,
                    c,
                    int(actual.reward["clear"]),
                    int(actual.reward["attack"]),
                    int(env._episode_ended),
                ]
                assert (
                    tuple((env._board != 0) @ truth.COLS) == state.board
                    and not env._episode_ended
                    and state.bank >= previous_bank
                )
                assert actual.observation["pieces"].tolist() == state.pieces(
                    world["draws"]
                )
                if i == 0:
                    assert actual.observation["pieces"][-1] == world["reveal"]
                gross += effects[3]
                counts["forced_keys"] += 1
            if branch:
                assert (
                    not any(state.board)
                    and root["sunk"]
                    + gross
                    + truth.payable(state.bank)
                    - truth.payable(bank)
                    == branch["credit"]
                )
                counts["completed_replays"] += 1
            counts["arms"] += 1
    assert "tensorflow" not in sys.modules
    write(output, dict(counts=counts, plan_sha256=fingerprint(plan_path)))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in (
        ("prepare", ("source", "oracle", "output")),
        ("smoke", ("source", "oracle", "plan", "output")),
        ("run", ("source", "oracle", "plan", "output")),
        ("verify", ("source", "oracle", "plan", "raw", "output")),
    ):
        command = commands.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        write(args.output, make_plan(*inputs(args.source, args.oracle)))
        assert "tensorflow" not in sys.modules
    elif args.command == "smoke":
        smoke(args.source, args.oracle, args.plan, args.output)
    elif args.command == "run":
        run(args.source, args.oracle, args.plan, args.output)
    else:
        verify(args.source, args.oracle, args.plan, args.raw, args.output)


if __name__ == "__main__":
    main()
