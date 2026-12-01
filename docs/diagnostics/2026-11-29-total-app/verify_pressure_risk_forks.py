"""Replay the frozen risk-action forks through scalar rules and the real game core."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import (
    FULL,
    PIECES,
    landing,
    payable,
    score,
    seed_draws,
    shapes_and_kicks,
)
from mcts_pc_options import lock_keys
from pressure_two_lock_guard import PublicHistory
from public_pressure_verify import (
    COLS,
    PC_REASONS,
    holes,
    occupies_spawn_or_height,
    pressure_environment,
)
from retro_reentry import load_rollout


DOMAIN = "qtris-prospective-hazard-contrasts-v1"
ARMS = ("chosen", "alternate")
DEADLINE = 100
HORIZONS = (24, 32, 48)


@dataclass(frozen=True)
class State:
    board: tuple = (0,) * 40
    cursor: int = 0
    held: int = 0
    bank: int = -1
    combo: int = -1
    packets: tuple = ()

    def pieces(self, draws):
        return [
            draws[self.cursor],
            self.held,
            *draws[self.cursor + 1 : self.cursor + 6],
        ]


def apply(state, draws, keys, arrival, rules):
    active, hold, preview, *_ = state.pieces(draws)
    swap = keys[0] == 1
    piece = (hold or preview) if swap else active
    pose, cells = landing(state.board, piece, keys[swap:], rules)
    placed = list(state.board)
    for y, x in cells:
        placed[y] |= 1 << x
    residual = [row for row in placed if row != FULL]
    lines = 40 - len(residual)
    locked = [0] * lines + residual
    empty = lines > 0 and not any(locked)
    (bank, combo, attack), _, _ = score(lines, pose[-1], empty, state.bank, state.combo)

    pending = sum(rows for rows, _ in state.packets)
    remaining_attack = attack
    retained = []
    for rows, hole in state.packets:
        used = min(rows, remaining_attack)
        remaining_attack -= used
        if used < rows:
            retained.append((rows - used, hole))
    pushed = col = 0
    if retained and not lines:
        pushed, col = retained.pop(0)
    incoming, hole = arrival
    if incoming:
        retained.append((incoming, hole))

    after = locked[pushed:] + [FULL ^ (1 << col)] * pushed
    cause = dict(
        top_before=occupies_spawn_or_height(locked),
        top_after=occupies_spawn_or_height(after),
        holes=holes(after),
    )
    died = cause["top_before"] or cause["top_after"] or cause["holes"] > 50
    broke = state.bank >= 0 and bank < 0
    effect = [bank, combo, lines, attack, int(died)]
    nxt = State(
        tuple(after),
        state.cursor + 1 + int(swap and not hold),
        active if swap else hold,
        bank,
        combo,
        tuple(retained),
    )
    record = dict(
        incoming=incoming,
        hole=hole if incoming else None,
        pending=pending,
        cancelled=attack - remaining_attack,
        pushed=pushed,
        broke=broke,
        surge=payable(state.bank) if broke else 0,
        death=cause if died else None,
        pending_after=sum(rows for rows, _ in retained),
        uncancelled=remaining_attack,
    )
    return nxt, effect, record, tuple(locked), bool(empty)


def key_record(event, state, draws, env, obs, arrival, rules):
    assert event["pieces_before"] == state.pieces(draws) == obs["pieces"].tolist()
    assert obs["b2b_combo_garbage"].tolist() == [
        state.bank,
        state.combo,
        sum(n for n, _ in state.packets),
    ]
    assert ((obs["board"][..., 0] != 0) @ COLS).tolist() == list(state.board[-24:])
    keys = tuple(lock_keys(event["keys"]))
    nxt, effect, record, _, empty = apply(state, draws, keys, arrival, rules)
    assert event["board"] == list(nxt.board) and event["effect"] == effect
    assert event["pieces_after"] == nxt.pieces(draws)
    if "pressure" in event:
        expected = {key: value for key, value in record.items() if key != "death"}
        expected["pending_before"] = expected.pop("pending")
        assert event["pressure"] == expected
    else:
        for key in (
            "incoming",
            "hole",
            "pending",
            "cancelled",
            "pushed",
            "broke",
            "surge",
            "death",
        ):
            assert event[key] == record[key]
        if record["pending"]:
            assert event["reason"] not in PC_REASONS

    pushed = env._garbage_pushed_rows
    observed = env._step(
        np.asarray([*keys, *([11] * (15 - len(keys)))], dtype=np.int64)
    )
    assert env._garbage_pushed_rows - pushed == record["pushed"]
    assert (
        observed.reward["clear"] == effect[2] and observed.reward["attack"] == effect[3]
    )
    assert int(env._episode_ended) == effect[4]
    assert ((env._board != 0) @ COLS).tolist() == list(nxt.board)
    assert observed.observation["pieces"].tolist() == event["pieces_after"]
    assert observed.observation["b2b_combo_garbage"].tolist() == [
        nxt.bank,
        nxt.combo,
        record["pending_after"],
    ]
    assert list(nxt.packets) == [(n, h) for n, h, _ in env._garbage_queue]
    return nxt, observed.observation, record, empty


def original_arrivals(seed, cap):
    rng = Random(f"qtris-pressure-v1/{seed}")
    return [
        (rng.randint(1, 4) if rng.random() < 0.15 else 0, rng.randrange(10))
        for _ in range(cap)
    ]


def independent_world(seed, lock, trial, raw, state, lengths, scheduled, cap):
    known = state.pieces(raw)
    revealed = raw[: state.cursor + 6]
    if len(revealed) % 7:
        seen = set(revealed[-(len(revealed) % 7) :])
        remainder = 127 ^ sum(1 << (p - 1) for p in seen)
    else:
        remainder = 0
    generator = Random(str((DOMAIN + "/draws", seed, lock, trial)))
    pending = [piece for piece in range(1, 8) if remainder & (1 << (piece - 1))]
    generator.shuffle(pending)
    draws = [known[0], *known[2:], *pending]
    while len(draws) < scheduled + 20:
        new_bag = list(range(1, 8))
        generator.shuffle(new_bag)
        draws.extend(new_bag)
    generator = Random(str((DOMAIN + "/arrivals", seed, lock, trial)))
    arrivals = original_arrivals(seed, cap)[: lock - 1]
    arrivals.extend(
        (
            generator.randint(1, 4) if generator.random() < 0.15 else 0,
            generator.randrange(10),
        )
        for _ in range(cap - len(arrivals))
    )
    generator = Random(str((DOMAIN + "/holes", seed, lock, trial)))
    packets = [(n, generator.randrange(10), 1) for n in lengths]
    return draws, remainder, arrivals, packets


class VerifiedBags:
    def __init__(self, tails):
        self.tails = iter(tails)

    def next_bag(self):
        return list(next(self.tails))


def install(env, draws, remainder, packets):
    remaining = remainder.bit_count() or 7
    first = draws[6 : 6 + remaining]
    assert len(first) == len(set(first)) == remaining
    assert set(first) == {p for p in range(1, 8) if (remainder or 127) & (1 << (p - 1))}
    tails = [draws[i : i + 7] for i in range(6 + remaining, len(draws), 7)]
    assert all(set(bag) == set(range(1, 8)) and len(bag) == 7 for bag in tails)
    piece = type(env._hold_piece)
    env._next_bag = list(map(piece, first))
    env._tetrio_rng = VerifiedBags([tuple(map(piece, bag)) for bag in tails])
    env._garbage_queue.clear()
    env._garbage_queue.extend(packets)


def hard_admission(root, state, raw, packets, rules):
    signatures = set()
    for arm in ARMS:
        keys = tuple(lock_keys(root[f"{arm}_keys"]))
        spend = arm == "alternate" and root.get("intervention") == "spend"
        for hole in range(10):
            # Only the surviving oldest packet can push on this lock.
            unknown = State(
                state.board,
                state.cursor,
                state.held,
                state.bank,
                state.combo,
                tuple((n, hole) for n in packets),
            )
            after, effect, ledger, locked, _ = apply(unknown, raw, keys, (0, 0), rules)
            assert not effect[4]
            if spend:
                assert not packets and state.bank >= 4
                assert ledger["broke"] and after.bank == -1
                assert (
                    ledger["surge"] == payable(state.bank)
                    and effect[3] >= ledger["surge"]
                )
            else:
                assert after.bank >= state.bank
        signatures.add((locked, after.held, tuple(effect[:4])))
    assert len(signatures) == 2


def replay_arm(row, root, game, overall, cap, environment, rules):
    seed, lock, trial = (row[k] for k in ("seed", "lock", "trial"))
    scheduled = min(overall, root["horizon"], cap - lock + 1)
    assert row["scheduled"] == scheduled and row["split"] == root["split"]
    raw = tuple(PIECES.index(p) for p in seed_draws(seed, cap + 9))
    prefix = game["trajectory"][: lock - 1]
    assert len(prefix) == lock - 1
    factual = game["trajectory"][lock - 1]
    assert root["source_arm"] == "selected"
    if root.get("factual_spend"):
        assert (
            root["intervention"] == "spend"
            and factual["keys"] == root["alternate_keys"]
        )
        assert factual["decision_reason"] == "anytime_emergency_surge"
        (activation,) = [
            event for event in game["emergency_surge"] if event["lock"] == lock
        ]
        assert tuple(activation["chosen_keys"]) == lock_keys(root["chosen_keys"])
        assert activation["chosen_h24"] == root["chosen_h24"]
        assert activation["source"] in ("anytime_mcts", "anytime_prior")
    else:
        assert factual["keys"] == root["chosen_keys"]
        assert factual["decision_reason"] in ("anytime_mcts", "anytime_prior")
    source_arrivals = original_arrivals(seed, cap)
    env = environment(seed, source_arrivals)
    obs = env._reset().observation
    state, history = State(), PublicHistory(rules)
    for i, event in enumerate(prefix):
        history.observe(obs)
        history.commit(tuple(lock_keys(event["keys"])))
        state, obs, _, _ = key_record(
            event, state, raw, env, obs, source_arrivals[i], rules
        )
        assert not env._episode_ended
    public = history.observe(obs)
    planned = root["public"]
    assert tuple(planned["board"]) == public.board == state.board
    assert (
        list(public.pieces)
        == state.pieces(raw)
        == planned["pieces"]
        == factual["pieces_before"]
    )
    assert public.bank == state.bank == planned["bank"] == row["origin_bank"]
    assert public.combo == state.combo == planned["combo"]
    assert list(public.packets) == [n for n, _ in state.packets] == planned["packets"]
    assert (
        sum(public.packets)
        == planned["pending"]
        == factual["pressure"]["pending_before"]
    )
    assert [(n, col, 1) for n, col in state.packets] == list(env._garbage_queue)
    spend = root.get("intervention") == "spend"
    if spend:
        assert root["chosen_h24"] >= 0.40 and not public.packets
    else:
        assert (
            root["chosen_h24"] >= 0.20
            and root["chosen_h24"] - root["alternate_h24"] >= 0.05
        )
    hard_admission(root, state, raw, public.packets, rules)

    draws, remainder, arrivals, packets = independent_world(
        seed, lock, trial, raw, state, public.packets, scheduled, cap
    )
    assert planned["bag_remainders"] == [remainder]
    assert draws == row["draws"] and row["arrivals"] == [
        list(r) for r in arrivals[lock - 1 : lock - 1 + scheduled]
    ]
    assert row["pending_world"] == [list(p) for p in packets]
    install(env, draws, remainder, packets)
    env.events = arrivals
    state = State(
        state.board,
        0,
        state.held,
        state.bank,
        state.combo,
        tuple((n, h) for n, h, _ in packets),
    )
    after_replacement = env._create_observation()
    for field in ("board", "pieces", "b2b_combo_garbage"):
        assert np.array_equal(obs[field], after_replacement[field])

    steps, times = row["steps"], row["times"]
    assert len(steps) <= scheduled and all(isfinite(ms) and ms >= 0 for ms in times)
    if steps:
        assert tuple(lock_keys(steps[0]["keys"])) == tuple(
            lock_keys(root[f"{row['arm']}_keys"])
        )
        assert steps[0]["reason"] == "forced_hazard_comparison"
    counts = Counter()
    for offset, event in enumerate(steps):
        assert (
            event["serialized_ms"] == times[offset] <= DEADLINE
            and event["lock"] == lock + offset
        )
        if offset:
            assert event["reason"] != "forced_hazard_comparison"
        state, obs, receipt, empty = key_record(
            event, state, draws, env, obs, arrivals[lock - 1 + offset], rules
        )
        counts.update(
            attack=event["effect"][3],
            breaks=receipt["broke"],
            incoming=receipt["incoming"],
            pushed=receipt["pushed"],
            cancelled=receipt["cancelled"],
            surge=receipt["surge"],
            perfect_clears=empty,
        )
        if spend and offset == 0 and row["arm"] == "alternate":
            assert (
                receipt["surge"] == root["bank"]
                and event["effect"][3] == root["attack"]
            )
        if spend:
            counts["further_breaks"] += int(offset > 0 and receipt["broke"])
        assert not env._episode_ended or offset == len(steps) - 1

    stop = row["stop"]
    censored = stop in ("deadline", "no_keys")
    assert len(times) == len(steps) + int(censored)
    assert stop == (
        "death"
        if env._episode_ended
        else "horizon"
        if len(steps) == scheduled
        else "deadline"
        if times[-1] > DEADLINE
        else "no_keys"
    )
    assert (row["attack"], row["breaks"], row["end_bank"]) == (
        counts["attack"],
        counts["breaks"],
        state.bank,
    )
    cashable = None if censored else 0 if stop == "death" else payable(state.bank)
    assert cashable == row["ending_payable"]
    terminal = sum(n for n, _ in state.packets)
    assert (
        planned["pending"] + counts["incoming"]
        == counts["cancelled"] + counts["pushed"] + terminal
    )
    return dict(
        locks=len(steps),
        prefix=len(prefix),
        stop=stop,
        scheduled=scheduled,
        cashable=cashable,
        ending_bank=state.bank,
        terminal_pending=terminal,
        max_ms=max(times),
        censored=censored,
        **counts,
    )


def endpoint(row, horizon):
    scheduled = row["scheduled"] >= horizon
    steps = row["steps"][:horizon]
    last = steps[-1]["effect"] if steps else None
    died = bool(last and last[4])
    resolved = scheduled and (died or len(steps) == horizon)
    bank = last[0] if last else row["origin_bank"]
    return dict(
        scheduled=scheduled,
        resolved=resolved,
        death=died if resolved else None,
        survival=not died if resolved else None,
        locks=len(steps),
        realized_attack=sum(event["effect"][3] for event in steps),
        ending_bank=bank,
        payable_bank=(0 if died else payable(bank)) if resolved else None,
    )


def aggregate(pairs):
    result = {}
    for h in HORIZONS:
        entries = [pair["endpoints"][str(h)] for pair in pairs]
        scheduled = [p for p in entries if p["chosen"]["scheduled"]]
        observed = [p for p in scheduled if all(p[arm]["resolved"] for arm in ARMS)]
        arms = {
            arm: {
                key: sum(pair[arm][key] for pair in observed)
                for key in (
                    "death",
                    "survival",
                    "locks",
                    "realized_attack",
                    "payable_bank",
                )
            }
            for arm in ARMS
        }
        result[str(h)] = dict(
            scheduled=len(scheduled),
            excluded_short_schedule=len(entries) - len(scheduled),
            resolved=len(observed),
            censored=len(scheduled) - len(observed),
            arms=arms,
            chosen_only_survived=sum(
                p["chosen"]["survival"] and not p["alternate"]["survival"]
                for p in observed
            ),
            alternate_only_survived=sum(
                p["alternate"]["survival"] and not p["chosen"]["survival"]
                for p in observed
            ),
        )
    return result


def verify(source, cohort, receipt, allow_partial):
    assert cohort["source_sha256"] == receipt["source_sha256"]
    assert (
        receipt["domain"] == DOMAIN
        and receipt["tails"] == cohort.get("tails", 4)
        and receipt["horizon"] == 48
    )
    expected = [
        (root["seed"], root["lock"], trial, arm)
        for i, root in enumerate(cohort["roots"])
        for trial in range(receipt["tails"])
        for arm in (ARMS if (i + trial) % 2 == 0 else ARMS[::-1])
    ]
    rows = receipt["rows"]
    actual = [(row["seed"], row["lock"], row["trial"], row["arm"]) for row in rows]
    assert actual == expected[: len(actual)] and len(actual) % 2 == 0
    assert allow_partial or actual == expected
    roots = {(r["seed"], r["lock"]): r for r in cohort["roots"]}
    games = {game["seed"]: game for game in source["selected"]}
    assert len(roots) == len(cohort["roots"])
    assert all(r["seed"] in cohort["split"][r["split"]] for r in cohort["roots"])
    assert [game["seed"] for game in source["selected"]] == source["seeds"]

    rules, environment = shapes_and_kicks(), pressure_environment()
    pairs, original, masked, seen = [], [], [], Counter()
    for i in range(0, len(rows), 2):
        pair = {row["arm"]: row for row in rows[i : i + 2]}
        left, right = (pair[arm] for arm in ARMS)
        ident = left["seed"], left["lock"], left["trial"]
        assert all(
            left[k] == right[k]
            for k in (
                "seed",
                "lock",
                "trial",
                "origin_bank",
                "split",
                "scheduled",
                "draws",
                "arrivals",
                "pending_world",
            )
        )
        root = roots[ident[:2]]
        audited = {
            arm: replay_arm(
                pair[arm],
                root,
                games[ident[0]],
                receipt["horizon"],
                source["cap"],
                environment,
                rules,
            )
            for arm in ARMS
        }
        a, b = (audited[arm] for arm in ARMS)
        resolved = not (a["censored"] or b["censored"])
        saved = int(a["stop"] == "death") - int(b["stop"] == "death")
        locks = b["locks"] - a["locks"]
        credit = (
            (right["attack"] + b["cashable"] - left["attack"] - a["cashable"])
            if resolved
            else None
        )
        original.append(
            dict(
                seed=ident[0],
                lock=ident[1],
                trial=ident[2],
                saved=saved,
                locks_gained=locks,
                delta_credit=credit,
            )
        )
        masked.append(
            {
                **original[-1],
                "saved": saved if resolved else None,
                "locks_gained": locks if resolved else None,
            }
        )
        pairs.append(
            dict(
                seed=ident[0],
                lock=ident[1],
                trial=ident[2],
                split=root["split"],
                resolved=resolved,
                saved=saved if resolved else None,
                locks_gained=locks if resolved else None,
                delta_credit=credit,
                arms=audited,
                endpoints={
                    str(h): {arm: endpoint(pair[arm], h) for arm in ARMS}
                    for h in HORIZONS
                },
            )
        )
        seen.update(
            played=sum(x["locks"] for x in audited.values()),
            prefix=sum(x["prefix"] for x in audited.values()),
            arms=2,
        )
    assert receipt["pairs"] in (original, masked)
    by_seed, by_split = defaultdict(list), defaultdict(list)
    for pair in pairs:
        by_seed[pair["seed"]].append(pair)
        by_split[pair["split"]].append(pair)
    return dict(
        pairs=pairs,
        checked=dict(seen),
        completed=actual == expected,
        aggregate=aggregate(pairs),
        by_seed={seed: aggregate(entries) for seed, entries in by_seed.items()},
        by_split={name: aggregate(entries) for name, entries in by_split.items()},
    )


def height(board):
    return next((40 - i for i, row in enumerate(board) if row), 0)


def verify_spend_screen(source, cohort, sample, curves):
    from pressure_risk_calibration import ledger

    meta = ledger(sample)
    assert meta["source_sha256"] == cohort["source_sha256"]
    assert meta["tensor_sha256"] == cohort["sample_sha256"]
    assert sha256(curves.read_bytes()).hexdigest() == cohort["curves_sha256"]
    with np.load(curves, allow_pickle=False) as archive:
        forecasts = archive["curves"][:, -1]
        assert str(archive["tensor_sha256"]) == meta["tensor_sha256"]
        assert (
            str(archive["ledger_sha256"])
            == sha256(sample.with_suffix(".json").read_bytes()).hexdigest()
        )
    row_index = {
        (row["seed"], row["lock"]): i
        for i, row in enumerate(meta["rows"])
        if row["arm"] == "selected"
    }
    source_games = {g["seed"]: g for g in source["selected"]}
    rules, engine = shapes_and_kicks(), load_rollout()
    ranked, audited = {}, []
    for site in cohort["sites"]:
        seed, lock = site["seed"], site["lock"]
        before, event = source_games[seed]["trajectory"][lock - 2 : lock]
        board, pieces = tuple(before["board"]), event["pieces_before"]
        bank, combo = before["effect"][:2]
        planned = site["public"]
        assert list(board) == planned["board"] and pieces == planned["pieces"]
        assert [bank, combo] == [planned["bank"], planned["combo"]] and bank >= 4
        assert event["keys"] == site["chosen_keys"]
        assert event["decision_reason"] in ("anytime_mcts", "anytime_prior")
        assert (
            event["pressure"]["pending_before"] == planned["pending"] == 0
            and not planned["packets"]
        )
        scheduled = source["cap"] - lock + 1
        assert scheduled >= 32 and site["horizon"] == (48 if scheduled >= 48 else 32)
        assert float(forecasts[row_index[seed, lock]]) == site["chosen_h24"] >= 0.40

        before_state = State(board, 0, pieces[1], bank, combo, ())
        draws = [pieces[0], *pieces[2:]]
        shapes = {}
        for arm in ARMS:
            nxt, effects, receipt, _, _ = apply(
                before_state,
                draws,
                tuple(lock_keys(site[f"{arm}_keys"])),
                (0, 0),
                rules,
            )
            shapes[arm] = height(nxt.board), holes(nxt.board)
            assert (
                shapes[arm] == (site[f"{arm}_height"], site[f"{arm}_holes"])
                and not effects[4]
            )
            if arm == "alternate":
                assert receipt["surge"] == site["bank"] == bank
                assert receipt["broke"] and effects[3] == site["attack"]
            else:
                assert nxt.bank >= bank

        batch = engine.enumerate([board], [pieces], [bank], [combo])
        keeps, spends = [], []
        for i in range(batch.offsets[0], batch.offsets[1]):
            after_bank, _, _, _, dead = map(int, batch.effects[i])
            if dead:
                continue
            after = tuple(map(int, batch.boards[i]))
            if after_bank >= bank:
                keeps.append(height(after))
            else:
                spends.append((height(after), holes(after)))
        lowest = min(keeps)
        accepted = [
            outcome
            for outcome in spends
            if outcome[0] <= lowest - 2 and outcome[1] <= shapes["chosen"][1]
        ]
        assert (
            lowest == site["min_keep_height"] and min(accepted) == shapes["alternate"]
        )
        ranking = sha256(f"qtris-paid-room-v1/{seed}/{lock}".encode()).hexdigest()
        assert ranking == site["ranking"] and site["intervention"] == "spend"
        if seed not in ranked or ranked[seed]["ranking"] > ranking:
            ranked[seed] = site
        audited.append(
            dict(
                seed=seed,
                lock=lock,
                native_preserving=len(keeps),
                native_spends=len(spends),
            )
        )
    assert list(ranked.values()) == cohort["roots"]
    assert len(audited) == cohort["counts"]["two_rows_below_all_keeps"]
    return audited


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "cohort", "receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--curves", type=Path)
    args = parser.parse_args()
    payloads = [path.read_bytes() for path in (args.source, args.cohort, args.receipt)]
    source, cohort, receipt = map(json.loads, payloads)
    hashes = [sha256(data).hexdigest() for data in payloads]
    assert (receipt["source_sha256"], receipt["cohort_sha256"]) == tuple(hashes[:2])
    result = verify(source, cohort, receipt, args.allow_partial)
    if any(root.get("intervention") == "spend" for root in cohort["roots"]):
        if not (args.sample and args.curves):
            parser.error("Verify a spend screen with the frozen --sample and --curves")
        result["spend_screen"] = verify_spend_screen(
            source, cohort, args.sample, args.curves
        )
    result.update(
        source_sha256=hashes[0], cohort_sha256=hashes[1], receipt_sha256=hashes[2]
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
