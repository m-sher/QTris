"""Find lower-risk placements already admitted by an archived final search gate."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from gzip import compress, decompress
import json
from pathlib import Path
from queue import SimpleQueue
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pressure_risk_alternatives import MIN_DELTA, ordered
from pressure_risk_calibration import (
    CHECKPOINT,
    FIELDS,
    fingerprint,
    head_batches,
    ledger,
)

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / "pc_patterns"))


def read(path):
    raw = path.read_bytes()
    return json.loads(decompress(raw) if path.suffix == ".gz" else raw)


def output(path, document):
    payload = (
        json.dumps(document, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    )
    with path.open("xb") as handle:
        handle.write(compress(payload, mtime=0) if path.suffix == ".gz" else payload)


def load_plan(source, plan_path, sample, curves, previous):
    from hashlib import sha256

    prior = read(previous)
    payload = plan_path.read_bytes()
    plan_sha = sha256(
        decompress(payload) if plan_path.suffix == ".gz" else payload
    ).hexdigest()
    plan = read(plan_path)
    if (
        plan["source_sha256"] != fingerprint(source)
        or plan["source_sha256"] != prior["source_sha256"]
        or plan["tensor_sha256"] != prior["sample_sha256"]
        or plan["chosen_curves_sha256"] != fingerprint(curves)
        or plan["split"] != prior["split"]
        or plan["counts"] != prior["counts"]
        or plan_sha != prior["plan_sha256"]
    ):
        raise ValueError("Frozen source, tensor, split or public risk plan differs")
    meta = ledger(sample)
    if meta["tensor_sha256"] != plan["tensor_sha256"]:
        raise ValueError("Pressure input sample differs from the archived plan")
    rows = plan["rows"]
    if len(rows) != plan["counts"]["matched_admission_roots"]:
        raise ValueError("Unexpected number of planned roots")
    for root in rows:
        event = meta["rows"][root["tensor_row"]]
        assert (event["seed"], event["lock"], event["arm"], event["slot"]) == (
            root["seed"],
            root["lock"],
            root["source_arm"],
            root["chosen_slot"],
        )
        assert root["seed"] in plan["split"][root["split"]]
    with np.load(sample, allow_pickle=False) as archive:
        arrays = tuple(
            archive[field][[r["tensor_row"] for r in rows]] for field in FIELDS
        )
    return plan, plan_sha, meta["checkpoint_hashes"]["selected"], arrays, prior


def rank_scores(plan, arrays, hashes, previous):
    score_rows = []
    old = {(r["seed"], r["lock"]): r for r in previous["checked"]}
    for start, risks, device in head_batches(arrays, hashes):
        for i, values in enumerate(risks[:, :, -1], start):
            root = plan["rows"][i]
            chosen = float(values[root["chosen_slot"]])
            if not np.isclose(chosen, root["chosen_h24"], rtol=0, atol=1e-5):
                raise ValueError("Frozen chosen forecast does not reproduce")
            choices = [(float(values[r["slot"]]), r) for r in root["alternatives"]]
            assert all(np.isfinite(value) and 0 <= value <= 1 for value, _ in choices)
            choices.sort(
                key=lambda item: (item[0], len(item[1]["keys"]), item[1]["keys"])
            )
            expected = old[root["seed"], root["lock"]]
            if not np.isclose(expected["lower_h24"], choices[0][0], atol=1e-5, rtol=0):
                raise ValueError("The original root risk ranking fails to reproduce")
            if expected["qualified"] != (
                root["chosen_h24"] - choices[0][0] >= MIN_DELTA
            ):
                raise ValueError("The original risk floor classification changed")
            score_rows.append(choices)
    assert len(score_rows) == len(old) == len(plan["rows"])
    return score_rows, device


def recheck_position(position, observation, known, arrays):
    from qtris.survival.legacy_attention import attention_inputs

    view = position.observation
    root = dict(
        board=(position.features.board @ (1 << np.arange(10))).tolist(),
        pieces=list(view.pieces),
        bank=view.b2b,
        combo=view.combo,
        pending=view.pending,
        packets=list(position.pending_packets or ()),
        bag_remainders=list(position.bag_remainders),
    )
    if (
        root != known
        or not position.coverage_complete
        or not position.features.known.all()
        or not np.array_equal(observation["pieces"], view.pieces)
        or any(
            not np.array_equal(before, actual[0])
            for before, actual in zip(arrays, attention_inputs(position), strict=True)
        )
    ):
        raise ValueError("Restored public position or model inputs differ")


def replay(player, game, root, ranked, arrays, rules, cap):
    from mcts_pc_options import lock_keys
    from public_pressure_rescue_follow import restore
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.public_mcts import _public_root_seed

    index = root["lock"] - 1
    event = game["trajectory"][index]
    target = game["completed_simulations_by_decision"][index]
    if (
        not target
        or target != root["archived_simulations"]
        or event["keys"] != root["chosen_keys"]
    ):
        raise ValueError("Frozen native search receipt differs from the played lock")

    environment = MatchedEnv(game["seed"], PressureLaw(0.15), cap)
    player.reset()
    bot = player.fallback
    restore(bot, environment, game["trajectory"][:index], rules)
    observation = environment.public()
    position = bot.collect(observation)
    recheck_position(position, observation, root["public"], arrays)
    if _public_root_seed(position).hex() != root["world"]:
        raise ValueError("The archived public determinization did not reproduce")
    allowed = {
        j
        for j, c in enumerate(position.candidates)
        if c.is_keep and not c.possibly_dies
    }
    frozen_candidates = [root["chosen_native"], *(r for _, r in ranked)]
    keys = [root["chosen_keys"], *(r["keys"] for _, r in ranked)]
    native_slots = []
    for native, given_keys in zip(frozen_candidates, keys, strict=True):
        (public_slot,) = native["public_slots"]
        (native_slot,) = native["native_slots"]
        action = position.candidates[public_slot]
        assert (
            public_slot in allowed
            and native["public_aliases_agree"]
            and not native["ambiguous"]
        )
        assert action.keys == lock_keys(given_keys)
        assert list(action.attack_bounds) == native["attack_bounds"]
        assert list(action.b2b_bounds) == native["bank_bounds"]
        physical = bot.placement_key(
            position.observation.pieces, (int(action.is_hold), *action.placement)
        )
        assert json.loads(json.dumps(physical)) == native["class_key"]
        native_slots.append((native_slot, physical))

    original = bot.searcher.search
    rounds = []
    captured = None

    def observe(*args, **kwargs):
        publish = kwargs["on_round"]

        def snapshot(result, done, eligibility):
            nonlocal captured
            publish(result, done)
            count = int(done[0])
            rounds.append(count)
            if count != target:
                return
            pi, visits, descriptors, dead, _ = result
            assert not dead[0] and captured is None
            captured = []
            for slot, physical in native_slots:
                assert (
                    bot.placement_key(position.observation.pieces, descriptors[0, slot])
                    == physical
                )
                captured.append(
                    dict(
                        eligible=bool(eligibility[0, slot]),
                        visits=int(visits[0, slot]),
                        probability=float(pi[0, slot]),
                    )
                )

        kwargs.update(on_round=snapshot, round_gate_masks=True)
        return original(*args, **kwargs)

    updates = SimpleQueue()
    with patch.object(bot.searcher, "search", observe):
        bot._search(position, sorted(allowed), perf_counter() + 10, updates)
    prior = winner = None
    while not updates.empty():
        _, candidate, simulations = updates.get()
        if not simulations:
            prior = candidate
        elif simulations == target:
            winner = candidate
    chosen_slots = root["chosen_native"]["public_slots"]
    reason = event["decision_reason"]
    if reason == "anytime_mcts":
        matches = winner in chosen_slots
    elif reason == "anytime_prior":
        matches = winner is None and prior in chosen_slots
    else:
        raise ValueError("Expected an ordinary published neural root")
    lower = [root["chosen_h24"] - risk >= MIN_DELTA for risk, _ in ranked]
    alternatives = []
    for i, (value, candidate) in enumerate(ranked):
        verdict = captured[i + 1] if captured is not None else None
        alternatives.append(
            [
                candidate["slot"],
                value,
                verdict["eligible"] if verdict is not None else None,
                verdict["visits"] if verdict is not None else None,
            ]
        )
    raw_gated = [
        i
        for i, is_lower in enumerate(lower)
        if is_lower and captured is not None and captured[i + 1]["eligible"]
    ]
    gated_visited = [i for i in raw_gated if captured[i + 1]["visits"] >= 1]
    qualifiers = gated_visited if matches and captured is not None else []
    audit = dict(
        seed=root["seed"],
        lock=root["lock"],
        split=root["split"],
        reason=reason,
        archived_simulations=target,
        rounds=rounds,
        replicated_choice=matches,
        exact_round=captured is not None,
        native_winner=winner,
        parent_prior=prior,
        chosen=captured[0] if captured is not None else None,
        alternatives=alternatives,
        raw_lower=int(sum(lower)),
        gated_lower=len(raw_gated),
        gated_visited_lower=len(gated_visited),
        qualifying=len(qualifiers),
    )
    qualification = None
    if qualifiers:
        i = qualifiers[0]
        value, option = ranked[i]
        qualification = {
            key: known
            for key, known in root.items()
            if key not in {"tensor_row", "alternatives"}
        }
        qualification.update(
            alternate_h24=value,
            alternate_keys=option["keys"],
            alternate_native=option,
            propagated_alternative_admission=True,
            archived_final_gate=dict(
                chosen=captured[0],
                alternative=captured[i + 1],
                risk_rank=i + 1,
                all_qualifiers=len(qualifiers),
            ),
        )
    return audit, qualification


def main():
    from chain_audit import shapes_and_kicks
    from qtris.survival.live_pc10 import open_live_pc10

    parser = ArgumentParser(description=__doc__)
    for key in (
        "source",
        "plan",
        "sample",
        "curves",
        "previous",
        "legacy_gate",
        "audit",
        "cohort",
    ):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.audit.exists() or args.cohort.exists():
        parser.error("Expected fresh audit and cohort files")
    source = read(args.source)
    plan, plan_sha, hashes, arrays, previous = load_plan(
        args.source, args.plan, args.sample, args.curves, args.previous
    )
    rankings, device = rank_scores(plan, arrays, hashes, previous)
    original_gate = read(args.legacy_gate)
    assert original_gate["cohort_sha256"] == fingerprint(args.previous)
    legacy = {(r["seed"], r["lock"]): r for r in original_gate["rows"]}
    prior = {(r["seed"], r["lock"]): r for r in previous["roots"]}
    games = {g["seed"]: g for g in source["selected"]}
    visited = []
    frozen = defaultdict(list)
    counts = defaultdict(Counter)
    rules = shapes_and_kicks()
    with open_live_pc10(
        CHECKPOINT, cap=source["cap"], planner="closed2649", single_packet_limit=4
    ) as player:
        bot = player.fallback
        assert (
            bot.search_pending_packets
            and bot.worlds == 1
            and bot.searcher.cfg.risk_gate
        )
        for i, (root, ranked) in enumerate(zip(plan["rows"], rankings, strict=True)):
            audit, choice = replay(
                player,
                games[root["seed"]],
                root,
                ranked,
                [a[i] for a in arrays],
                rules,
                source["cap"],
            )
            key = root["seed"], root["lock"]
            if key in legacy:
                expected = legacy.pop(key)
                assert audit["replicated_choice"] == expected["replicated_choice"]
                assert audit["chosen"] == expected["chosen"]
                reference_slot = prior[key]["alternate_native"]["slot"]
                alt = next(r for r in audit["alternatives"] if r[0] == reference_slot)
                assert alt[2:] == [
                    expected["alternate"]["eligible"],
                    expected["alternate"]["visits"],
                ]
            visited.append(audit)
            if choice:
                frozen[root["seed"]].append(choice)
            counts[root["split"]].update(
                roots=1,
                exact_round=int(audit["exact_round"]),
                matched_winner=int(audit["exact_round"] and audit["replicated_choice"]),
                classes=len(ranked),
                raw_lower_classes=audit["raw_lower"],
                raw_lower_roots=int(audit["raw_lower"] > 0),
                gate_lower_classes=audit["gated_lower"],
                gate_visited_lower_classes=audit["gated_visited_lower"],
                qualified_roots=int(choice is not None),
                qualified_classes=audit["qualifying"],
            )
            print(
                i + 1,
                root["seed"],
                root["lock"],
                audit["archived_simulations"],
                audit["exact_round"],
                audit["replicated_choice"],
                audit["qualifying"],
                flush=True,
            )
    assert not legacy
    roots = [
        min(
            matches,
            key=lambda r: ordered([c["lock"] for c in matches], f"root/{seed}").index(
                r["lock"]
            ),
        )
        for seed, matches in frozen.items()
    ]
    totals = sum(counts.values(), Counter())
    identities = dict(
        source_sha256=plan["source_sha256"],
        plan_sha256=plan_sha,
        sample_sha256=plan["tensor_sha256"],
        calibration_sha256=plan["chosen_curves_sha256"],
        previous_sha256=fingerprint(args.previous),
        legacy_gate_sha256=fingerprint(args.legacy_gate),
        split=plan["split"],
        device=device,
    )
    output(args.audit, dict(**identities, totals=totals, counts=counts, rows=visited))
    output(args.cohort, dict(**identities, totals=totals, counts=counts, roots=roots))
    print(json.dumps(dict(totals=totals, counts=counts, frozen=len(roots))), flush=True)


if __name__ == "__main__":
    main()
