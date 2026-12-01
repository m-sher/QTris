"""Freeze pressure roots with a lower-risk distinct legal preserving option."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from pressure_risk_calibration import FIELDS, fingerprint, head_batches, ledger
from pressure_risk_sample import (
    COLS,
    NEURAL,
    BlockTensorFlow,
    core,
    landing,
    public_helpers,
    replay_positions,
    shapes_and_kicks,
)


DOMAIN = b"qtris-pressure-risk-alternatives-v1"
CHOSEN_FLOOR = 0.20
MIN_DELTA = 0.05


def ordered(values, purpose):
    return sorted(
        values,
        key=lambda value: sha256(DOMAIN + f"/{purpose}/{value}".encode()).digest(),
    )


def physical(pieces, desc, rules):
    swap, rotation, col, row, spin = desc
    active, held, preview = pieces[:3]
    kind = (held or preview) if swap else active
    shape = rules[0][kind][rotation]
    y0, x0 = min(y for y, _ in shape), min(x for _, x in shape)
    return (
        int(swap),
        col,
        row + y0,
        tuple(sorted((y - y0, x - x0) for y, x in shape)),
        spin,
    )


def native_engine():
    from qtris.search.cmcts import CMCTS

    world = core().__init__.__globals__
    package = ModuleType("TetrisEnv")
    package.__file__ = world["__file__"]
    with patch.dict(sys.modules, {package.__name__: package}):
        engine = CMCTS(
            1,
            garbage_push_delay=1,
            num_simulations=0,
            leaves_per_round=16,
            gamma=0.97,
            risk_gate=True,
            total_attack_credit=True,
        )
    return engine, world["PieceType"]


def native_classes(engine, piece_type, position, rules):
    view = position.observation
    digest = sha256(b"qtris-public-mcts-determinization-v1")
    for event in position.history:
        digest.update(np.asarray(event, dtype="<f4").tobytes())
    digest.update(bytes(position.bag_remainders))
    seed = digest.digest()
    rng = Random(seed)
    remainder = rng.choice(position.bag_remainders)
    hidden = [piece_type(i) for i in range(1, 8) if remainder & (1 << (i - 1))]
    rng.shuffle(hidden)
    hole_rng = Random(sha256(b"qtris-public-packet-holes-v1" + seed).digest())
    active, hold, *preview = map(piece_type, view.pieces)
    root = SimpleNamespace(
        _board=position.features.board,
        _active_piece=SimpleNamespace(piece_type=active),
        _hold_piece=hold,
        _queue=preview,
        _next_bag=hidden,
        _garbage_queue=[
            (n, hole_rng.randrange(10), 1) for n in position.pending_packets or ()
        ],
        _tetrio_rng=SimpleNamespace(_t=rng.randrange(1, 2_147_483_647)),
        _scorer=SimpleNamespace(_b2b=view.b2b, _combo=view.combo),
    )
    engine.set_root(0, root)
    n, ready = engine.collect_roots()
    aliases = defaultdict(list)
    if n:
        _, _, descriptors, _, _ = engine.result()
        mask = ready[4][0]
        for slot in np.flatnonzero(mask):
            desc = tuple(map(int, descriptors[0, slot]))
            aliases[physical(view.pieces, desc, rules)].append((int(slot), desc))
    return seed.hex(), aliases


def outcome(candidate):
    return (
        tuple(map(int, candidate.pre_push_board @ COLS)),
        int(candidate.after.pieces[1]),
        int(candidate.after.scalars[1]),
        candidate.attack_bounds,
        candidate.b2b_bounds,
    )


def packed(keys):
    return list(keys) + [11] * (15 - len(keys))


def usable(position, chosen, engine, piece_type, rules):
    world, native = native_classes(engine, piece_type, position, rules)
    board = tuple(map(int, position.features.board @ COLS))
    pieces = position.observation.pieces
    class_slots, identities, native_info = defaultdict(list), {}, {}
    for slot, action in enumerate(position.candidates):
        desc = int(action.is_hold), *action.placement
        key = physical(pieces, desc, rules)
        identities[slot] = key
        class_slots[key].append(slot)
    for slot, action in enumerate(position.candidates):
        if not action.is_keep or action.possibly_dies:
            continue
        key = identities[slot]
        hits = native[key]
        if not hits:
            continue
        desc = int(action.is_hold), *action.placement
        kind = (pieces[1] or pieces[2]) if action.is_hold else pieces[0]
        pose, _ = landing(board, kind, action.keys[int(action.is_hold) :], rules)
        assert pose == action.placement
        safe_aliases = all(
            position.candidates[i].is_keep
            and not position.candidates[i].possibly_dies
            and outcome(position.candidates[i]) == outcome(action)
            for i in class_slots[key]
        )
        if not safe_aliases:
            continue
        native_info[slot] = dict(
            class_key=key,
            public_slots=class_slots[key],
            native_slots=[i for i, _ in hits],
            exact_native_slots=[i for i, d in hits if d == desc],
            ambiguous=len(class_slots[key]) > 1 or len(hits) > 1,
            public_aliases_agree=True,
            attack_bounds=action.attack_bounds,
            bank_bounds=action.b2b_bounds,
            public_immediate_death_upper=0,
        )
    if chosen not in native_info:
        return None, (), world
    alternatives = {}
    actual = outcome(position.candidates[chosen])
    for slot in native_info:
        candidate = position.candidates[slot]
        state = outcome(candidate)
        if state == actual:
            continue
        prior = alternatives.get(state)
        if prior is None or (len(candidate.keys), candidate.keys) < (
            len(position.candidates[prior].keys),
            position.candidates[prior].keys,
        ):
            alternatives[state] = slot
    return (
        native_info[chosen],
        [(slot, native_info[slot]) for slot in sorted(alternatives.values())],
        world,
    )


def load_scores(sample, curves):
    meta = ledger(sample)
    with np.load(curves, allow_pickle=False) as archive:
        if (
            str(archive["tensor_sha256"]) != meta["tensor_sha256"]
            or str(archive["ledger_sha256"]) != fingerprint(sample.with_suffix(".json"))
            or json.loads(str(archive["selected_sha256"]))
            != meta["checkpoint_hashes"]["selected"]
        ):
            raise ValueError(
                "Chosen forecasts differ from the frozen selected-head sample"
            )
        selected = archive["curves"][:, -1]
    return meta, selected


def prepare(source_path, sample, curves, output):
    meta, risks = load_scores(sample, curves)
    if fingerprint(source_path) != meta["source_sha256"]:
        raise ValueError("Archive differs from the frozen pressure sample")
    source = json.loads(source_path.read_bytes())
    sys.meta_path.insert(0, BlockTensorFlow())
    controller, attention_inputs = public_helpers()
    engine, piece_type = native_engine()
    rules = shapes_and_kicks()
    indices = {
        (row["seed"], row["lock"]): (i, row["slot"])
        for i, row in enumerate(meta["rows"])
        if row["arm"] == "selected"
    }
    seeds = ordered(source["seeds"], "split")
    split = dict(
        discovery=seeds[: len(seeds) // 2], confirmation=seeds[len(seeds) // 2 :]
    )
    rows, counts = [], Counter()
    policy = controller(single_packet_limit=4)
    with np.load(sample, allow_pickle=False) as archive:
        arrays = tuple(archive[name] for name in FIELDS)
    try:
        for game in source["selected"]:
            seed = game["seed"]
            group = next(name for name, entries in split.items() if seed in entries)
            for lock, event, position, slot, _ in replay_positions(
                game, controller, rules
            ):
                counts["selected_executed"] += 1
                if event["decision_reason"] not in NEURAL:
                    continue
                counts["ordinary"] += 1
                index, frozen_slot = indices[seed, lock]
                assert slot == frozen_slot
                if risks[index] < CHOSEN_FLOOR:
                    continue
                counts["ordinary_at_least_point2"] += 1
                budget = source["cap"] - lock + 1
                if position.observation.b2b < 0 or budget < 32:
                    counts["inactive_bank_or_scheduled_horizon"] += 1
                    continue
                assert all(
                    np.array_equal(a[index], x[0])
                    for a, x in zip(arrays, attention_inputs(position), strict=True)
                )
                _, reason = policy.select_fallback(position)
                if reason != "keep":
                    counts["public_gate_missing"] += 1
                    continue
                chosen_native, alternatives, world = usable(
                    position, slot, engine, piece_type, rules
                )
                if chosen_native is None:
                    counts["chosen_missing_safe_native_class"] += 1
                    continue
                if not alternatives:
                    counts["no_distinct_safe_native_alternative"] += 1
                    continue
                counts["matched_admission_roots"] += 1
                view = position.observation
                candidates = []
                for idx, native in alternatives:
                    action = position.candidates[idx]
                    candidates.append(
                        dict(slot=idx, keys=packed(action.keys), **native)
                    )
                rows.append(
                    dict(
                        seed=seed,
                        lock=lock,
                        source_arm="selected",
                        split=group,
                        tensor_row=index,
                        horizon=48 if budget >= 48 else 32,
                        chosen_slot=slot,
                        chosen_keys=event["keys"],
                        chosen_h24=float(risks[index]),
                        chosen_native=chosen_native,
                        alternatives=candidates,
                        world=world,
                        archived_simulations=game["completed_simulations_by_decision"][
                            lock - 1
                        ],
                        public=dict(
                            board=(position.features.board @ COLS).tolist(),
                            pieces=view.pieces,
                            bank=view.b2b,
                            combo=view.combo,
                            pending=view.pending,
                            packets=position.pending_packets or (),
                            bag_remainders=position.bag_remainders,
                        ),
                    )
                )
    finally:
        engine.destroy()
    with output.open("x") as stream:
        json.dump(
            dict(
                source_sha256=meta["source_sha256"],
                tensor_sha256=meta["tensor_sha256"],
                chosen_curves_sha256=fingerprint(curves),
                split=split,
                counts=counts,
                rows=rows,
            ),
            stream,
            separators=(",", ":"),
        )
        stream.write("\n")


def compare(input_plan, sample, output):
    meta = ledger(sample)
    plan = json.loads(input_plan.read_bytes())
    if plan["tensor_sha256"] != meta["tensor_sha256"]:
        raise ValueError("Plan differs from the frozen pressure sample")
    rows = plan["rows"]
    indices = [r["tensor_row"] for r in rows]
    with np.load(sample, allow_pickle=False) as archive:
        arrays = tuple(archive[name][indices] for name in FIELDS)
    selected = defaultdict(list)
    checked = []
    for start, curves, device in head_batches(
        arrays, meta["checkpoint_hashes"]["selected"]
    ):
        for position, values in enumerate(curves[:, :, -1], start):
            root = rows[position]
            base = float(values[root["chosen_slot"]])
            if not np.isclose(base, root["chosen_h24"], atol=1e-5, rtol=0):
                raise ValueError("Original chosen risk failed to reproduce")
            options = [(float(values[a["slot"]]), a) for a in root["alternatives"]]
            if any(not 0 <= p <= 1 for p, _ in options):
                raise ValueError("An alternate slot has invalid risk")
            low, alt = min(
                options,
                key=lambda item: (item[0], len(item[1]["keys"]), item[1]["keys"]),
            )
            qualified = root["chosen_h24"] - low >= MIN_DELTA
            checked.append(
                dict(
                    seed=root["seed"],
                    lock=root["lock"],
                    lower_h24=low,
                    qualified=qualified,
                )
            )
            if qualified:
                item = {
                    key: value
                    for key, value in root.items()
                    if key not in {"alternatives", "tensor_row"}
                }
                item.update(
                    alternate_h24=low,
                    alternate_keys=alt["keys"],
                    alternate_native=alt,
                    propagated_alternative_admission=None,
                )
                selected[root["seed"]].append(item)
    roots = []
    for seed, candidates in selected.items():
        locks = ordered([r["lock"] for r in candidates], f"root/{seed}")
        roots.append(next(root for root in candidates if root["lock"] == locks[0]))
    with output.open("x") as stream:
        json.dump(
            dict(
                source_sha256=plan["source_sha256"],
                sample_sha256=plan["tensor_sha256"],
                plan_sha256=fingerprint(input_plan),
                device=device,
                split=plan["split"],
                counts=plan["counts"],
                checked=checked,
                roots=roots,
            ),
            stream,
            indent=2,
        )
        stream.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name, fields in (
        ("prepare", ("source", "sample", "curves", "output")),
        ("score", ("plan", "sample", "output")),
    ):
        subparser = commands.add_parser(name)
        for field in fields:
            subparser.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a fresh output path")
    if args.mode == "prepare":
        prepare(args.source, args.sample, args.curves, args.output)
    else:
        compare(args.plan, args.sample, args.output)


if __name__ == "__main__":
    main()
