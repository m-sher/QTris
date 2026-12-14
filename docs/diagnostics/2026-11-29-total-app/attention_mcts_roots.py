"""Compare attention and gated MCTS at the public roots of a verified death."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from distilled_death_rescue import COLS, canonical, hash_file


ROOT_LOCKS = (140, 144, 145)
SOURCE = Path(__file__).with_name("distilled_seed1598700229_death.json")
PROOFS = tuple(
    Path(__file__).with_name(name)
    for name in ("distilled_death_rescue01.json", "distilled_death_rescue_late01.json")
)


def data(path):
    return json.loads(path.read_bytes())


def historical_targets(paths, seed, digest):
    targets = dict.fromkeys(ROOT_LOCKS)
    for path in paths:
        proof = data(path)
        if proof["seed"] != seed or proof["source_sha256"] != digest:
            raise ValueError("Rescue proof belongs to a different trace")
        winner = proof["winner"]
        if winner and winner["root_lock"] in targets:
            targets[winner["root_lock"]] = dict(
                kind="witnessed 192-lock rescue",
                keys=tuple(winner["first_keys"]),
                last_lock=winner["result"]["locks"],
                proof=path.name,
            )
        if any(case["lock"] == 145 for case in proof["cases"]):
            longest = max(
                (
                    trial
                    for case in proof["cases"]
                    if case["lock"] == 145
                    for trial in case["trials"]
                    if not trial["breaks"]
                ),
                key=lambda trial: trial["locks"],
                default=None,
            )
            if longest and (
                targets[145] is None or longest["locks"] > targets[145]["last_lock"]
            ):
                targets[145] = dict(
                    kind="longest preserving alternative; no 192-lock rescue at this root",
                    keys=tuple(longest["keys"]),
                    last_lock=longest["locks"],
                    proof=path.name,
                )
    if any(target is None for target in targets.values()):
        raise ValueError("Missing a historical target at a requested root")
    return targets


def snapshots(player, source, locks=ROOT_LOCKS):
    player.reset()
    board = np.zeros(40, dtype=np.int64)
    bank = combo = -1
    next_pieces = None
    for number, step in enumerate(source["trajectory"][: max(locks)], 1):
        pieces = step["pieces_before"]
        if next_pieces is not None and pieces != next_pieces:
            raise ValueError(f"Public history is discontinuous at {number}")
        visible = ((board[-24:, None] & COLS) != 0).astype(np.float32)
        observation = dict(
            board=visible[..., None],
            pieces=np.asarray(pieces, dtype=np.int64),
            b2b_combo_garbage=np.asarray([bank, combo, 0], dtype=np.int64),
        )
        p = player.collect(observation)
        if not p.coverage_complete or not np.array_equal(
            (p.features.board * COLS).sum(axis=1), board
        ):
            raise ValueError(
                f"Public history did not reconstruct the exact board at {number}"
            )
        actual_keys = canonical(step["keys"])
        actual = next((c for c in p.candidates if c.keys == actual_keys), None)
        if actual is None:
            raise ValueError(
                f"Archived key path missing from the exact set at {number}"
            )
        if number in locks:
            yield number, player.fork(), observation, actual_keys, p
        player.commit(p, actual)
        board = np.asarray(step["board"], dtype=np.int64)
        bank, combo, lines, attack, died = step["effect"]
        if not np.array_equal((actual.pre_push_board * COLS).sum(axis=1), board) or (
            bank,
            combo,
            attack,
            lines,
            died,
        ) != (
            actual.b2b_bounds[0],
            actual.after.scalars[1],
            actual.attack_bounds[0],
            actual.after.scalars[5],
            int(actual.certainly_dies),
        ):
            raise ValueError(f"Past committed board or scoring differed at {number}")
        next_pieces = step["pieces_after"]


def native_actions(position, searched, footprints, selected):
    from qtris.survival.public_mcts import placement_key

    if searched["dead"]:
        return [], {}
    pieces = position.observation.pieces
    local = {}
    for candidate in position.candidates:
        if candidate.is_keep and not candidate.possibly_dies:
            descriptor = candidate.is_hold, *candidate.placement
            local.setdefault(placement_key(pieces, descriptor, footprints), candidate)
    present = {}
    order = sorted(
        np.flatnonzero(searched["cand_mask"]),
        key=lambda i: (
            i != searched["slot"],
            -searched["counts"][i],
            -searched["pi"][i],
            i,
        ),
    )
    mapped, seen = [], set()
    for slot in order:
        descriptor = tuple(map(int, searched["descriptors"][slot]))
        key = placement_key(pieces, descriptor, footprints)
        matched = local.get(key)
        present.setdefault(key, []).append(slot)
        if matched is not None and searched["gate_mask"][slot] and key not in seen:
            mapped.append((matched, slot))
            seen.add(key)
    if (mapped[0][0].keys if mapped else None) != (selected.keys if selected else None):
        raise ValueError(
            "Diagnostic live rank does not reproduce the deployed selection"
        )
    return mapped, present


def native_slot(searched, slot):
    risk = searched.get("risk_prediction")
    return dict(
        slot=int(slot),
        descriptor=searched["descriptors"][slot].tolist(),
        visits=int(searched["counts"][slot]),
        gated_root_policy=float(searched["pi"][slot]),
        native_gate=bool(searched["gate_mask"][slot]),
        native_bank_break=bool(searched["break_mask"][slot]),
        model_risk_24=float(risk[slot, -1]) if risk is not None else None,
    )


def target_stats(searched, mapped, present, candidate, footprints, position):
    from qtris.survival.public_mcts import placement_key

    pieces = position.observation.pieces
    descriptor = candidate.is_hold, *candidate.placement
    key = placement_key(pieces, descriptor, footprints)
    matches = present.get(key, ())
    rank = next(
        (
            i
            for i, (other, _) in enumerate(mapped, 1)
            if placement_key(pieces, (other.is_hold, *other.placement), footprints)
            == key
        ),
        None,
    )
    return dict(
        gated_executable_rank=rank,
        native_aliases=[native_slot(searched, slot) for slot in matches],
    )


def trial(searcher, scale, player, before, device, targets, footprints):
    import tensorflow as tf
    from qtris.survival.public_mcts import public_root, rank_matches
    from qtris.survival.game import serialize

    began = perf_counter()
    p = player.collect(before)
    fallback, reason = player.select_fallback(p)
    if reason not in {"inactive", "keep"} or not p.coverage_complete:
        raise ValueError("Expected an ordinary preserve decision for MCTS")
    sampled = public_root(p, player.max_holes)
    with tf.device(device):
        searched = searcher.search([sampled], scale, [0.0], include_descriptors=True)[0]
    actual = rank_matches(p, searched, footprints)
    action = actual or fallback
    keys = serialize(action.keys)
    elapsed = (perf_counter() - began) * 1000
    identity = sha256(
        bytes(piece.value for piece in sampled._next_bag)
        + sampled._tetrio_rng._t.to_bytes(4, "little")
    ).hexdigest()
    mapped, present = native_actions(p, searched, footprints, actual)
    if not searched["dead"] and (
        tuple(searched["pieces"]) != p.observation.pieces
        or not np.array_equal(searched["board"][..., 0], p.observation.board)
        or tuple(searched["bcg"]) != (p.observation.b2b, p.observation.combo, 0)
    ):
        raise ValueError("Native root differs from the public attention observation")
    return dict(
        selected=canonical(keys),
        public_hypothesis_sha256=identity,
        matched_search=actual is not None,
        keys_ready_ms=elapsed,
        deadline_pass=elapsed <= 100,
        nominal_simulations=searcher.cfg.num_simulations,
        completed_simulations=searched.get("completed_simulations"),
        visits=searched.get("visits"),
        depth=searched.get("max_depth"),
        root_network_value=searched.get("value"),
        root_search_value=searched.get("v_search"),
        native_selected=None
        if searched["dead"]
        else native_slot(searched, searched["slot"]),
        native_chosen_admission_risk_24=searched.get("risk_chosen"),
        native_best_keep_admission_risk_24=searched.get("risk_best_keep"),
        mapped_preserving_slots=len(mapped),
        key_targets={
            name: target_stats(searched, mapped, present, candidate, footprints, p)
            for name, candidate in targets.items()
        },
        stats=searcher.last_stats.copy(),
    )


def analyze(source, targets, device):
    import tensorflow as tf
    from qtris.survival.public_mcts import PublicMCTSController
    from qtris.search.placement_mcts import PlacementMCTS
    from qtris.survival.legacy_attention import (
        LegacyAttentionController,
        attention_inputs,
    )

    launcher = PublicMCTSController(source["checkpoint"], 16, 8, device)
    tiny = launcher.searcher
    searches = (tiny, PlacementMCTS(tiny.net, replace(tiny.cfg, num_simulations=256)))
    player = LegacyAttentionController()
    rows = []
    for number, prefix, observation, factual_keys, position in snapshots(
        player, source
    ):
        with tf.device(device):
            priors, _ = tiny.net.policy_value(
                tuple(map(tf.convert_to_tensor, attention_inputs(position)))
            )
        logits = priors.numpy()[0]
        choices = {
            c.keys: i
            for i, c in enumerate(position.candidates)
            if c.is_keep and not c.possibly_dies
        }
        ranked = sorted(
            choices,
            key=lambda k: prefix._ranking_order(
                position.candidates[choices[k]], logits[choices[k]], True
            ),
        )
        requested = dict(factual=factual_keys, historical=targets[number]["keys"])
        if any(k not in choices for k in requested.values()):
            raise ValueError(
                f"A historical target is outside the current exact preserving gate at {number}"
            )
        candidates = {
            name: position.candidates[choices[k]] for name, k in requested.items()
        }
        rows.append(
            dict(
                lock=number,
                pieces=position.observation.pieces,
                bank=position.observation.b2b,
                combo=position.observation.combo,
                public_bag_remainders=position.bag_remainders,
                root_board=(position.features.board * COLS).sum(axis=1).tolist(),
                preserving_actions=len(ranked),
                attention_selected=ranked[0],
                attention_matches_factual=ranked[0] == factual_keys,
                historical_target=targets[number],
                attention_targets={
                    name: dict(
                        keys=k,
                        prior_rank=ranked.index(k) + 1,
                        prior_logit=float(logits[choices[k]]),
                    )
                    for name, k in requested.items()
                },
                mcts={
                    str(s.cfg.num_simulations): trial(
                        s,
                        launcher.return_scale,
                        prefix,
                        observation,
                        device,
                        candidates,
                        launcher.footprints,
                    )
                    for s in searches
                },
            )
        )
        print(
            number,
            rows[-1]["attention_targets"],
            {s: r["selected"] for s, r in rows[-1]["mcts"].items()},
            flush=True,
        )
    if any(
        len({s["public_hypothesis_sha256"] for s in r["mcts"].values()}) != 1
        for r in rows
    ):
        raise ValueError("Search budgets received different public determinizations")
    return dict(
        device=device,
        config=asdict(tiny.cfg),
        larger_nominal_simulations=256,
        roots=rows,
        tensorflow_version=tf.__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a fresh output")
    if args.device == "CPU":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    source = data(args.source)
    fingerprint = hash_file(args.source)
    targets = historical_targets(PROOFS, source["seed"], fingerprint)
    report = analyze(source, targets, f"/{args.device}:0")
    with args.output.open("x") as handle:
        json.dump(
            dict(
                seed=source["seed"],
                checkpoint=source["checkpoint"],
                source_sha256=fingerprint,
                **report,
            ),
            handle,
            indent=2,
            allow_nan=False,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
