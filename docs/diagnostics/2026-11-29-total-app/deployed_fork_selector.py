"""Freeze natural public fallback roots and rank executable alternative placements."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from hybrid_recovery_forks import COLUMNS, State, advance

from chain_audit import PIECES, landing, seed_draws, shapes_and_kicks
from high_stack_next_clear_audit import next_attacks
from retro_book import revealed
from visible_survival_audit import height, holes, place


DOMAIN = "qtris-deployed-fork-selector-v1"
CHECKPOINT = Path("checkpoints/survival_sold_pc18_distill_01")
BANDS = ((1, 96), (97, 161))
HORIZON = 32
ARM = "selected"


def digest(payload):
    return sha256(payload).hexdigest()


def save(path, value):
    with path.open("x") as out:
        json.dump(value, out, separators=(",", ":"))
        out.write("\n")


def sample(source, source_sha):
    if source["cap"] != 192 or source["arms"][ARM] != "sham":
        raise ValueError("Expected the selected arm of the sparse 192-lock panel")
    if [game["seed"] for game in source[ARM]] != source["seeds"]:
        raise ValueError("Panel games differ from registered seeds")
    seeds = []
    for game in source[ARM]:
        eligible = []
        trace = game["trajectory"]
        for lock in range(2, game["locks"] - HORIZON + 2):
            previous, actual = trace[lock - 2 : lock]
            bank = previous["effect"][0]
            sims = game["completed_simulations_by_decision"][lock - 1]
            if (
                actual["decision_reason"] == "anytime_mcts"
                and bank >= 4
                and any(previous["board"])
                and actual["pieces_before"][1]
                and actual["effect"][0] >= bank
                and not actual["effect"][4]
                and sims > 0
            ):
                eligible.append(lock)
        bands = [
            sorted(
                (lock for lock in eligible if low <= lock <= high),
                key=lambda lock: digest(f"{DOMAIN}/{game['seed']}/{lock}".encode()),
            )
            for low, high in BANDS
        ]
        seeds.append(dict(seed=game["seed"], eligible=len(eligible), bands=bands))
    return dict(
        source_sha256=source_sha, arm=ARM, horizon=HORIZON, domain=DOMAIN, seeds=seeds
    )


def classes(bot, position, archived_sims):
    import tensorflow as tf

    from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY
    from qtris.survival.controller import _action_order
    from qtris.survival.legacy_attention import attention_inputs
    from qtris.survival.public_mcts import placement_key, public_root
    from qtris.survival.public_mcts_anytime import _batch_root

    choice, reason = bot.select_fallback(position)
    if (
        choice is None
        or reason != "keep"
        or not position.coverage_complete
        or not position.features.known.all()
        or position.observation.pending
        or len(position.bag_remainders) != 1
        or len(position.candidates) > MCTS_CANDIDATE_CAPACITY
    ):
        return {}, 0
    searcher = bot.searcher
    pieces = position.observation.pieces

    def physical(public, descriptor):
        return placement_key(public, descriptor, bot.footprints)

    with tf.device(bot.device):
        searcher._fullb = 1
        logits, values, risks = searcher._net_eval(*attention_inputs(position))
        scores = logits[0]
        admitted = {}
        for index in sorted(
            range(len(position.candidates)),
            key=lambda i: (-float(scores[i]), _action_order(position.candidates[i])),
        ):
            action = position.candidates[index]
            if action.is_keep and not action.possibly_dies:
                key = physical(pieces, (int(action.is_hold), *action.placement))
                admitted.setdefault(key, index)
        if not admitted or not np.isfinite(scores[list(admitted.values())]).all():
            return {}, 0
        mapped = []
        root = public_root(position, bot.max_holes)
        evaluate = _batch_root(
            physical, pieces, admitted, mapped, scores, values, risks
        )
        original = searcher.cfg
        searcher.cfg = replace(original, num_simulations=archived_sims)
        try:
            result = searcher.search(
                [root], bot.return_scale, [0.0], root_evaluator=evaluate
            )[0]
        finally:
            searcher.cfg = original
    if result["dead"]:
        return {}, 0
    vectors = {}
    (slot_to_action,) = mapped
    for slot, index in slot_to_action.items():
        if not result["gate_mask"][slot] or result["break_mask"][slot]:
            continue
        descriptor = (
            int(position.candidates[index].is_hold),
            *position.candidates[index].placement,
        )
        key = physical(pieces, descriptor)
        candidate = dict(
            index=index,
            slot=int(slot),
            visits=int(result["counts"][slot]),
            prior_logit=float(scores[index]),
            model_risk_24=float(risks[0, index, -1]) if risks is not None else None,
            native_gate=True,
            native_bank_break=False,
        )
        previous = vectors.get(key)
        if previous is None or candidate["visits"] > previous["visits"]:
            vectors[key] = candidate
    return vectors, result["completed_simulations"]


def action_record(board, pieces, bank, combo, action, rules):
    from qtris.survival.game import serialize

    swap = action.is_hold
    piece = pieces[1] if swap else pieces[0]
    pose, cells = landing(board, piece, action.keys[int(swap) :], rules)
    after, effects = place(board, cells, pose[-1], bank, combo)
    held = pieces[0] if swap else pieces[1]
    if (
        pose != action.placement
        or tuple(map(int, action.pre_push_board @ COLUMNS)) != after
        or action.b2b_bounds != (effects[0], effects[0])
        or action.attack_bounds != (effects[3], effects[3])
        or effects[0] < bank
        or holes(after) > 50
        or action.possibly_dies
        or not action.is_keep
    ):
        raise ValueError("Independent first action disagrees with public coverage")
    return dict(
        keys=serialize(action.keys).tolist(),
        board=list(after),
        effect=[*effects, 0],
        hold=held,
        pieces_after_known=[pieces[2], held, *pieces[3:]],
        height=height(after),
        holes=holes(after),
    )


def physical_effect(action):
    return action["board"], action["hold"], action["effect"]


def choose(bot, engine, position, actual, sims, rules):
    from qtris.survival.controller import _action_order
    from qtris.survival.public_mcts import placement_key

    vectors, completed = classes(bot, position, sims)
    if not vectors:
        return None, dict(
            reason="no_complete_public_native_admission", completed_sims=completed
        )
    view = position.observation
    pieces = view.pieces
    board = tuple(map(int, position.features.board @ COLUMNS))
    bank, combo = int(view.b2b), int(view.combo)
    keys = tuple(k for k in actual["keys"] if k != 11)
    factual = next((a for a in position.candidates if a.keys == keys), None)
    if factual is None:
        return None, dict(reason="archived_keys_not_in_public_coverage")
    factual_key = placement_key(
        pieces, (int(factual.is_hold), *factual.placement), bot.footprints
    )
    factual_stats = vectors.get(factual_key)
    if factual_stats is None:
        return None, dict(
            reason="archived_class_fails_offline_native_gate", completed_sims=completed
        )
    actual_event = action_record(board, pieces, bank, combo, factual, rules)
    if (
        actual_event["board"] != actual["board"]
        or actual_event["effect"] != actual["effect"]
        or actual_event["pieces_after_known"] != actual["pieces_after"][:6]
    ):
        raise ValueError("Archived action disagrees with the reconstructed effect")
    actual_event["native"] = factual_stats
    ordered = sorted(
        vectors.values(),
        key=lambda v: (
            -v["visits"],
            -v["prior_logit"],
            _action_order(position.candidates[v["index"]]),
        ),
    )
    challengers = []
    for rank, stats in enumerate(ordered, 1):
        if stats == factual_stats or not stats["visits"]:
            continue
        action = position.candidates[stats["index"]]
        candidate = action_record(board, pieces, bank, combo, action, rules)
        if physical_effect(candidate) != physical_effect(actual_event):
            candidate["native"] = {**stats, "eligible_rank": rank}
            challengers.append(candidate)
            if len(challengers) == 3:
                break
    if not challengers:
        return None, dict(
            reason="no_distinct_visited_admitted_challenger", completed_sims=completed
        )
    examined = [actual_event, *challengers]
    for event, attack in zip(
        examined,
        next_attacks(
            engine,
            [(e["board"], e["hold"], e["effect"][:4], e["keys"]) for e in examined],
            (pieces[0], *pieces[2:]),
            pieces[1],
        ),
        strict=True,
    ):
        event["next_clear_attack"] = attack
    alternate = next(
        (
            e
            for e in challengers
            if e["effect"][2:4] != actual_event["effect"][2:4]
            or e["next_clear_attack"] != actual_event["next_clear_attack"]
        ),
        challengers[0],
    )
    return dict(
        public=dict(
            board=list(board),
            pieces=list(pieces),
            bank=bank,
            combo=combo,
            pending=0,
            remainder=position.bag_remainders[0],
        ),
        actions=dict(actual=actual_event, alternative=alternate),
    ), dict(
        completed_sims=completed,
        admitted_classes=len(vectors),
        visited_classes=sum(v["visits"] > 0 for v in vectors.values()),
        considered=[c["native"]["eligible_rank"] for c in challengers],
    )


def certify(game, event, known, raw, cursor, rules):
    branch = game.fork()
    source = branch.public()
    assert list(source["pieces"]) == known["pieces"]
    step = branch.play(np.asarray(event["keys"], dtype=np.int64))
    actual = [
        step.bank,
        int(step.observation["b2b_combo_garbage"][1]),
        step.lines,
        step.attack,
        int(step.died),
    ]
    pieces_after = step.observation["pieces"].tolist()
    if (
        actual != event["effect"]
        or pieces_after[:6] != event["pieces_after_known"]
        or ((branch._board != 0) @ COLUMNS).tolist() != event["board"]
    ):
        raise ValueError("Real key replay disagrees with the frozen physical action")
    state = State(
        cursor, tuple(known["board"]), known["pieces"][1], known["bank"], known["combo"]
    )
    advance(
        state,
        {**event, "pieces_before": known["pieces"], "pieces_after": pieces_after},
        raw,
        rules,
    )


def select(source, plan, checkpoint, device, limit):
    from distill_preview import checkpoint_fingerprint
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.public_mcts import PublicMCTSController
    from qtris.training.attack_risk import resolve_checkpoint
    from visible_survival_follow import restore

    from revealed_survival_audit import load_rollout

    concrete = resolve_checkpoint(checkpoint.resolve())
    checkpoint_hash = checkpoint_fingerprint(concrete)
    if checkpoint_hash != source["checkpoints"][str(CHECKPOINT)]:
        raise ValueError("Weights differ from the archived selected arm")
    bot = PublicMCTSController(checkpoint, 256, 16, device)
    bot.searcher.cfg.total_attack_credit = True
    bot.searcher.cfg.pc_prior_bonus = 0.0
    rules, engine = shapes_and_kicks(), load_rollout()
    roots, trials = [], []
    for group, episode in zip(plan["seeds"], source[ARM], strict=True):
        seed = group["seed"]
        trace = episode["trajectory"]
        raw = tuple(map(PIECES.index, seed_draws(seed, source["cap"] + 9)))
        cursors, cursor = [], 0
        for recorded in trace:
            cursors.append(cursor)
            cursor += 1 + int(
                recorded["keys"][0] == 1 and not recorded["pieces_before"][1]
            )
        for band_index, band in enumerate(group["bands"], 1):
            prior = next(
                (root["lock"] for root in roots if root["seed"] == seed), -HORIZON
            )
            eligible = [lock for lock in band if lock - prior >= HORIZON]
            for order, lock in enumerate(eligible[:limit], 1):
                bot.reset()
                game = MatchedEnv(seed, PressureLaw(), source["cap"])
                restore(bot, game, trace[: lock - 1], rules)
                pos = bot.collect(game.public())
                shown = (pos.observation.pieces[0], *pos.observation.pieces[2:])
                cursor = cursors[lock - 1]
                if shown != raw[cursor : cursor + 6] or pos.bag_remainders != (
                    revealed(0, raw[: cursor + 6]),
                ):
                    raise ValueError("Restored prefix disagrees with the public bag")
                sims = episode["completed_simulations_by_decision"][lock - 1]
                root, stats = choose(bot, engine, pos, trace[lock - 1], sims, rules)
                trial = dict(
                    seed=seed, lock=lock, band=band_index, order=order, **stats
                )
                trials.append(trial)
                if root is None:
                    continue
                for event in root["actions"].values():
                    certify(game, event, root["public"], raw, cursor, rules)
                roots.append(dict(seed=seed, lock=lock, archived_sims=sims, **root))
                break
            print(seed, band_index, trials[-1] if trials else None, flush=True)
    return dict(
        source_sha256=plan["source_sha256"],
        arm=ARM,
        profile=dict(
            checkpoint_sha256=checkpoint_hash,
            c_puct=bot.searcher.cfg.c_puct,
            gamma=bot.searcher.cfg.gamma,
            max_sims=256,
            leaves=16,
            device=device,
        ),
        horizon=HORIZON,
        roots=roots,
        trials=trials,
        excluded=dict(Counter(t["reason"] for t in trials if "reason" in t)),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="/CPU:0")
    parser.add_argument("--reserve", type=int, default=5)
    args = parser.parse_args()
    payload = args.source.read_bytes()
    source = json.loads(payload)
    plan = sample(source, digest(payload))
    receipt = args.source.with_name(args.source.stem + "_verified.json")
    if json.loads(receipt.read_bytes())["source_sha256"] != plan["source_sha256"]:
        raise ValueError("The selected source is missing its independent key audit")
    if args.candidates is None:
        if "tensorflow" in sys.modules:
            raise RuntimeError("Prescoring sampling imported TensorFlow")
        save(args.plan, plan)
        print(
            [
                (e["seed"], e["eligible"], [b[:2] for b in e["bands"]])
                for e in plan["seeds"]
            ]
        )
        return
    if args.reserve < 1 or json.loads(args.plan.read_bytes()) != plan:
        raise ValueError("Expected the frozen, prescoring input and a positive reserve")
    candidates = select(source, plan, args.checkpoint, args.device, args.reserve)
    candidates["plan_sha256"] = digest(args.plan.read_bytes())
    candidates["reserve"] = args.reserve
    save(args.candidates, candidates)


if __name__ == "__main__":
    main()
