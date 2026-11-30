"""Check public pressure exposure and certify short horizons at matched rescue roots."""

import argparse
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import shapes_and_kicks
from pressure_preterminal_audit import Audit, HORIZON, consume, height, project
from public_pressure_verify import pressure_environment
from retro_reentry import load_rollout


@dataclass(frozen=True)
class PublicNode:
    board: tuple
    cursor: int
    hold: int
    bank: int
    combo: int
    packets: tuple


class BoundExpired(Exception):
    pass


def public_probability(audit, root, original, length, chance):
    preview = audit.visible(root)
    raw = (preview[0], *preview[2:])
    packets = tuple(n for n, _ in root.queue)
    initial = PublicNode(root.board, 0, root.held, root.bank, root.combo, packets)
    deadline = perf_counter() + 3.0
    law = (1 - chance, *((chance / 4,) * 4))
    processed = 0

    def visible(node):
        rest = raw[node.cursor :]
        return rest[0], node.hold, *rest[1:], *((1,) * (6 - len(rest)))

    @cache
    def from_move(node, action, depth):
        if perf_counter() >= deadline:
            raise BoundExpired
        outcomes, future = project(action, node.packets)
        if depth == 1:
            return sum(alive for _, alive in outcomes) / len(outcomes)
        advancing, next_held = consume(visible(node), action.keys)
        probability = 0.0
        for board, alive in outcomes:
            if not alive:
                continue
            for incoming, weight in enumerate(law):
                child = PublicNode(
                    board,
                    node.cursor + advancing,
                    next_held,
                    action.bank,
                    action.combo,
                    future + ((incoming,) if incoming else ()),
                )
                probability += weight * optimum(child, depth - 1)
        return probability / len(outcomes)

    @cache
    def optimum(node, depth):
        nonlocal processed
        processed += 1
        best = 0.0
        for action in audit.actions(node.board, visible(node), node.bank, node.combo):
            best = max(best, from_move(node, action, depth))
            if best >= 1 - 1e-12:
                return 1.0
        return best

    try:
        original_probability = from_move(initial, original, length)
        optimum_probability, best = 0.0, None
        preserving = spending = 0.0
        choices = audit.public_choices(
            root.board, preview, root.bank, root.combo, packets
        )
        for action in choices:
            score = from_move(initial, action, length)
            if action.bank >= root.bank:
                preserving = max(preserving, score)
            else:
                spending = max(spending, score)
            if score > optimum_probability + 1e-12:
                optimum_probability, best = score, action.keys
        return {
            "original_probability": original_probability,
            "best_probability": optimum_probability,
            "best_keys": best,
            "best_preserving_probability": preserving,
            "best_spending_probability": spending,
            "public_states": processed,
        }
    except BoundExpired:
        return {"limit": True, "public_states": processed}
    finally:
        optimum.cache_clear()
        from_move.cache_clear()


def extended_public(audit, root, original, length):
    observed = audit.visible(root)
    raw = (observed[0], *observed[2:])
    initial = PublicNode(
        root.board, 0, root.held, root.bank, root.combo, tuple(n for n, _ in root.queue)
    )
    tallies = {}

    def visible(node):
        rest = raw[node.cursor :]
        return (rest[0], node.hold, *rest[1:], *((1,) * (6 - len(rest))))

    def test(certify):
        deadline = perf_counter() + 2.0
        processed = 0

        @cache
        def move_result(node, action, depth):
            if perf_counter() >= deadline:
                raise BoundExpired
            outcomes, packets = project(action, node.packets)
            if depth == 1:
                return (
                    all(alive for _, alive in outcomes)
                    if certify
                    else any(alive for _, alive in outcomes)
                )
            advanced, held = consume(visible(node), action.keys)
            for board, alive in outcomes:
                if not alive:
                    if certify:
                        return False
                    continue
                for incoming in range(5):
                    future = packets + ((incoming,) if incoming else ())
                    child = PublicNode(
                        board,
                        node.cursor + advanced,
                        held,
                        action.bank,
                        action.combo,
                        future,
                    )
                    survived = has_path(child, depth - 1)
                    if survived != certify:
                        return not certify
            return certify

        @cache
        def has_path(node, depth):
            nonlocal processed
            processed += 1
            if perf_counter() >= deadline:
                raise BoundExpired
            choices = audit.actions(node.board, visible(node), node.bank, node.combo)
            return any(move_result(node, action, depth) for action in choices)

        try:
            if not certify:
                return {"possible": move_result(initial, original, length)}
            original_effect = outcome_identity(original, observed)
            for action in audit.public_choices(
                initial.board, observed, initial.bank, initial.combo, initial.packets
            ):
                if outcome_identity(action, observed) == original_effect:
                    continue
                if move_result(initial, action, length):
                    return {"keys": action.keys, "breaks": action.bank < root.bank}
            return {"keys": None}
        except BoundExpired:
            return {"limit": True}
        finally:
            tallies["robust" if certify else "factual"] = processed
            move_result.cache_clear()
            has_path.cache_clear()

    return {
        "length": length,
        "original": test(False),
        "alternative": test(True),
        "public_states": tallies,
    }


def outcome_identity(move, visible):
    return (
        move.board,
        move.bank,
        move.combo,
        move.lines,
        move.attack,
        consume(visible, move.keys),
    )


def exposure(audit):
    exposed = []
    for state, action in audit.factual[:-1]:
        packets = tuple(n for n, _ in state.queue)
        outcomes, _ = project(action, packets)
        deaths = sum(not alive for _, alive in outcomes)
        if not deaths:
            continue
        visible = audit.visible(state)
        candidates = audit.public_choices(
            state.board, visible, state.bank, state.combo, packets
        )
        safe = []
        for candidate in candidates:
            variants, _ = project(candidate, packets)
            if all(alive for _, alive in variants):
                safe.append(candidate)
        preserving = [move for move in safe if move.bank >= state.bank]
        exposed.append(
            {
                "lock": state.index + 1,
                "height": height(state.board),
                "packets": packets,
                "pieces": visible,
                "factual_keys": action.keys,
                "factual_fatal_holes": deaths,
                "possible_holes": len(outcomes),
                "safe_count": len(safe),
                "safe_preserving": len(preserving),
                "safe_example": safe[0].keys if safe else None,
                "safe_preserving_example": preserving[0].keys if preserving else None,
            }
        )
    return exposed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source", "first", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    source = a.source.read_bytes()
    original = json.loads(source)
    prior = json.loads(a.first.read_bytes())
    if prior["source_sha256"] != sha256(source).hexdigest():
        raise ValueError("Matched rescue findings refer to a different pressure panel")
    engine = type(load_rollout())(max_holes=None)
    rules, environment = shapes_and_kicks(), pressure_environment()
    results = []
    fatal = [g for g in original["episodes"] if g["own_death"]]
    for game, findings in zip(fatal, prior["games"], strict=True):
        if game["seed"] != findings["seed"]:
            raise ValueError("Preterminal roots differ from the fatal game")
        audit = Audit(
            engine,
            rules,
            environment,
            game,
            original["cap"],
            original["pressure"]["chance"],
        )
        risks = exposure(audit)
        matched = [
            r for r in findings["last_preterminal_roots"] if r["matched_avoidable"]
        ]
        alternatives = []
        for row in matched:
            index = row["lock"] - 1
            state, original_first = audit.factual[index]
            horizon = audit.factual[-1][0].index - index + 1
            if horizon > 6 or horizon == 6 and not state.held:
                alternatives.append(
                    {
                        "lock": row["lock"],
                        "public_search": "horizon_exceeds_original_preview",
                    }
                )
                continue
            certificate = extended_public(audit, state, original_first, horizon)
            probabilities = public_probability(
                audit, state, original_first, horizon, original["pressure"]["chance"]
            )
            entry = {
                "lock": row["lock"],
                "certificate": certificate,
                "public_probabilities": probabilities,
            }
            strong = certificate["original"].get("possible") is False and certificate[
                "alternative"
            ].get("keys")
            if strong:
                entry["public_guard_comparison"] = {
                    "alternate": audit.play(state, [strong], HORIZON, True),
                    "factual": audit.play(state, [original_first.keys], HORIZON, True),
                }
            elif certificate["original"].get("possible") is False and probabilities.get(
                "best_keys"
            ):
                entry["public_probability_comparison"] = {
                    "alternate": audit.play(
                        state, [probabilities["best_keys"]], HORIZON, True
                    ),
                    "factual": audit.play(state, [original_first.keys], HORIZON, True),
                }
            else:
                early = row["unrestricted"]["keys"][0]
                entry["hindsight_first_comparison"] = {
                    "alternate": audit.play(state, [early], HORIZON, True),
                    "factual": audit.play(state, [original_first.keys], HORIZON, True),
                }
            alternatives.append(entry)
        results.append(
            {
                "seed": audit.seed,
                "exposed_moves": risks,
                "matched_rescue_roots": alternatives,
            }
        )
        audit.actions.cache_clear()
        print(
            audit.seed,
            "exposure",
            len(risks),
            "avoidable",
            sum(bool(r["safe_count"]) for r in risks),
            [(r["lock"], r["certificate"]) for r in alternatives],
            flush=True,
        )
    if "tensorflow" in sys.modules:
        raise RuntimeError("Pressure replay imported TensorFlow")
    output = {
        "source_sha256": prior["source_sha256"],
        "first_report_sha256": sha256(a.first.read_bytes()).hexdigest(),
        "games": results,
    }
    with a.out.open("x") as f:
        json.dump(output, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
