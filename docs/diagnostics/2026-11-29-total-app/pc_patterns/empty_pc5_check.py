"""Audit exact PC5 recipe keys and look for warm entries in saved gameplay."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from random import Random

from chain_audit import audit, landing, payable, score, seed_draws, shapes_and_kicks
from empty_pc5 import Book, NAMES, ROW, rows, two_row_stocks


def placement(before, piece, keys, rules):
    descriptor, cells = landing(before, piece, keys, rules)
    placed = list(before)
    for y, x in cells:
        assert not placed[y] & (1 << x)
        placed[y] |= 1 << x
    residual = [row for row in placed if row != ROW]
    cleared = len(placed) - len(residual)
    return [0] * cleared + residual, cleared, descriptor[-1]


def recipe_audit(book):
    rules = shapes_and_kicks()
    counts = Counter()
    for recipes in book.patterns.values():
        for kind, holdable, clear_at, edges in recipes:
            before = rows(0)
            bank, combo, gross = 4, -1, 0
            for i, edge in enumerate(edges):
                assert 1 <= len(edge.keys) <= 15 and edge.keys[-1] == 10
                assert bool(holdable & (1 << i)) == (len(edge.keys) < 15)
                after, cleared, spin = placement(before, edge.piece, edge.keys, rules)
                assert after == rows(edge.after) and (cleared, spin) == (
                    edge.lines,
                    edge.spin,
                )
                (bank, combo, attack), _, difficult = score(
                    cleared, spin, not any(after), bank, combo
                )
                assert not cleared or difficult
                gross += attack
                before = after
            expected = {"PC2": (6, 1), "mini1+PC1": (7, 2), "T1+PC1": (9, 2)}[kind]
            assert not any(before) and (gross, bank - 4) == expected
            assert combo == int(clear_at == 4)
            counts[kind] += 1
    return dict(counts)


def public_chain(book, draw, hold, bank, raw):
    locks = 0
    credit = 0
    while len(raw) >= draw + 6:
        options = book.choices(raw[draw : draw + 6], hold, bank)
        if not options:
            break
        plan = options[0]
        locks += 5
        credit += plan.credit
        draw += plan.consumed
        hold, bank = plan.ending_hold, plan.bank
    return locks, credit


def audit_choice(plan, raw, hold, bank, combo, rules):
    before = rows(0)
    draw = attack = 0
    incoming = bank
    for edge, keys in zip(plan.edges, plan.moves, strict=True):
        active = raw[draw]
        swap = keys[0] == 1
        placed = active
        if swap:
            assert active != hold
            placed = hold or raw[draw + 1]
            draw += int(not hold)
            hold = active
        draw += 1
        assert edge.piece == placed
        after, cleared, spin = placement(before, placed, keys[int(swap) :], rules)
        assert after == rows(edge.after) and (cleared, spin) == (edge.lines, edge.spin)
        (bank, combo, gross), _, difficult = score(
            cleared, spin, not any(after), bank, combo
        )
        assert not cleared or difficult
        attack += gross
        before = after
    assert not any(before)
    assert (draw, hold, bank, combo, attack) == (
        plan.consumed,
        plan.ending_hold,
        plan.bank,
        plan.combo,
        plan.generated,
    )
    assert attack + payable(bank) - payable(incoming) == plan.credit


def audit_entry(seed, raw, steps, draw, hold, bank, combo):
    states = [-1, *(s["effect"][0] for s in steps)]
    attack = sum(s["effect"][3] for s in steps)
    productive = sum(
        s["effect"][3]
        for s, (before, after) in zip(steps, pairwise(states), strict=True)
        if after > before
    )
    credit = attack + payable(bank)
    audit(
        dict(
            seed=seed,
            raw="".join(NAMES[p] for p in raw),
            scoring={},
            gross_attack=attack,
            productive_app=productive / len(steps),
            completed_locks=len(steps),
            terminal_bank=bank,
            terminal_payable=payable(bank),
            total_credit=credit,
            total_app=credit / len(steps),
            segments=[
                dict(
                    lock=len(steps),
                    locks=len(steps),
                    incoming=dict(draw=0, hold=0, bank=-1, combo=-1),
                    outgoing=dict(draw=draw, hold=hold, bank=bank, combo=combo),
                    realized_attack=attack,
                    credit=credit,
                    payable_bank_growth=payable(bank),
                    steps=[
                        dict(
                            move=s["move"],
                            after=s["board"],
                            effect=s["effect"],
                            keys=s["keys"],
                        )
                        for s in steps
                    ],
                )
            ],
        )
    )


def scan(source, book):
    groups = json.loads(source.read_text())["arms"]
    if len(groups) != 1:
        raise ValueError("Select one arm per saved-file scan")
    counts, examples = Counter(), []
    rules = shapes_and_kicks()
    for game in next(iter(groups.values()))["games"]:
        raw = tuple(map(NAMES.index, seed_draws(game["seed"], game["locks"] + 27)))
        draw, board, bank, combo = 0, rows(0), -1, -1
        steps = game["trajectory"]
        for index, event in enumerate(steps):
            active, hold, *preview = event["pieces_before"]
            public = (active, *preview)
            assert public == raw[draw : draw + 6]
            if not any(board) and index + 5 <= len(steps):
                counts["empty_entries"] += 1
                counts["warm_entries"] += bank >= 4
                plans = book.choices(public, hold, bank)
                if plans:
                    if index:
                        audit_entry(
                            game["seed"], raw, steps[:index], draw, hold, bank, combo
                        )
                    for alternative in plans:
                        audit_choice(alternative, public, hold, bank, combo, rules)
                    plan = plans[0]
                    path_locks, path_credit = public_chain(book, draw, hold, bank, raw)
                    reference = steps[index : index + 5]
                    factual_rows = sum(e["effect"][2] for e in reference)
                    factual_attack = sum(e["effect"][3] for e in reference)
                    factual = (
                        factual_attack
                        + payable(reference[-1]["effect"][0])
                        - payable(bank)
                    )
                    counts["supported"] += 1
                    counts["warm_supported"] += bank >= 4
                    counts["different_hold_exits"] += len(plans) > 1
                    counts["supported_greedy_chain_of_two"] += path_locks >= 10
                    counts["won_2_per_row_margin"] += (
                        plan.credit - 4 > factual - 2 * factual_rows
                    )
                    examples.append(
                        dict(
                            seed=game["seed"],
                            first_lock=index + 1,
                            episode_draw=draw,
                            ordered_public="".join(NAMES[p] for p in public),
                            bank=bank,
                            combo=combo,
                            initial_hold=NAMES[hold],
                            ending_hold=NAMES[plan.ending_hold],
                            exits=[NAMES[p.ending_hold] for p in plans],
                            category=plan.category,
                            attack=plan.generated,
                            credit=plan.credit,
                            moves=plan.moves,
                            physical_boards=[e.after for e in plan.edges],
                            independent_hold_and_keys_verified=True,
                            independent_reset_prefix_locks=index,
                            factual_rows=factual_rows,
                            factual_attack=factual_attack,
                            factual_credit=factual,
                            causal_chain_locks=path_locks,
                            causal_chain_credit=path_credit,
                        )
                    )
            draw += event["draw_advance"]
            bank, combo = event["effect"][:2]
            board = event["board"]
    return dict(
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        counts=dict(counts),
        candidates=examples,
    )


def stratified(book, count):
    rng = Random(20261130)
    seeds = rng.sample(range(1, 2_147_483_646), count)
    counts = Counter()
    sample = {}
    rules = shapes_and_kicks()
    for seed in seeds:
        raw = tuple(map(NAMES.index, seed_draws(seed, 28)))
        for phase in range(7):
            for hold in range(8):
                entry = raw[phase : phase + 6]
                plans = book.choices(entry, hold, 4)
                counts["initialized_warm_contexts"] += 1
                if not plans:
                    continue
                counts["supported"] += 1
                counts["multiple_exits"] += len(plans) > 1
                first = plans[0]
                locks, credit = public_chain(book, phase, hold, 4, raw)
                counts[first.category] += 1
                counts[f"greedy_{locks}_locks"] += 1
                if (
                    first.category not in sample
                    or locks > sample[first.category]["chain_locks"]
                ):
                    audit_choice(first, entry, hold, 4, -1, rules)
                    sample[first.category] = dict(
                        seed=seed,
                        initial_draw=phase,
                        initial_hold=NAMES[hold],
                        initial_public="".join(NAMES[p] for p in entry),
                        first_moves=first.moves,
                        first_ending_hold=NAMES[first.ending_hold],
                        first_credit=first.credit,
                        chain_locks=locks,
                        chain_credit=credit,
                    )
    return dict(seeds=seeds, counts=counts, initialized_examples=sample)


def chaining_bound():
    pieces = set().union(*map(set, two_row_stocks()))
    bounds = {}
    for count in (10, 11):
        by_phase = []
        for phase in range(7):
            left = count
            current = 7 - phase
            maximum = 0
            while left:
                draws = min(left, current)
                maximum += min(len(pieces), draws)
                left -= draws
                current = 7
            by_phase.append(maximum)
        bounds[count] = by_phase
    return dict(
        alphabet="".join(sorted(pieces)),
        usable_draws_by_phase=bounds,
        occupied_hold_upper=max(bounds[10]) + 1,
        empty_hold_upper=max(max(by_phase) for by_phase in bounds.values()),
        required=10,
    )


def verify(source, examples, book):
    from qtris.survival.game import MatchedEnv, PressureLaw

    games = next(iter(json.loads(source.read_text())["arms"].values()))["games"]
    by_seed = {game["seed"]: game["trajectory"] for game in games}
    outputs = []
    for item in examples:
        seed, first = item["seed"], item["first_lock"]
        env = MatchedEnv(seed, PressureLaw(), first + 4)
        for step in by_seed[seed][: first - 1]:
            assert list(env.public()["pieces"]) == step["pieces_before"]
            played = env.play(step["keys"][: step["keys"].index(10) + 1])
            assert [
                played.bank,
                env._scorer._combo,
                played.lines,
                played.attack,
                played.died,
            ] == step["effect"]
        opening = env.public()
        assert not opening["board"].any()
        active, hold, *preview = map(int, opening["pieces"])
        bank, combo = map(int, opening["b2b_combo_garbage"][:2])
        assert bank == item["bank"] and combo == item["combo"]
        plan = book.choices((active, *preview), hold, bank)[0]
        assert plan.moves == item["moves"]
        for edge, keys in zip(plan.edges, plan.moves, strict=True):
            played = env.play(keys)
            expected, _, _ = score(
                edge.lines,
                edge.spin,
                not edge.after,
                bank,
                combo,
            )
            assert not played.died and not played.broke
            assert (played.bank, env._scorer._combo, played.attack) == expected
            assert played.lines == edge.lines
            assert [
                sum(int(c != 0) << x for x, c in enumerate(r)) for r in env._board
            ] == rows(edge.after)
            bank, combo = expected[:2]
        assert (
            not env._board.any() and int(env.public()["pieces"][1]) == plan.ending_hold
        )
        outputs.append(
            dict(seed=seed, locks=[first, first + 4], live_keys_verified=True)
        )
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("book", type=Path)
    p.add_argument("traces", type=Path, nargs="*")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--simulated-seeds", type=int, default=128)
    args = p.parse_args()
    book = Book.load(args.book)
    reports = {}
    for source in args.traces:
        report = scan(source, book)
        if args.verify:
            report["live_replay"] = verify(source, report["candidates"], book)
        reports[source.name] = report
    print(
        json.dumps(
            dict(
                independent_recipe_audit=recipe_audit(book),
                reports=reports,
                phase_stratified=stratified(book, args.simulated_seeds),
                consecutive_cycle_bound=chaining_bound(),
            )
        )
    )


if __name__ == "__main__":
    main()
