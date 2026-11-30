"""Test vertical-I edge wells on mature nonempty public fallback positions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from chain_audit import FULL, landing, payable, score, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import digest, lock_keys, public_roots, volume
from retro_reentry import load_rollout


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from surface_margin import PathState, expand, extend


HORIZON = 6


def edge_well(board):
    wells = []
    for col in (0, 9):
        bit = 1 << col
        floor = next((i for i, row in enumerate(board) if int(row) & bit), len(board))
        if floor < 4:
            continue
        ready = 0
        for row in reversed(board[:floor]):
            if row != FULL ^ bit:
                break
            ready += 1
        gaps = sum(9 - int(row).bit_count() for row in board[floor - 4 : floor])
        wells.append((ready >= 4, -gaps, ready, col))
    return max(wells, default=(False, -36, 0, -1))


def plan_key(path, start_bank):
    credit = path.attack + payable(path.bank) - payable(start_bank)
    return credit - 3 * path.spent, credit, *(-n for n in path.quality)


def best_terminals(paths, lane, bank):
    result = {}
    for path in paths:
        if path.lane != lane:
            continue
        group = path.spent, path.hold
        if group not in result or plan_key(path, bank) > plan_key(result[group], bank):
            result[group] = path
    return result


def describe(path, bank):
    return dict(
        rows=path.spent,
        generated=path.attack,
        payable=payable(path.bank) - payable(bank),
        margin=plan_key(path, bank)[0],
        quality=path.quality,
        hold=path.hold,
        end_well=edge_well(path.board),
        keys=[step.keys for step in path.path],
        quads=sum(step.effects[2] == 4 for step in path.path),
    )


def scoring_mix(before, event, bank, rules):
    after_bank, _, lines, attack, _ = event["effect"]
    keys = lock_keys(event["keys"])
    active, hold, *_ = event["pieces_before"]
    swapped = keys[0] == 1
    played = hold if swapped else active
    counts = Counter(
        generated=attack,
        payable=after_bank - bank,
        lines=lines,
        t_placements=int(played == 6),
    )
    if lines:
        move, _ = landing(before, played, keys[int(swapped) :], rules)
        spin = move[-1]
        pc = not any(event["board"])
        baseline = score(lines, spin, pc, bank, -1)[0][2]
        counts.update(
            combo_uplift=attack - baseline,
            pc=int(pc),
            non_pc_full_t=int(not pc and spin == 2),
            non_t_spin_double=int(not pc and played != 6 and spin and lines == 2),
            non_pc_quad=int(not pc and lines == 4),
        )
    return counts


def verify(env_class, rules, game, number, root, path, stream):
    env = env_class(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=game["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    obs = env._reset().observation
    for row in game["trajectory"][:number]:
        obs = env._step(np.asarray(row["keys"], dtype=np.int64)).observation
    masks = 1 << np.arange(10)
    board = root.board.tolist()
    bank, combo, held = root.bank, root.combo, root.hold
    assert np.array_equal((env._board != 0) @ masks, board)
    for active, step in zip(stream, path.path, strict=True):
        assert obs["pieces"].tolist()[:2] == [active, held]
        swapped = step.keys[0] == 1
        kind = held if swapped else active
        pose, footprint = landing(board, kind, step.keys[int(swapped) :], rules)
        assert (int(swapped), *pose) == step.move
        for row, col in footprint:
            board[row] |= 1 << col
        kept = [row for row in board if row != FULL]
        lines = len(board) - len(kept)
        board = [0] * lines + kept
        (bank, combo, attack), _, _ = score(
            lines, pose[-1], not any(board), bank, combo
        )
        assert (bank, combo, lines, attack, 0) == step.effects
        held = active if swapped else held
        keys = np.asarray([*step.keys, *([11] * (15 - len(step.keys)))], dtype=np.int64)
        result = env._step(keys)
        obs = result.observation
        assert not env._episode_ended
        assert (int(result.reward["clear"]), int(result.reward["attack"])) == (
            lines,
            attack,
        )
        assert (env._scorer._b2b, env._scorer._combo) == (bank, combo)
        assert np.array_equal((env._board != 0) @ masks, board)
    assert np.array_equal(path.board, board) and held == path.hold


def analyze(game, engine, env_class, rules, args):
    counts, scoring, examples = Counter(), Counter(), []
    for root, event in zip(public_roots(game, rules), game["trajectory"], strict=True):
        number, board, bank, combo, pieces, _ = root
        if not pieces[1] or bank < 4 or not any(board):
            continue
        if event["decision_reason"] != "anytime_mcts":
            continue
        stock = volume(board)
        ready, _, depth, _ = edge_well(board)
        stream = np.asarray((pieces[0], *pieces[2:]), dtype=np.int32)
        isupply = int((stream == 1).sum()) + int(pieces[1] == 1)
        counts["max_stock"] = max(counts["max_stock"], stock)
        height = len(board) - next(i for i, row in enumerate(board) if row)
        counts["max_height"] = max(counts["max_height"], height)
        scoring.update(scoring_mix(board, event, bank, rules))
        counts.update(
            roots=1,
            ready=ready,
            ready_with_i=ready and 1 in pieces[:2],
            double_quad_material_supply_bound=stock + 4 * (HORIZON - 2) >= 72
            and isupply >= 2,
            actual_quad=event["effect"][2] == 4 and any(event["board"]),
            ready_rows=depth,
        )
        state = PathState(np.asarray(board, dtype=np.uint16), 0, pieces[1], bank, combo)
        choices = list(expand(engine, [state], stream))
        matches = [
            n
            for n in choices
            if n.hold == event["pieces_after"][1]
            and n.path[0].effects == tuple(event["effect"])
            and np.array_equal(n.board, event["board"])
        ]
        if not matches:
            counts["factual_pc_or_excluded"] += 1
            continue
        base = matches[0]
        assert np.array_equal(base.board, event["board"])
        old_well = edge_well(base.board)
        alternatives = []
        for alt in choices:
            if alt.path[0].effects != base.path[0].effects:
                continue
            if not args.allow_different_first_hold and alt.hold != base.hold:
                continue
            new_well = edge_well(alt.board)
            if new_well[1] < -args.max_gaps or new_well[:3] <= old_well[:3]:
                continue
            alternatives.append((new_well, alt))
        if not alternatives:
            continue
        counts["improved_public_first_actions"] += 1
        well, side = max(alternatives, key=lambda x: (x[0][:3], plan_key(x[1], bank)))
        counts["new_ready_first_actions"] += well[0] and not old_well[0]
        counts["new_ready_holes_and_height_safe"] += (
            well[0]
            and not old_well[0]
            and all(
                a <= b for a, b in zip(side.quality[:2], base.quality[:2], strict=True)
            )
        )
        lanes = {base.lane, side.lane}
        second = list(expand(engine, (base, side), stream))
        if not second:
            continue
        terminal, _ = extend(engine, second, stream, lanes, args.width, HORIZON)
        paths = [best_terminals(terminal, n.lane, bank) for n in (base, side)]
        if not all(paths):
            continue
        counts["paired_horizon"] += 1
        tops = [max(x.values(), key=lambda n: plan_key(n, bank)) for x in paths]
        for path in tops:
            verify(env_class, rules, game, number, state, path, stream)
        counts["paired_best_paths_replayed"] += len(tops)
        difference = plan_key(tops[1], bank)[0] - plan_key(tops[0], bank)[0]
        counts["well_higher_margin"] += difference > 0
        counts["well_lower_margin"] += difference < 0
        counts["well_equal_margin"] += difference == 0
        common = []
        for key in sorted(paths[0].keys() & paths[1].keys()):
            old, new = paths[0][key], paths[1][key]
            delta = plan_key(new, bank)[1] - plan_key(old, bank)[1]
            safe_shape = (
                new.quality[0] <= old.quality[0]
                and new.quality[1] <= old.quality[1] + 1
            )
            common.append((delta, safe_shape, old, new))
        candidates = [x for x in common if x[0] > 0 and x[1]]
        counts["equal_material_and_hold_positive"] += bool(candidates)
        witness = max(candidates, key=lambda x: x[0], default=None)
        if witness:
            for path in witness[2:]:
                verify(env_class, rules, game, number, state, path, stream)
            counts["positive_checked_by_real_keys"] += 1
        examples.append(
            dict(
                lock=number + 1,
                stock=stock,
                visible=pieces,
                base_well=old_well,
                new_well=well,
                margin_delta=difference,
                best_baseline=describe(tops[0], bank),
                best_well=describe(tops[1], bank),
                equal_pairs=len(common),
                safe_positive=[describe(n, bank) for n in witness[2:]]
                if witness
                else None,
            )
        )
    return dict(seed=game["seed"], counts=counts, scoring=scoring, examples=examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--width", type=int, default=18)
    p.add_argument("--max-gaps", type=int, default=3)
    p.add_argument("--allow-different-first-hold", action="store_true")
    args = p.parse_args()
    if args.width < 1 or not 0 <= args.max_gaps <= 36:
        p.error("Expected positive beam width and a valid four-row gap limit")
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    results = []
    for file in args.traces:
        for game in json.loads(file.read_bytes())["episodes"]:
            row = analyze(game, engine, environment, rules, args)
            results.append(row)
            print(row["seed"], dict(row["counts"]), flush=True)
    assert "tensorflow" not in sys.modules
    total = sum((row["counts"] for row in results), Counter())
    total["max_stock"] = max(row["counts"]["max_stock"] for row in results)
    total["max_height"] = max(row["counts"]["max_height"] for row in results)
    scoring = sum((row["scoring"] for row in results), Counter())
    with args.out.open("x") as output:
        json.dump(
            dict(
                inputs={p.name: digest(p) for p in args.traces},
                width=args.width,
                max_gaps=args.max_gaps,
                same_first_hold=not args.allow_different_first_hold,
                horizon=HORIZON,
                total=total,
                scoring_mix=scoring,
                games=results,
            ),
            output,
            indent=2,
        )
        output.write("\n")
    print(total, flush=True)


if __name__ == "__main__":
    main()
