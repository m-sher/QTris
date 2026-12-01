"""Search legal reorderings of six observed tetrominoes at a fixed endpoint."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
import json
from pathlib import Path

from chain_audit import shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import digest, ledger
from natural_spin_charge import (
    envelope,
    lifted_cells,
    native_cells,
    next_map,
    observed_move,
)
from pc10_early_pc5 import draw_positions, public, replay
from public_streak_teacher import native_step
from retro_reentry import load_rollout

H = 6


def footprints(rules):
    @cache
    def cells(kind, rotation, col, y):
        return native_cells((0, rotation, col, y, 0), kind, rules)

    return cells


def best_order(engine, cells, states, steps, moves, repartition):
    raw, _, held, bank, combo = public(states[0])
    goal, tiles = envelope(states, moves)
    original = set(tiles)
    target_board = tuple(steps[-1]["board"])
    target_bank, target_combo = steps[-1]["effect"][:2]
    target_hold = steps[-1]["pieces_after"][1]
    work = Counter()

    @cache
    def solve(board, rowmap, hand, b, c, left):
        if not left:
            if (
                (board, hand) != (target_board, target_hold)
                or b < target_bank
                or c < target_combo
            ):
                return None
            return (0, ())
        depth = H - left.bit_count() // 4
        shown = raw[depth:] + (1,) * depth
        choices = engine.enumerate([board], [[shown[0], hand, *shown[1:]]], [b], [c])
        best = None
        work["nodes"] += 1
        for k, native in enumerate(choices.moves):
            swap, r, x, y, _ = map(int, native)
            piece = hand if swap else shown[0]
            bb, cc, _, attack, dead = map(int, choices.effects[k])
            if dead or bb < b:
                continue
            occupied = cells(piece, r, x, y)
            mask = lifted_cells(occupied, rowmap)
            if mask & left != mask or (
                not repartition and (piece, mask) not in original
            ):
                continue
            rest = solve(
                tuple(map(int, choices.boards[k])),
                next_map(board, occupied, rowmap),
                int(choices.next_pieces[k, 1]),
                bb,
                cc,
                left ^ mask,
            )
            if rest is None:
                continue
            total = attack + bb - b + rest[0]
            if best is None or total > best[0]:
                best = (total, (native_step(choices, k), *rest[1]))
        return best

    result = solve(tuple(states[0][1]), tuple(range(40)), held, bank, combo, goal)
    return result, work["nodes"]


def disjoint(rows, locks):
    opt = [(0, []) for _ in range(locks + 1)]
    groups = {r["lock"]: r for r in rows}
    for i in range(locks):
        if opt[i][0] > opt[i + 1][0]:
            opt[i + 1] = opt[i]
        r = groups.get(i + 1)
        if r and opt[i][0] + r["gain"] > opt[i + H][0]:
            opt[i + H] = (opt[i][0] + r["gain"], [*opt[i][1], r["lock"]])
    return opt[-1]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--repartition", action="store_true")
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    if a.stride < 1:
        p.error("Stride must be positive")
    results = []
    engine, rules, environment = load_rollout(), shapes_and_kicks(), core()
    cells = footprints(rules)
    for path in a.sources:
        x = json.loads(path.read_bytes())
        for arm in x.get("arms", ["episodes"]):
            for game in x[arm]:
                if game["own_death"] or game["censored"] or game["breaks"]:
                    continue
                states, raw, starts = draw_positions(game, rules)
                tape = game["trajectory"]
                moves = [
                    observed_move(s, t, rules)
                    for s, t in zip(states, tape, strict=True)
                ]
                work = Counter()
                wins = []
                for i in range(0, len(tape) - H + 1, a.stride):
                    before = states[i]
                    _, _, hand, bank, _ = public(before)
                    steps = tape[i : i + H]
                    if not (
                        hand
                        and bank >= 4
                        and any(before[1])
                        and steps[0]["decision_reason"] == "anytime_mcts"
                    ):
                        continue
                    work["eligible"] += 1
                    if not any(s["effect"][2] for s in steps):
                        work["no_rows"] += 1
                        continue
                    result, nodes = best_order(
                        engine,
                        cells,
                        states[i : i + H],
                        steps,
                        moves[i : i + H],
                        a.repartition,
                    )
                    work["nodes"] += nodes
                    factual = ledger(steps, bank)["credit"]
                    if result is None or result[0] < factual:
                        work["native_below_factual"] += 1
                        continue
                    gain = result[0] - factual
                    if gain == 0:
                        continue
                    route = result[1]
                    replay(
                        environment,
                        game["seed"],
                        public(before),
                        raw[starts[i] :],
                        route,
                        before[1],
                        rules,
                    )
                    assert ledger(route, bank)["credit"] == result[0]
                    wins.append(
                        dict(lock=i + 1, gain=gain, keys=[s["keys"] for s in route])
                    )
                gain, chosen = disjoint(wins, len(tape))
                results.append(
                    dict(
                        file=path.name,
                        source_sha=digest(path),
                        arm=arm,
                        seed=game["seed"],
                        work=work,
                        windows=wins,
                        disjoint_gain=gain,
                        disjoint_starts=chosen,
                    )
                )
                print(
                    path.name,
                    arm,
                    game["seed"],
                    work["eligible"],
                    len(wins),
                    gain,
                    flush=True,
                )
                a.output.write_text(
                    json.dumps(
                        dict(
                            stride=a.stride, repartition=a.repartition, results=results
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
