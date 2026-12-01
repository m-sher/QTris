"""Retile actual short predecessor windows ending in a natural full T-spin."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from pathlib import Path
from time import perf_counter

from chain_audit import landing, score, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import ledger, lock_keys, volume
from pc10_early_pc5 import draw_positions, output, public, read, replay
from public_streak_teacher import native_step
from retro_reentry import load_rollout
from retro_retile_closure import digest


HORIZONS = (4, 5, 6)
T = 6
HEIGHT = 40
FULL_ROW = 1023
NODE_CAP = 25_000


def lifted_cells(cells, rowmap):
    return sum(1 << (10 * (39 - rowmap[row]) + col) for row, col in cells)


def next_map(board, footprint, rowmap):
    placed = list(board)
    for row, col in footprint:
        placed[row] |= 1 << col
    rows = [label for m, label in zip(placed, rowmap, strict=True) if m != FULL_ROW]
    first = rowmap[0]
    return (*range(first - (HEIGHT - len(rows)), first), *rows)


def observed_move(before, step, rules):
    active, held, *preview = before[4]
    keys = lock_keys(step["keys"])
    swapped = int(keys[0] == 1)
    piece = (held or preview[0]) if swapped else active
    move, footprint = landing(before[1], piece, keys[swapped:], rules)
    return piece, move, footprint


def envelope(states, moves):
    rows = tuple(range(HEIGHT))
    remaining, tiles = 0, []
    for state, (piece, _, footprint) in zip(states, moves, strict=True):
        mask = lifted_cells(footprint, rows)
        if remaining & mask:
            raise ValueError("Factual placed cells overlap in lifted rows")
        remaining |= mask
        tiles.append((piece, mask))
        rows = next_map(state[1], footprint, rows)
    return remaining, tuple(tiles)


def clear_uplift(step, spin, in_bank):
    rows = step["effect"][2]
    if not rows:
        return 0
    neutral = score(rows, spin, not any(step["board"]), in_bank, -1)[0][2]
    return step["effect"][3] - neutral


def native_cells(move, kind, rules):
    _, rotation, column, row, _ = map(int, move)
    shape = rules[0][kind][rotation]
    left = column - min(x for _, x in shape)
    return [(row + y, left + x) for y, x in shape]


def retile(engine, window, steps, moves, rules, min_incoming_combo):
    goal, tiles = envelope(window, moves)
    terminal = tiles[-1][1]
    desired = tuple(steps[-1]["board"]), steps[-1]["pieces_after"][1]
    start_visible, _, start_hold, start_bank, start_combo = public(window[0])
    length, spin_rows = len(steps), steps[-1]["effect"][2]
    work = Counter()
    start = perf_counter()

    @cache
    def visit(board, rowmap, remaining, held, bank, combo):
        depth = length - remaining.bit_count() // 4
        final = depth == length - 1
        if work["nodes"] >= NODE_CAP:
            work["cap"] += 1
            return None
        if final and (remaining != terminal or combo < min_incoming_combo):
            return None
        work["nodes"] += 1
        active = start_visible[depth]
        seen = (*start_visible[depth:], *((1,) * depth))
        batch = engine.enumerate([board], [[seen[0], held, *seen[1:]]], [bank], [combo])
        best = None
        for slot, native in enumerate(batch.moves):
            swap, _, _, _, spin = map(int, native)
            new_bank, new_combo, rows, attack, died = map(int, batch.effects[slot])
            kind = held if swap else active
            if (
                died
                or new_bank < bank
                or final
                and (kind != T or spin != 2 or rows != spin_rows)
            ):
                continue
            cells = native_cells(native, kind, rules)
            occupied = lifted_cells(cells, rowmap)
            open_cells = remaining if final else remaining ^ terminal
            if occupied & open_cells != occupied:
                continue
            after = tuple(map(int, batch.boards[slot]))
            reserve = int(batch.next_pieces[slot, 1])
            credit = attack + new_bank - bank
            step = native_step(batch, slot)
            if final:
                if (after, reserve) != desired:
                    continue
                candidate = (
                    credit,
                    clear_uplift(step, spin, bank),
                    (step,),
                    ((kind, occupied),),
                )
            else:
                suffix = visit(
                    after,
                    next_map(board, cells, rowmap),
                    remaining ^ occupied,
                    reserve,
                    new_bank,
                    new_combo,
                )
                if suffix is None:
                    continue
                candidate = (
                    credit + suffix[0],
                    suffix[1],
                    (step, *suffix[2]),
                    ((kind, occupied), *suffix[3]),
                )
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        return best

    found = visit(
        tuple(window[0][1]),
        tuple(range(HEIGHT)),
        goal,
        start_hold,
        start_bank,
        start_combo,
    )
    factual = ledger(steps, start_bank)
    result = dict(
        factual=factual, timings_ms=(perf_counter() - start) * 1000, work=work
    )
    if found:
        credit, uplift, route, placement = found
        result.update(
            credit_difference=credit - factual["credit"],
            terminal_uplift=uplift,
            reordered_only=set(placement) == set(tiles),
            named_three_mini_tsd=length >= 4
            and min_incoming_combo >= 2
            and all(
                item[0] != T and step["effect"][2] == 1 and any(step["board"])
                for step, item in zip(route[-4:-1], placement[-4:-1], strict=True)
            )
            and sum(item[0] == T for item in placement[-4:]) == 1,
            witness=route,
        )
    return result


def delay_spin(engine, before, anchor, length, rules):
    """Keep the natural T footprint and charge it with three visible mini singles."""
    visible, _, start_hold, start_bank, start_combo = public(before)
    setup = length - 4
    origin = tuple(before[1])
    rows = tuple(range(HEIGHT))
    target = lifted_cells(anchor, rows)
    work = Counter()
    if volume(origin) + 4 * length < 50:
        return dict(work={"too_little_stock": 1})

    @cache
    def visit(board, rowmap, depth, held, bank, combo):
        final = depth == length - 1
        if held != T and T not in visible[depth:length]:
            if final:
                work["charged_without_t"] += 1
            return None
        if final:
            work["charged_with_t"] += 1
        if work["nodes"] >= NODE_CAP:
            work["cap"] += 1
            return None
        work["nodes"] += 1
        seen = (*visible[depth:], *((1,) * depth))
        batch = engine.enumerate([board], [[seen[0], held, *seen[1:]]], [bank], [combo])
        best = None
        for slot, native in enumerate(batch.moves):
            swapped, _, _, _, spin = map(int, native)
            b, c, rows, attack, died = map(int, batch.effects[slot])
            kind = held if swapped else seen[0]
            if died or b < bank:
                continue
            if final:
                if (kind, spin, rows) != (T, 2, 2):
                    continue
                work["any_terminal_tsd"] += 1
            elif depth >= setup:
                if kind == T or spin != 3 or rows != 1:
                    continue
            elif rows:
                continue
            cells = native_cells(native, kind, rules)
            used = lifted_cells(cells, rowmap)
            if final and used != target or not final and used & target:
                continue
            after = tuple(map(int, batch.boards[slot]))
            if depth >= setup and not any(after):
                continue
            step = native_step(batch, slot)
            work[f"depth_{depth + 1}"] += 1
            if final:
                result = attack + b - bank, (step,)
            else:
                suffix = visit(
                    after, next_map(board, cells, rowmap), depth + 1, step["hold"], b, c
                )
                if suffix is None:
                    continue
                result = attack + b - bank + suffix[0], (step, *suffix[1])
            if best is None or result[0] > best[0]:
                best = result
        return best

    found = visit(origin, rows, 0, start_hold, start_bank, start_combo)
    result = dict(work=work)
    if found:
        result.update(witness=found[1], ledger=ledger(found[1], start_bank))
    return result


def following(engine, before, step):
    shown, _, _, _, _ = public(before)
    bank, combo, _, _, _ = step["effect"]
    hold = step["pieces_after"][1]
    start = step["board"]
    work = Counter(physical_stock=volume(start) + 8 >= 20)
    best = None

    def clear_moves(board, index, reserve, b2b, charge):
        glimpse = (*shown[index:], *((1,) * index))
        batch = engine.enumerate(
            [board], [[glimpse[0], reserve, *glimpse[1:]]], [b2b], [charge]
        )
        for slot, (b, c, clears, _, dead) in enumerate(batch.effects):
            if clears and not dead and b >= b2b:
                yield native_step(batch, slot), int(batch.moves[slot, 4])

    for first, spin in clear_moves(start, 1, hold, bank, combo):
        work["first_clear"] += 1
        if not work["physical_stock"]:
            continue
        b1, c1, _, _, _ = first["effect"]
        for second, second_spin in clear_moves(
            first["board"], 2, first["hold"], b1, c1
        ):
            work["two_clears"] += 1
            uplift = clear_uplift(first, spin, bank) + clear_uplift(
                second, second_spin, b1
            )
            work["paid"] += uplift > 0
            work["non_pc_paid"] += uplift > 0 and bool(any(second["board"]))
            path = (step, first, second)
            receipt = ledger(path, before[2])
            rate = receipt["credit"] - 3 * receipt["rows"]
            work["non_pc_stock_target"] += (
                uplift > 0 and rate >= 0 and bool(any(second["board"]))
            )
            rank = (
                int(uplift > 0 and bool(any(second["board"]))),
                int(uplift > 0),
                rate,
                receipt["credit"],
            )
            if best is None or rank > best[0]:
                best = rank, path, receipt, uplift
    result = dict(work=work)
    if best:
        result.update(witness=best[1], ledger=best[2], follow_uplift=best[3])
    return result


def collect(path, native, rules, environment):
    data = read(path)
    if data.get("pressure") or data.get("control_episodes"):
        raise ValueError("Expected zero-pressure preserving games")
    output_rows = []
    work = Counter()
    for game in data["episodes"]:
        states, raw, _ = draw_positions(game, rules)
        steps = game["trajectory"]
        moves = [observed_move(s, p, rules) for s, p in zip(states, steps, strict=True)]
        work["locks"] += len(steps)
        for i, (state, move, step) in enumerate(zip(states, moves, steps, strict=True)):
            kind, (_, _, _, spin), footprint = move
            if (
                kind != T
                or spin != 2
                or state[2] < 4
                or step["effect"][2] < 2
                or not any(step["board"])
            ):
                continue
            upl = clear_uplift(step, spin, state[2])
            result = dict(
                seed=game["seed"],
                lock=i + 1,
                move=move,
                controller=step["decision_reason"],
                before=state[1],
                after=step["board"],
                public=public(state),
                lines=step["effect"][2],
                uplift=upl,
                windows=[],
            )
            for length in HORIZONS:
                lo = i + 1 - length
                if lo < 0 or states[lo][2] < 4 or not states[lo][4][1]:
                    continue
                prior = steps[lo:i]
                source = dict(
                    length=length,
                    public=public(states[lo]),
                    start_stock=volume(states[lo][1]),
                    prior_rows=sum(p["effect"][2] for p in prior),
                    prior_clear_locks=sum(p["effect"][2] > 0 for p in prior),
                )
                for need in (2, 3):
                    if source["prior_rows"] < need:
                        continue
                    hall = retile(
                        native,
                        states[lo : i + 1],
                        steps[lo : i + 1],
                        moves[lo : i + 1],
                        rules,
                        need - 1,
                    )
                    if "witness" in hall:
                        hall["verified"] = replay(
                            environment,
                            game["seed"],
                            public(states[0]),
                            raw,
                            [*steps[:lo], *hall["witness"]],
                            states[0][1],
                            rules,
                        )
                    source[f"streak{need + 1}"] = hall
                result["windows"].append(source)
            future = (
                following(native, state, step)
                if i + 2 < len(steps)
                else dict(work={"censored": 1})
            )
            if "witness" in future:
                future["verified"] = replay(
                    environment,
                    game["seed"],
                    public(states[0]),
                    raw,
                    [*steps[:i], *future["witness"]],
                    states[0][1],
                    rules,
                )
            result["following"] = future
            if step["effect"][2] == 2:
                result["delay"] = []
                for length in HORIZONS:
                    if i + length > len(steps):
                        continue
                    potential = delay_spin(native, state, footprint, length, rules)
                    if "witness" in potential:
                        potential["verified"] = replay(
                            environment,
                            game["seed"],
                            public(states[0]),
                            raw,
                            [*steps[:i], *potential["witness"]],
                            states[0][1],
                            rules,
                        )
                        potential["factual"] = ledger(steps[i : i + length], state[2])
                    result["delay"].append(dict(length=length, **potential))
            output_rows.append(result)
        print(path.name, game["seed"], len(output_rows), flush=True)
    return dict(locks=work["locks"], anchors=output_rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("dev", "rep", "long", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    paths = (args.dev, args.rep, args.long)
    native, rules, environment = load_rollout(), shapes_and_kicks(), core()
    receipt = {p.name: collect(p, native, rules, environment) for p in paths}
    output(
        args.output, dict(hashes={p.name: digest(p) for p in paths}, reports=receipt)
    )


if __name__ == "__main__":
    main()
