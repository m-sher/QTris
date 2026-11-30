"""Compare exact non-PC continuations at equal horizon and equal material spend."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from offline_frontier import native_modules


@dataclass(frozen=True)
class Step:
    move: tuple
    keys: tuple
    effects: tuple


@dataclass(frozen=True)
class PathState:
    board: np.ndarray
    cursor: int
    hold: int
    bank: int
    combo: int
    spent: int = 0
    attack: int = 0
    lane: int = -1
    quality: tuple = (0, 0, 0)
    path: tuple = ()

    @property
    def surplus(self):
        return 2 * self.attack - 5 * self.spent


def board_quality(boards, cost):
    occupied = (boards[..., None] & (1 << np.arange(10))) != 0
    heights = np.where(occupied.any(axis=1), 40 - occupied.argmax(axis=1), 0)
    silhouette = heights.sum(axis=1) + 2 * np.abs(np.diff(heights, axis=1)).sum(axis=1)
    holes = (cost.astype(np.int32) - silhouette) // 8
    if np.any(holes < 0):
        raise RuntimeError("Native board-cost representation has changed")
    return np.column_stack((holes, heights.max(axis=1), silhouette))


def available(stream, states):
    cursors = np.asarray([state.cursor for state in states], np.int32)
    holds = np.asarray([state.hold for state in states], np.int32)
    preview = np.minimum(cursors[:, None] + np.arange(1, 6), len(stream) - 1)
    return np.column_stack((stream[cursors], holds, stream[preview]))


def expand(engine, frontier, stream):
    states = [state for state in frontier if state.cursor < len(stream)]
    if not states:
        return
    pieces = available(stream, states)
    batch = engine.enumerate(
        [state.board for state in states],
        pieces,
        [state.bank for state in states],
        [state.combo for state in states],
    )
    parents = np.repeat(np.arange(len(states)), np.diff(batch.offsets))
    banks = np.asarray([state.bank for state in states])[parents]
    cursors = np.asarray([state.cursor for state in states])[parents]
    holds = pieces[:, 1][parents]
    new_bank, _, clears, _, died = batch.effects.T
    empty_hold = (batch.moves[:, 0] != 0) & (holds == 0)
    usable = (
        (died == 0)
        & (new_bank == banks + (clears > 0))
        & batch.boards.any(axis=1)
        & (~empty_hold | (cursors + 1 < len(stream)))
    )
    indexes = np.flatnonzero(usable)
    quality = board_quality(batch.boards[indexes], batch.board_cost[indexes])
    for i, metrics in zip(indexes, quality, strict=True):
        parent = states[parents[i]]
        bank, combo, lines, attack, _ = map(int, batch.effects[i])
        step = Step(
            tuple(map(int, batch.moves[i])),
            tuple(map(int, batch.keys[i][batch.keys[i] != 11])),
            tuple(map(int, batch.effects[i])),
        )
        yield PathState(
            batch.boards[i],
            parent.cursor + 1 + int(empty_hold[i]),
            int(batch.next_pieces[i, 1]),
            bank,
            combo,
            parent.spent + lines,
            parent.attack + attack,
            parent.lane if parent.path else int(i),
            tuple(map(int, metrics)),
            (*parent.path, step),
        )


def priority(state):
    holes, height, skyline = state.quality
    return state.surplus, state.attack, -holes, -height, -skyline


def select_lanes(children, roots, baseline, limit):
    by_lane = {}
    for node in children:
        prev = by_lane.get(node.lane)
        if prev is None or priority(node) > priority(prev):
            by_lane[node.lane] = node
    if not limit or len(by_lane) <= limit:
        return set(by_lane)
    geometry = sorted(by_lane, key=lambda lane: roots[lane].quality)
    reward = sorted(by_lane, key=lambda lane: priority(by_lane[lane]), reverse=True)
    lanes = {baseline} if baseline in by_lane else set()
    lanes.update(geometry[: max(1, limit // 3)])
    for lane in reward:
        if len(lanes) >= limit:
            break
        lanes.add(lane)
    return lanes


def per_action_beam(children, eligible, width):
    grouped = defaultdict(list)
    for state in children:
        if state.lane in eligible:
            grouped[state.lane].append(state)
    selected = []
    for group in grouped.values():
        ordered = sorted(group, key=priority, reverse=True)
        seen, quota, reserve, current = set(), set(), [], []
        for state in ordered:
            key = (
                state.board.tobytes(),
                state.cursor,
                state.hold,
                state.combo,
                state.spent,
            )
            if key in seen:
                continue
            seen.add(key)
            bucket = state.spent, min(state.combo, 2), state.hold == 6
            dest = reserve if bucket in quota else current
            dest.append(state)
            quota.add(bucket)
            if len(current) == width:
                break
        selected.extend((current + reserve)[:width])
    return selected


def compare_terminal(terminal, lane, minimum):
    reference = {}
    for state in terminal:
        if state.lane != lane:
            continue
        prev = reference.get(state.spent)
        if prev is None or priority(state) > priority(prev):
            reference[state.spent] = state
    best = {}
    for state in terminal:
        if state.lane == lane or state.spent not in reference:
            continue
        anchor = reference[state.spent]
        gain = state.attack - anchor.attack
        # Same rows at a fixed lock horizon fix the terminal occupied count.
        holes, height, silhouette = state.quality
        old_holes, old_height, old_silhouette = anchor.quality
        if (
            gain < minimum
            or holes > old_holes
            or height > old_height + 1
            or silhouette > old_silhouette + 6
        ):
            continue
        previous = best.get(state.lane)
        key = gain, priority(state)
        if previous is None or key > previous[0]:
            best[state.lane] = key, state, anchor
    return sorted(best.values(), key=lambda row: row[0], reverse=True)


def extend(engine, children, stream, eligible, width, horizon):
    explored = 0
    frontier = per_action_beam(children, eligible, width)
    for depth in range(3, horizon + 1):
        terminal = list(expand(engine, frontier, stream))
        explored += len(terminal)
        if not terminal or depth == horizon:
            return terminal, explored
        frontier = per_action_beam(terminal, eligible, width)
    raise ValueError("The comparison horizon must be at least three locks")


def path_from_trace(engine, root, stream, reference):
    state = root
    for record in reference:
        matches = [
            option
            for option in expand(engine, [state], stream)
            if option.path[-1].move == tuple(record["move"])
            and option.path[-1].effects == tuple(record["effect"])
            and np.array_equal(option.board, record["board"])
        ]
        if len(matches) != 1:
            return None
        state = matches[0]
    return state


def search(engine, board, pieces, bank, combo, baseline, args, reference=()):
    if not np.any(board) or bank < 4:
        return "inactive_or_empty", [], {}
    stream = np.r_[pieces[0], pieces[2:]].astype(np.int32)
    start = PathState(board, 0, int(pieces[1]), bank, combo)
    roots = {node.lane: node for node in expand(engine, [start], stream)}
    matched = [lane for lane, root in roots.items() if root.path[0].move == baseline]
    if len(matched) != 1:
        return "baseline_unavailable_or_pc", [], dict(roots=len(roots))
    lane = matched[0]
    aliases = set()
    distinct = {lane: roots[lane]}
    for root in (roots[lane], *roots.values()):
        key = (root.board.tobytes(), root.cursor, root.hold, root.path[0].effects)
        if key not in aliases:
            distinct[root.lane] = root
            aliases.add(key)
    children = list(expand(engine, distinct.values(), stream))
    eligible = select_lanes(children, distinct, lane, args.root_limit)
    counts = dict(
        roots=len(roots),
        distinct_roots=len(distinct),
        compared_roots=len(eligible),
        states=len(children),
    )
    if lane not in eligible:
        return "baseline_no_public_extension", [], counts
    terminal, searched = extend(
        engine, children, stream, eligible, args.width, args.horizon
    )
    counts["states"] += searched
    if not terminal:
        return "no_common_horizon", [], counts
    # A saved legal continuation can raise the reference floor in the offline audit.
    factual = None
    if len(reference) == args.horizon:
        factual = path_from_trace(engine, start, stream, reference)
        if factual is not None:
            factual = replace(factual, lane=lane)
            terminal.append(factual)
            counts["factual_reference_included"] = 1
    outcomes = compare_terminal(terminal, lane, args.min_gain)
    counts["preliminary_labels"] = len(outcomes)
    if outcomes and args.confirm_width > args.width:
        finalists = {lane, *(alt.lane for _, alt, _ in outcomes[: args.labels])}
        terminal, checked = extend(
            engine, children, stream, finalists, args.confirm_width, args.horizon
        )
        if factual is not None:
            terminal.append(factual)
        counts["confirmation_states"] = checked
        outcomes = compare_terminal(terminal, lane, args.min_gain)
    return "found" if outcomes else "no_equal_material_gain", outcomes, counts


def trace(path):
    data = json.loads(path.read_text())
    if any(
        "pieces_before" not in row
        for game in data["games"]
        for row in game["trajectory"]
    ):
        raise ValueError("Expected public pieces and exact-key traces")
    return data["games"]


def occupied(rows):
    return sum(row.bit_count() for row in rows)


def saved_mix(games):
    counts = Counter()
    for game in games:
        before = -1
        for row in game["trajectory"]:
            bank, _, lines, attack, _ = row["effect"]
            pieces = row["pieces_before"]
            hold, _, _, _, spin = row["move"]
            piece = (pieces[1] or pieces[2]) if hold else pieces[0]
            counts["locks"] += 1
            counts["t_locks"] += piece == 6
            if lines and bank > before:
                pc = not any(row["board"])
                kind = "pc" if pc else ("quad", "t_mini", "full_t", "all_mini")[spin]
                base = (
                    5
                    if pc
                    else 2 * lines
                    if spin == 2
                    else (0, 0, 1, 2, 4)[lines]
                    if spin != 1
                    else lines - 1
                )
                counts[kind] += 1
                counts[f"{kind}:{lines}_rows"] += 1
                counts["difficult_lines"] += lines
                counts["pc_positive_base_premium"] += max(0, 6 - 2 * lines) if pc else 0
                counts["productive_attack"] += attack
                counts["combo_uplift"] += attack - base - int(before >= 0)
            before = bank
    return dict(counts)


def saved_windows(games, horizon):
    counts, witness = Counter(), None
    for game in games:
        rows = game["trajectory"]
        for i in range(1, len(rows) - horizon + 1):
            opening = rows[i - 1]
            window = rows[i : i + horizon]
            cells, bank = occupied(opening["board"]), opening["effect"][0]
            if not cells or bank < 4:
                continue
            counts["active_nonempty"] += 1
            counts["two_available_t"] += window[0]["pieces_before"].count(6) >= 2
            if any(not any(row["board"]) or row["effect"][4] for row in window):
                continue
            if any(row["effect"][0] < bank for row in window):
                continue
            counts["non_pc_preserving"] += 1
            final = occupied(window[-1]["board"])
            attack = sum(row["effect"][3] for row in window)
            debt = max(0, cells - final)
            equivalent = horizon + debt / 4
            counts["at_least_1_debt_adjusted"] += attack >= equivalent
            counts["above_1_equal_cells"] += attack > horizon and cells == final
            rate = attack / equivalent
            if witness is None or witness["productive_app"] < rate:
                witness = dict(
                    seed=game["seed"],
                    lock=i + 1,
                    productive_app=rate,
                    cells_before=cells,
                    cells_after=final,
                    attack=attack,
                    opening=opening,
                    path=window,
                )
    return dict(horizon=horizon, counts=dict(counts), best=witness)


def summarize(state):
    return dict(
        attack=state.attack,
        lines=state.spent,
        bank=state.bank,
        material_surplus_half_units=state.surplus,
        holes_height_silhouette=state.quality,
        ending_board=state.board.tolist(),
        next_held=state.hold,
        next_raw=state.cursor,
        path=[dict(move=s.move, keys=s.keys, effects=s.effects) for s in state.path],
    )


def verify_paths(seed, records, i, paths):
    from qtris.survival.game import MatchedEnv, PressureLaw

    env = MatchedEnv(seed, PressureLaw(), i + len(paths[0].path))
    for record in records[:i]:
        env.play(np.asarray(record["keys"], dtype=np.int64))
    for state in paths:
        branch = env.fork()
        for step in state.path:
            played = branch.play(step.keys)
            combo = int(played.observation["b2b_combo_garbage"][1])
            if (
                played.bank,
                combo,
                played.lines,
                played.attack,
                int(played.died),
            ) != step.effects:
                raise RuntimeError("Matched keyplay disagrees with the native plan")
        packed = ((branch._board != 0) * (1 << np.arange(10))).sum(axis=1)
        if not np.array_equal(packed, state.board):
            raise RuntimeError(
                "Matched keyplay disagrees with the planned terminal board"
            )


def probe(games, args):
    native, _ = native_modules()
    engine = native(max_holes=50)
    cases = {}
    histories = {game["seed"]: game["trajectory"] for game in games}
    for game in games:
        for i, row in enumerate(game["trajectory"][: -args.horizon + 1]):
            # Select observable active nonempty roots by seed and lock before expanding.
            previous = game["trajectory"][i - 1] if i else None
            if previous and previous["effect"][0] >= 4 and any(previous["board"]):
                cases[game["seed"], i + 1] = previous, row
    if args.root:
        ids = [tuple(map(int, pair.split(":"))) for pair in args.root]
    else:
        ids = list(cases)
        sampled = np.random.default_rng(args.seed).choice(
            len(ids), min(len(ids), args.cases), replace=False
        )
        ids = [ids[i] for i in sampled]
    rows = []
    for seed, lock in ids:
        previous, current = cases[seed, lock]
        before = np.asarray(previous["board"], dtype=np.uint16)
        pieces = np.asarray(current["pieces_before"], dtype=np.int32)
        bank, combo = previous["effect"][:2]
        start = perf_counter()
        status, found, counts = search(
            engine,
            before,
            pieces,
            bank,
            combo,
            tuple(current["move"]),
            args,
            reference=histories[seed][lock - 1 : lock + args.horizon - 1],
        )
        elapsed = (perf_counter() - start) * 1000
        kept = found[: args.labels]
        if args.verify and kept:
            verify_paths(
                seed,
                histories[seed],
                lock - 1,
                [state for _, better, baseline in kept for state in (better, baseline)],
            )
        rows.append(
            dict(
                seed=seed,
                lock=lock,
                status=status,
                counts=counts,
                ms=elapsed,
                pieces=pieces.tolist(),
                initial_board=previous["board"],
                bank=bank,
                combo=combo,
                verified_keyplay=bool(args.verify and kept),
                witnesses=[
                    dict(gain=key[0], better=summarize(a), baseline=summarize(b))
                    for key, a, b in kept
                ],
            )
        )
        print(seed, lock, status, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    run = sub.add_parser("probe")
    for command in (audit, run):
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
    run.add_argument("--root", action="append", metavar="SEED:ONE_BASED_LOCK")
    run.add_argument("--seed", type=int, default=48135)
    run.add_argument("--cases", type=int, default=48)
    run.add_argument("--horizon", type=int, choices=(3, 4, 5, 6), default=5)
    run.add_argument(
        "--root-limit", type=int, default=14, help="Zero retains all roots"
    )
    run.add_argument("--width", type=int, default=5)
    run.add_argument("--confirm-width", type=int, default=0)
    run.add_argument("--min-gain", type=int, default=2)
    run.add_argument("--labels", type=int, default=3)
    run.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    games = trace(args.source)
    if args.command == "audit":
        result = dict(
            mix=saved_mix(games),
            windows=[saved_windows(games, n) for n in (5, 7, 10, 14, 20, 35, 70)],
        )
    else:
        if (
            args.confirm_width < 0
            or min(args.cases, args.width, args.min_gain, args.labels) <= 0
            or (args.root_limit and args.root_limit < 2)
        ):
            parser.error("Choose positive budgets and at least two action lanes")
        result = probe(games, args)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
