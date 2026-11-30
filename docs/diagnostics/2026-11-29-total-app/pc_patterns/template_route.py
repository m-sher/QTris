"""Search exact native key routes through sequential perfect-clear templates."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_frontier import POP, available, final_pieces, offline, payable
from tsd_pc2 import PIECES, cells

SPIN = {"none": 0, "mini_t": 1, "full_t": 2, "all_mini": 3}
DESCRIPTOR = ("hold", "rotation", "column", "landing", "spin")


def packed(rows):
    """Convert bottom-up row masks to a full native board."""
    if len(rows) > 40 or any(
        type(row) is not int or not 0 <= row < 1024 for row in rows
    ):
        raise ValueError("Expected up to 40 bottom-up 10-bit row masks")
    board = np.zeros(40, dtype=np.uint16)
    if rows:
        board[-len(rows) :] = rows[::-1]
    return board


def piece(value):
    if isinstance(value, str):
        value = ("?" + PIECES).index(value.upper())
    if type(value) is not int or not 0 <= value <= 7:
        raise ValueError("Invalid piece ID")
    return value


@dataclass(frozen=True)
class Target:
    board: np.ndarray
    exact: bool


@dataclass(frozen=True)
class Stage:
    name: str
    locks: int
    targets: tuple
    clear_events: tuple | None
    exact_clears: bool
    moves: dict
    min_attack: int
    tiles: np.ndarray | None
    roster: tuple | None
    entry: dict | None = None


def load_template(data):
    stages = []
    for i, item in enumerate(data["stages"], 1):
        targets = []
        for target in item.get("targets", ()):
            mode = target.get("match", "exact")
            if mode not in {"exact", "subset"}:
                raise ValueError("Target match must be exact or subset")
            targets.append(Target(packed(target["rows"]), exact=mode == "exact"))
        locks = item["locks"]
        if type(locks) is not int or locks < 1:
            raise ValueError("Every stage needs a positive lock count")
        clears = item.get("required_clears")
        if clears is not None:
            clears = tuple(clears)
            if any(
                type(event.get("lines")) is not int or not 1 <= event["lines"] <= 4
                for event in clears
            ):
                raise ValueError("Every required clear needs 1–4 lines")
        exact = item.get("exact_clears", clears is not None)
        if exact and clears is None:
            clears = ()
        moves = {}
        for event in item.get("moves", ()):
            lock = event["lock"]
            if type(lock) is not int or not 1 <= lock <= locks or lock in moves:
                raise ValueError("Placement hints need distinct 1-based stage locks")
            unknown = set(event) - {"lock", "piece", *DESCRIPTOR}
            if unknown:
                raise ValueError(f"Unknown placement hint fields: {sorted(unknown)}")
            moves[lock] = event
        tile_roster = [piece(tile["piece"]) for tile in item.get("tiles", ())]
        stages.append(
            Stage(
                item.get("name", f"stage {i}"),
                locks,
                tuple(targets),
                clears,
                exact,
                moves,
                item.get("min_attack", 0),
                tile_descriptors(item["tiles"], locks) if "tiles" in item else None,
                tuple(tile_roster.count(i) for i in range(1, 8))
                if tile_roster
                else None,
            )
        )
    if not stages or sum(stage.locks for stage in stages) > 100:
        raise ValueError("Expected a template of 1–100 locks")
    spec = data.get("start", {})
    start = dict(
        board=packed(spec.get("rows", [])),
        hold=piece(spec.get("hold", 0)),
        bank=spec.get("bank", -1),
        combo=spec.get("combo", -1),
        draw=spec.get("raw_offset", 0),
    )
    if not (
        -1 <= start["bank"] <= 100000
        and -1 <= start["combo"] <= 100000
        and 0 <= start["draw"] <= 10000
    ):
        raise ValueError("Invalid starting counters or draw offset")
    return start, stages


@dataclass(frozen=True)
class State:
    board: np.ndarray
    hold: int
    bank: int
    combo: int
    draw: int
    attack: int = 0
    prior_stage_attack: int = 0
    clear_index: int = 0
    events: tuple = ()
    used_tiles: int = 0


def spin_number(value):
    return SPIN[value] if isinstance(value, str) else value


def tile_descriptors(tiles, locks):
    """Map each exact painted footprint to all equivalent native descriptors."""
    if len(tiles) != locks or locks > 63:
        raise ValueError(
            "A tiled stage needs one footprint per lock and at most 63 locks"
        )
    table = np.zeros((8, 4, 10, 43), dtype=np.uint64)
    for i, tile in enumerate(tiles):
        kind = piece(tile["piece"])
        shape = set(map(tuple, tile["cells"]))
        if (
            not kind
            or len(shape) != 4
            or any(not 0 <= x < 10 or not 0 <= y < 40 for x, y in shape)
        ):
            raise ValueError("A tile needs one piece and four floor-up board cells")
        col = min(x for x, _ in shape)
        top = 39 - max(y for _, y in shape)
        matched = False
        for rot in range(4):
            offsets = cells(PIECES[kind - 1], rot)
            left = col - min(x for _, x in offsets)
            landing = top - min(y for y, _ in offsets)
            actual = {(left + x, 39 - landing - y) for y, x in offsets}
            if actual == shape:
                table[kind, rot, col, landing + 3] |= np.uint64(1) << np.uint64(i)
                matched = True
        if not matched:
            raise ValueError("Painted cells do not form the specified tetromino")
    return table


def event_match(event, moves, played, clears, empty):
    matched = clears == event["lines"]
    if "spin" in event:
        matched &= moves[:, 4] == spin_number(event["spin"])
    if "piece" in event:
        matched &= played == piece(event["piece"])
    if "perfect" in event:
        matched &= empty == event["perfect"]
    return matched


def align(boards, target, deletions):
    """Test whether deleting rows can align all surviving cells with the target."""
    result = np.zeros(len(boards), dtype=bool)
    for count in np.unique(deletions[deletions >= 0]):
        members = np.flatnonzero(deletions == count)
        if count == 0:
            result[members] = ~(boards[members] & (~target & 1023)).any(axis=1)
            continue
        if count > 40:
            continue
        reverse = np.ascontiguousarray(boards[members, ::-1])
        alignments = np.ones(len(members), dtype=np.uint64)
        columns = np.arange(count + 1)
        bits = np.uint64(1) << columns.astype(np.uint64)
        keep = (np.uint64(1) << np.uint64(count + 1)) - np.uint64(1)
        for row in range(40):
            allowed = (~target[::-1][np.maximum(0, row - columns)] & 1023).astype(
                np.uint16
            )
            fits = (reverse[:, row, None] & allowed) == 0
            mask = np.bitwise_or.reduce(
                np.where(fits & (columns <= row), bits, 0), axis=1
            )
            alignments = ((alignments & mask) | (alignments << np.uint64(1))) & keep
        result[members] = (alignments & bits[-1]) != 0
    return result


def target_filter(stage, boards, remaining, pursued, stream, draw, hold):
    if not stage.targets:
        return np.ones(len(boards), dtype=bool), np.zeros(len(boards))
    accepted = np.zeros(len(boards), dtype=bool)
    cost = np.full(len(boards), np.inf)
    cells = POP[boards].sum(axis=1, dtype=np.int32)
    occupied_rows = np.count_nonzero(boards, axis=1)
    if stage.exact_clears:
        required_rows = np.array(
            [sum(e["lines"] for e in stage.clear_events[i:]) for i in pursued]
        )
    for target in stage.targets:
        missing = POP[target.board & (~boards & 1023)].sum(axis=1)
        extra = POP[boards & (~target.board & 1023)].sum(axis=1)
        if not remaining:
            valid = missing == 0
            if target.exact:
                valid &= extra == 0
        elif target.exact:
            balance = cells + 4 * remaining - int(POP[target.board].sum())
            valid = (balance >= 0) & (balance % 10 == 0) & (balance <= 40 * remaining)
            rows = balance // 10
            if stage.exact_clears:
                valid &= rows == required_rows
            if not target.board.any():
                valid &= occupied_rows <= rows
                if remaining == 1:
                    valid &= (final_pieces(boards) & available(stream, draw, hold)) != 0
            elif np.any(valid):
                valid[valid] = align(boards[valid], target.board, rows[valid])
        else:
            valid = np.ones(len(boards), dtype=bool)
        accepted |= valid
        cost = np.minimum(
            cost, np.where(valid, missing + (extra if target.exact else 0), np.inf)
        )
    return accepted, cost


def expand(engine, stream, states, stage, lock, width, room):
    old_draw = np.array([s.draw for s in states])
    old_hold = np.array([s.hold for s in states])
    old_bank = np.array([s.bank for s in states])
    previews = stream[old_draw[:, None] + np.arange(1, 6)]
    pieces = np.column_stack((stream[old_draw], old_hold, previews))
    batch = engine.enumerate(
        [s.board for s in states], pieces, old_bank, [s.combo for s in states]
    )
    generated = len(batch.moves)
    visited = min(room, generated)
    parents = np.repeat(np.arange(len(states)), np.diff(batch.offsets))[:visited]
    banks, combo, lines, attack, died = batch.effects[:visited].T
    moves = batch.moves[:visited]
    boards = batch.boards[:visited]
    active = stream[old_draw[parents]]
    played = np.where(
        moves[:, 0],
        np.where(old_hold[parents], old_hold[parents], stream[old_draw[parents] + 1]),
        active,
    )
    eligible = (died == 0) & (banks >= old_bank[parents])
    placement = stage.moves.get(lock, {})
    for j, name in enumerate(DESCRIPTOR):
        if name in placement:
            value = spin_number(placement[name]) if name == "spin" else placement[name]
            eligible &= moves[:, j] == value
    if "piece" in placement:
        eligible &= played == piece(placement["piece"])
    used_tiles = np.array([s.used_tiles for s in states], dtype=np.uint64)[parents]
    if stage.tiles is not None:
        matching_tiles = (
            stage.tiles[played, moves[:, 1], moves[:, 2], moves[:, 3] + 3] & ~used_tiles
        )
        eligible &= matching_tiles != 0
        used_tiles = used_tiles | (matching_tiles & (-matching_tiles))

    clear_index = np.array([s.clear_index for s in states])[parents]
    remaining = stage.locks - lock
    if stage.clear_events is not None:
        empty = ~boards.any(axis=1)
        matches = np.zeros(visited, dtype=bool)
        for i, event in enumerate(stage.clear_events):
            matches |= (clear_index == i) & event_match(
                event, moves, played, lines, empty
            )
        if stage.exact_clears:
            eligible &= (lines == 0) | matches
        clear_index = clear_index + matches
        eligible &= len(stage.clear_events) - clear_index <= remaining

    previous = np.flatnonzero(eligible)
    draw = (
        old_draw[parents[previous]]
        + 1
        + ((moves[previous, 0] != 0) & (old_hold[parents[previous]] == 0))
    )
    hold = batch.next_pieces[previous, 1]
    correct, cost = target_filter(
        stage, boards[previous], remaining, clear_index[previous], stream, draw, hold
    )
    gross = np.array([s.attack for s in states])[parents[previous]] + attack[previous]
    if not remaining:
        opening_attack = np.array([s.prior_stage_attack for s in states])[
            parents[previous]
        ]
        correct &= gross - opening_attack >= stage.min_attack
    seek = np.flatnonzero(correct)
    stats = dict(
        generated=generated,
        nodes=visited,
        rule_compatible=len(previous),
        geometry_compatible=len(seek),
    )
    score = (
        gross
        + np.maximum(banks[previous], 0)
        - 0.09 * batch.board_cost[previous]
        - 0.22 * cost
    )
    order = seek[
        np.lexsort((previous[seek], -score[seek], -clear_index[previous[seek]]))
    ]
    next_states, seen = [], set()
    for j in order:
        a = previous[j]
        old = states[parents[a]]
        signature = (
            boards[a].tobytes(),
            int(draw[j]),
            int(hold[j]),
            int(combo[a]),
            min(4, int(banks[a])),
            int(clear_index[a]),
            old.prior_stage_attack if stage.min_attack else 0,
            int(used_tiles[a]),
        )
        if signature in seen:
            continue
        seen.add(signature)
        event = dict(
            stage=stage.name,
            lock=lock,
            active=int(active[a]),
            piece=int(played[a]),
            raw_offset=old.draw,
            hold=old.hold,
            keys=batch.keys[a].tolist(),
            move=moves[a].tolist(),
            effects=batch.effects[a].tolist(),
            board=boards[a].tolist(),
        )
        next_states.append(
            State(
                boards[a].copy(),
                int(hold[j]),
                int(banks[a]),
                int(combo[a]),
                int(draw[j]),
                int(gross[j]),
                old.prior_stage_attack,
                int(clear_index[a]),
                (*old.events, event),
                int(used_tiles[a]),
            )
        )
        if width and len(next_states) >= width:
            break
    stats["retained"] = len(next_states)
    return next_states, stats


def summarize(state, initial_bank):
    credit = state.attack + int(payable(state.bank)) - int(payable(initial_bank))
    return dict(
        locks=len(state.events),
        attack=state.attack,
        credit=credit,
        total_app=credit / len(state.events) if state.events else None,
        bank=state.bank,
        combo=state.combo,
        hold=state.hold,
        raw_offset=state.draw,
        final_board=state.board.tolist(),
        events=state.events,
    )


def solve(seed, engine, rng, initial, stages, args):
    stream = offline().piece_stream(
        rng, seed, initial["draw"] + sum(s.locks for s in stages) + 8
    )
    states = [State(**initial)]
    last_completed = states[0]
    reached = last_completed
    nodes = 0
    started = perf_counter()
    logs = []
    halt = None
    for stage in stages:
        stats = []
        if stage.entry is not None:
            allowed = [s for s in states if entry_match(s, stage.entry)]
            if not allowed:
                halt = "stage_entry_mismatch"
                logs.append(
                    dict(
                        name=stage.name,
                        expected_locks=stage.locks,
                        completed=False,
                        observed_entries=exit_contexts(states),
                        required_hold=stage.entry["hold"],
                    )
                )
                break
            states = allowed
        states = [
            replace(s, clear_index=0, prior_stage_attack=s.attack, used_tiles=0)
            for s in states
        ]
        for lock in range(1, stage.locks + 1):
            if perf_counter() - started >= args.seconds or nodes >= args.nodes:
                halt = "node_limit" if nodes >= args.nodes else "time_limit"
                break
            next_states, counts = expand(
                engine, stream, states, stage, lock, args.width, args.nodes - nodes
            )
            nodes += counts["nodes"]
            stats.append(dict(lock=lock, **counts))
            if not next_states:
                halt = (
                    "node_limit"
                    if counts["generated"] > counts["nodes"]
                    else "no_compatible_node_in_frontier"
                )
                break
            states = next_states
            reached = states[0]
        log = dict(
            name=stage.name,
            expected_locks=stage.locks,
            layers=stats,
            completed=halt is None,
        )
        if halt is None:
            last_completed = max(states, key=lambda s: s.attack + int(payable(s.bank)))
            log["best_stage_exit"] = summarize(last_completed, initial["bank"])
            log["distinct_stage_exits"] = len(states)
            log["exit_contexts"] = exit_contexts(states)
        logs.append(log)
        if halt:
            break
    return dict(
        seed=seed,
        status=halt or "complete",
        completed_stages=sum(row["completed"] for row in logs),
        seconds=perf_counter() - started,
        nodes=nodes,
        stages=logs,
        best_completed=summarize(last_completed, initial["bank"]),
        deepest_prefix=summarize(reached, initial["bank"]),
    )


def entry_match(state, entry):
    return state.hold == entry["hold"] and np.array_equal(state.board, entry["board"])


def exit_contexts(states):
    result = {}
    for state in states:
        key = state.draw, state.hold, state.combo, min(4, state.bank)
        credit = state.attack + int(payable(state.bank))
        if key not in result or credit > result[key]["total_credit"]:
            result[key] = dict(
                raw_offset=state.draw,
                hold=state.hold,
                combo=state.combo,
                bank=state.bank,
                total_credit=credit,
            )
    return sorted(result.values(), key=lambda row: -row["total_credit"])


def stage_supply(stream, starts, stage):
    """Track exact procedural hold exits while ignoring board reachability."""
    states = {(draw, hold, stage.roster) for draw, hold in starts}
    for lock in range(1, stage.locks + 1):
        next_states = set()
        hint = stage.moves.get(lock, {})
        required = piece(hint["piece"]) if "piece" in hint else None
        for draw, hold, remaining in states:
            active = int(stream[draw])
            options = [(False, active, draw + 1, hold)]
            if active != hold:
                options.append(
                    (
                        True,
                        hold or int(stream[draw + 1]),
                        draw + 1 + (hold == 0),
                        active,
                    )
                )
            for swap, placed, next_draw, new_hold in options:
                if (required is not None and placed != required) or (
                    "hold" in hint and swap != hint["hold"]
                ):
                    continue
                left = remaining
                if remaining is not None:
                    i = placed - 1
                    if not remaining[i]:
                        continue
                    left = remaining[:i] + (remaining[i] - 1,) + remaining[i + 1 :]
                next_states.add((next_draw, new_hold, left))
        states = next_states
        if not states:
            break
    return {(draw, hold) for draw, hold, _ in states}


def supply_context(seed, rng, initial, stages):
    stream = offline().piece_stream(
        rng, seed, initial["draw"] + sum(s.locks for s in stages) + 8
    )
    exits = {(initial["draw"], initial["hold"])}
    stage_exits = []
    for stage in stages:
        if stage.entry is not None:
            exits = {context for context in exits if context[1] == stage.entry["hold"]}
        exits = stage_supply(stream, exits, stage)
        if not exits:
            break
        stage_exits.append(sorted(exits))
    return dict(seed=seed, supply_compatible_stages=len(stage_exits), exits=stage_exits)


def replay(seed, initial, witness):
    """Replay the witness in the real key environment and check every effect."""
    from TetrisEnv import PieceType

    from qtris.survival.game import MatchedEnv, PressureLaw

    game = MatchedEnv(seed, PressureLaw(), witness["locks"])
    if initial["draw"]:
        game._tetrio_rng.reset()
        supply = []
        while len(supply) < initial["draw"] + 6:
            supply.extend(game._tetrio_rng.next_bag())
        draw = initial["draw"]
        game._active_piece = game._spawn_piece(supply[draw])
        game._queue = supply[draw + 1 : draw + 6]
        game._next_bag = supply[draw + 6 :] or game._tetrio_rng.next_bag()
    game._hold_piece = PieceType(initial["hold"])
    game._board[:] = (initial["board"][:, None] >> np.arange(10)) & 1
    game._vis_board[:] = game._board
    game._scorer._b2b = initial["bank"]
    game._scorer._combo = initial["combo"]
    for expected in witness["events"]:
        before = game.public()["pieces"]
        if before[:2].tolist() != [expected["active"], expected["hold"]]:
            raise RuntimeError("Witness piece stream disagrees with real play")
        result = game.play(np.asarray(expected["keys"], dtype=np.int64))
        combo = int(result.observation["b2b_combo_garbage"][1])
        observed = [result.bank, combo, result.lines, result.attack, int(result.died)]
        board = ((game._board != 0) * (1 << np.arange(10))).sum(axis=1).tolist()
        if (
            observed != expected["effects"]
            or board != expected["board"]
            or result.broke
        ):
            raise RuntimeError(
                f"Real key playback disagrees at stage {expected['stage']} lock {expected['lock']}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=53000)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument(
        "--width", type=int, default=256, help="0 retains every distinct state"
    )
    parser.add_argument("--nodes", type=int, default=250000)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--supply-only",
        action="store_true",
        help="List procedural bag/hold-compatible seeds before checking geometry",
    )
    parser.add_argument(
        "--append-template",
        type=Path,
        action="append",
        default=[],
        help="Append at a matching board and hold, carrying the real bag and counters",
    )
    args = parser.parse_args()
    if (
        args.output.exists()
        or not 1 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
    ):
        parser.error("Select a fresh output and valid seed range")
    if not (
        0 <= args.width <= 4096
        and args.nodes > 0
        and np.isfinite(args.seconds)
        and args.seconds > 0
    ):
        parser.error("Invalid width, node budget or time budget")
    template = json.loads(args.template.read_text())
    initial, stages = load_template(template)
    templates = [template]
    for path in args.append_template:
        template = json.loads(path.read_text())
        seed_state, continuation = load_template(template)
        stages.extend([replace(continuation[0], entry=seed_state), *continuation[1:]])
        templates.append(template)
    if sum(stage.locks for stage in stages) > 100:
        parser.error("Linked templates may cover at most 100 locks")
    native, rng = offline().native_modules()
    engine = None if args.supply_only else native()
    results = []
    for seed in range(args.seed, args.seed + args.games):
        if args.supply_only:
            row = supply_context(seed, rng, initial, stages)
            results.append(row)
            if row["supply_compatible_stages"] == len(stages):
                print(seed, "supply-compatible", flush=True)
            continue
        row = solve(seed, engine, rng, initial, stages, args)
        if args.verify:
            completed, prefix = row["best_completed"], row["deepest_prefix"]
            if completed["locks"]:
                replay(seed, initial, completed)
                completed["verified_real_playback"] = True
            if prefix["locks"]:
                if prefix["events"] != completed["events"]:
                    replay(seed, initial, prefix)
                prefix["verified_real_playback"] = True
        results.append(row)
        print(
            seed,
            row["status"],
            row["completed_stages"],
            row["deepest_prefix"]["locks"],
            flush=True,
        )
    with args.output.open("x") as output:
        json.dump(
            dict(
                templates=templates,
                config=dict(
                    seed=args.seed,
                    games=args.games,
                    width=args.width,
                    nodes=args.nodes,
                    seconds=args.seconds,
                    verify=args.verify,
                    supply_only=args.supply_only,
                ),
                episodes=results,
            ),
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")


if __name__ == "__main__":
    main()
