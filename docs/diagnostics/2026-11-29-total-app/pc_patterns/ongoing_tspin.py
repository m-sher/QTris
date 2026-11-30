"""Compare a public-preview beam with and without full T-spin setup guidance."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from TetrisEnv.CSurvivalRollout import CSurvivalRollout

from qtris.survival.game import MatchedEnv, PressureLaw, surge_potential

T = 6
FULL_SPIN = 2
COLS = 10
ROWS = 40
FULL_ROW = (1 << COLS) - 1
BITS = np.array([row.bit_count() for row in range(1 << COLS)], dtype=np.int8)
T_ROWS = ((2, 7, 0), (2, 6, 2), (0, 7, 2), (2, 3, 2))
CORNERS = ((0, 0), (0, 2), (2, 2), (2, 0))


@cache
def templates():
    """Build every horizontal translation and mirrored pose in the bottom 14 rows."""
    tile_rows, tile_masks, corners_y, corners_x, walls = [], [], [], [], []
    for rot, masks in enumerate(T_ROWS):
        for top in range(ROWS - 14, ROWS):
            for left in range(-1, COLS - 1):
                shifted = tuple(
                    row << left if left >= 0 else row >> -left for row in masks
                )
                if (
                    sum(row.bit_count() for row in shifted) != 4
                    or any(row > FULL_ROW for row in shifted)
                    or any(mask and top + i >= ROWS for i, mask in enumerate(masks))
                ):
                    continue
                tile_rows.append([min(top + i, ROWS - 1) for i in range(3)])
                tile_masks.append(shifted)
                ordered = [CORNERS[(rot + i) % 4] for i in range(4)]
                xy = [(top + row, left + col) for row, col in ordered]
                corners_y.append([min(row, ROWS - 1) for row, _ in xy])
                corners_x.append([1 << min(max(col, 0), COLS - 1) for _, col in xy])
                walls.append([row >= ROWS or not 0 <= col < COLS for row, col in xy])
    return tuple(
        np.asarray(rows)
        for rows in (tile_rows, tile_masks, corners_y, corners_x, walls)
    )


def motif_score(boards):
    """Score uncovered T footprints with supporting corners and nearly full rows."""
    tile_rows, tile_masks, corner_rows, corner_bits, wall = templates()
    rows = boards[:, tile_rows]
    open_tile = ~(rows & tile_masks).any(axis=2)
    corners = ((boards[:, corner_rows] & corner_bits) != 0) | wall
    front = corners[:, :, :2].sum(axis=2)
    total = corners.sum(axis=2)
    supported = np.where((front == 2) & (total >= 3), 1.0, 0.3)
    supported *= (front >= 1) & (total >= 2) & open_tile
    deficits = np.where(tile_masks != 0, COLS - BITS[rows | tile_masks], COLS)
    deficits.sort(axis=2)
    single = 0.4 * np.maximum(0, 1 - deficits[:, :, 0] / 2)
    double = np.maximum(0, 2 - deficits[:, :, :2].sum(axis=2) / 2)
    triple = (deficits[:, :, 2] == 0) * 0.75
    return (supported * np.maximum(single, double + triple)).max(axis=1)


@dataclass(frozen=True)
class Action:
    keys: np.ndarray
    board: np.ndarray
    effects: tuple[int, ...]
    move: tuple[int, ...]


@dataclass(frozen=True)
class State:
    board: np.ndarray
    cursor: int
    hold: int
    bank: int
    combo: int
    attack: int
    first: Action | None


class Planner:
    def __init__(self, args, template_weight):
        self.args = args
        self.template_weight = template_weight
        self.engine = CSurvivalRollout()
        self.board = np.zeros(ROWS, dtype=np.uint16)

    def choose(self, visible, pieces, bank, combo):
        """Choose the first exact key buffer using only the current public preview."""
        start = perf_counter()
        stop = start + self.args.ms_per_lock / 1000
        packed = ((visible[..., 0] != 0) * (1 << np.arange(COLS))).sum(axis=1)
        if not np.array_equal(self.board[-24:], packed):
            raise RuntimeError("Public board differs from the planner's own playback")

        stream = [int(pieces[0]), *map(int, pieces[2:])]
        states = [State(self.board, 0, int(pieces[1]), bank, combo, 0, None)]
        explored = depth = 0
        for level in range(self.args.depth):
            if level and perf_counter() >= stop:
                break
            next_states, count = self.expand(states, stream, bank)
            explored += count
            if not next_states:
                break
            states = next_states
            depth = level + 1
            if states[0].first.effects[-1] or states[0].first.effects[0] < bank:
                break
        action = states[0].first
        if action is not None:
            self.board = action.board
        return action, depth, explored, (perf_counter() - start) * 1000

    def expand(self, states, stream, opening_bank):
        observations = []
        for state in states:
            upcoming = stream[state.cursor :]
            if not upcoming or (not state.hold and len(upcoming) < 2):
                raise RuntimeError("Search tried to play an unrevealed piece")
            previews = upcoming[1:]
            # Only the first preview can affect a simulated lock via an empty hold.
            padded = previews + [upcoming[0]] * (5 - len(previews))
            observations.append([upcoming[0], state.hold, *padded])
        banks = np.asarray([state.bank for state in states])
        batch = self.engine.enumerate(
            [state.board for state in states],
            observations,
            banks,
            [state.combo for state in states],
        )
        count = len(batch.moves)
        parent = np.repeat(np.arange(len(states)), np.diff(batch.offsets))
        after_bank, after_combo, _, attack, died = batch.effects.T
        indices = np.flatnonzero((died == 0) & (after_bank >= banks[parent]))
        root = states[0].first is None
        if not len(indices):
            if not root or not count:
                return [], count
            chosen = np.lexsort((batch.board_cost, -after_bank, died))[0]
            return [self.child(states[0], batch, chosen)], count

        previous = parent[indices]
        gross = (
            np.asarray([state.attack for state in states])[previous] + attack[indices]
        )
        board = batch.boards[indices]
        cells = BITS[board].sum(axis=1)
        progress = gross + after_bank[indices] - opening_bank
        score = (
            progress
            + 0.15 * cells
            - 0.09 * batch.board_cost[indices]
            + 0.3 * np.clip(after_combo[indices] + 1, 0, 4)
        )
        activated = after_bank[indices] >= 0
        order = np.lexsort((indices, -score, ~activated))
        if self.template_weight:
            front = order[: 4 * self.args.width]
            cursors = np.asarray([state.cursor for state in states])[previous[front]]
            old_hold = np.asarray([state.hold for state in states])[previous[front]]
            next_hold = batch.next_pieces[indices[front], 1]
            next_cursor = (
                cursors + 1 + ((old_hold == 0) & (batch.moves[indices[front], 0] != 0))
            )
            t_available = (next_hold == T) | np.asarray(
                [T in stream[i:] for i in next_cursor]
            )
            score[front] += (
                self.template_weight * motif_score(board[front]) * t_available
            )
            order = np.lexsort((indices, -score, ~activated))

        kept, seen = [], set()
        for j in order:
            i = indices[j]
            state = self.child(states[parent[i]], batch, i)
            signature = (
                state.board.tobytes(),
                state.cursor,
                state.hold,
                state.bank,
                state.combo,
            )
            if signature in seen:
                continue
            seen.add(signature)
            kept.append(state)
            if len(kept) >= self.args.width:
                break
        return kept, count

    @staticmethod
    def child(parent, batch, i):
        move = tuple(map(int, batch.moves[i]))
        effects = tuple(map(int, batch.effects[i]))
        first = parent.first or Action(
            batch.keys[i].astype(np.int64), batch.boards[i], effects, move
        )
        return State(
            batch.boards[i],
            parent.cursor + 1 + bool(move[0] and not parent.hold),
            int(batch.next_pieces[i, 1]),
            effects[0],
            effects[1],
            parent.attack + effects[3],
            first,
        )


def play(args, seed, weight):
    planner = Planner(args, weight)
    game = MatchedEnv(seed, PressureLaw(), args.locks)
    observation = game.public()
    events, durations = [], []
    for _ in range(args.locks):
        bank, combo, _ = map(int, observation["b2b_combo_garbage"])
        action, depth, explored, elapsed = planner.choose(
            observation["board"], observation["pieces"], bank, combo
        )
        durations.append(elapsed)
        if action is None:
            break
        result = game.play(action.keys)
        observation = result.observation
        observed = (
            result.bank,
            int(observation["b2b_combo_garbage"][1]),
            result.lines,
            result.attack,
            int(result.died),
        )
        actual_board = (
            (observation["board"][..., 0] != 0) * (1 << np.arange(COLS))
        ).sum(axis=1)
        if observed != action.effects or not np.array_equal(
            actual_board, action.board[-24:]
        ):
            raise RuntimeError("Planned key buffer failed exact playback parity")
        events.append(
            dict(
                attack=result.attack,
                productive=result.productive,
                bank=result.bank,
                clear=result.lines,
                broke=result.broke,
                died=result.died,
                combo_uplift=result.combo_uplift,
                spin=action.move[4],
                perfect=result.lines > 0 and not action.board.any(),
                occupied=int(BITS[action.board].sum()),
                searched_depth=depth,
                explored=explored,
                keys=action.keys.tolist(),
            )
        )
        if result.died:
            break

    locks = len(events)
    realized = sum(e["attack"] for e in events)
    died = bool(events and events[-1]["died"])
    bank = events[-1]["bank"] if events else -1
    ending = surge_potential(bank) if not died else 0
    late = events[-35:]
    opening = events[-36] if locks > 35 else None
    late_initial_cells = opening["occupied"] if opening else 0
    late_final_cells = events[-1]["occupied"] if events else 0
    late_debt = max(late_initial_cells - late_final_cells, 0)
    late_credit = (
        sum(e["attack"] for e in late)
        + ending
        - (surge_potential(opening["bank"]) if opening else 0)
    )
    motifs = Counter(
        f"full_t{e['clear']}" for e in events if e["spin"] == FULL_SPIN and e["clear"]
    )
    return dict(
        seed=seed,
        template_weight=weight,
        locks=locks,
        died=died,
        reached_cap=locks == args.locks and not died,
        breaks=sum(e["broke"] for e in events),
        terminal_bank=bank,
        realized_attack=realized,
        cashable_ending_bank=ending,
        total_app=(realized + ending) / locks if locks else None,
        productive_app=sum(e["productive"] for e in events) / locks if locks else None,
        combo_uplift=sum(e["combo_uplift"] for e in events),
        perfect_clears=sum(e["perfect"] for e in events),
        full_t_clears=dict(motifs),
        late_locks=len(late),
        late_total_app=late_credit / len(late) if late else None,
        late_total_app_charging_initial_cells=late_credit / (len(late) + late_debt / 4)
        if late
        else None,
        late_starting_cells=late_initial_cells,
        late_ending_cells=late_final_cells,
        depth_histogram=dict(Counter(e["searched_depth"] for e in events)),
        max_decision_ms=max(durations, default=0),
        max_actions_explored=max((e["explored"] for e in events), default=0),
        measured_over_100ms=sum(ms > 100 for ms in durations),
        events=events,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=52600)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--locks", type=int, default=96)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--template-weight", type=float, default=2.0)
    parser.add_argument("--ms-per-lock", type=float, default=35.0)
    args = parser.parse_args()
    if args.output.exists() or args.seed < 1 or args.seed + args.games > 2**31 - 1:
        parser.error("Select a fresh output and a valid seed range")
    if not (
        1 <= args.games <= 32
        and 1 <= args.locks <= 1024
        and 1 <= args.width <= 64
        and 1 <= args.depth <= 5
    ):
        parser.error("Invalid beam or episode bounds")
    if (
        not np.isfinite([args.template_weight, args.ms_per_lock]).all()
        or min(args.template_weight, args.ms_per_lock) <= 0
    ):
        parser.error("Template weight and time limit must be positive and finite")
    results = []
    for seed in range(args.seed, args.seed + args.games):
        for weight in (0.0, args.template_weight):
            row = play(args, seed, weight)
            results.append(row)
            print(
                seed,
                weight,
                row["locks"],
                row["total_app"],
                row["full_t_clears"],
                flush=True,
            )
    with args.output.open("x") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
