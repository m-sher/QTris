"""Audit avoidable preterminal pressure choices using exact QTris moves."""

import argparse
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_audit import FULL, PIECES, score, seed_draws, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import (
    COLS,
    holes,
    move_board,
    occupies_spawn_or_height,
    pending_change,
    pressure_environment,
    pressure_events,
)
from retro_reentry import load_rollout

LOOKBACK = 4
HORIZON = 16
SEARCH_SECONDS = 0.250
SEARCH_NODES = 9_000
PUBLIC_SECONDS = 0.8
VISIBLE = 24


@dataclass(frozen=True)
class Position:
    index: int
    cursor: int
    held: int
    bank: int
    combo: int
    board: tuple
    queue: tuple


@dataclass(frozen=True)
class Action:
    keys: tuple
    board: tuple
    bank: int
    combo: int
    lines: int
    attack: int


@lru_cache(maxsize=150_000)
def fast_holes(board):
    empty = [FULL ^ row for row in board]
    remainder = empty.copy()
    aired = [0] * len(board)
    work = deque((0,))
    aired[0] = empty[0]
    while work:
        r = work.popleft()
        mask = aired[r]
        while True:
            span = (mask | (mask >> 1) | (mask << 1)) & empty[r]
            if span == mask:
                break
            mask = span
        aired[r] = mask
        remainder[r] &= ~mask
        for row in (r - 1, r + 1):
            if 0 <= row < len(board):
                new = mask & remainder[row] & ~aired[row]
                if new:
                    aired[row] |= new
                    work.append(row)
    return sum(r.bit_count() for r in remainder)


def height(board):
    return len(board) - next((r for r, m in enumerate(board) if m), len(board))


def draw_at(raw, cursor, held):
    return raw[cursor], held, *raw[cursor + 1 : cursor + 6]


def consume(visible, keys):
    return (
        1 + int(keys[0] == 1 and not visible[1]),
        visible[0] if keys[0] == 1 else visible[1],
    )


def pad(keys):
    return np.asarray((*keys, *((11,) * (15 - len(keys)))), dtype=np.int64)


def after_push(board, pushed, hole):
    return board[pushed:] + (FULL ^ (1 << hole),) * pushed


def living(locked, board):
    return (
        not occupies_spawn_or_height(locked)
        and not occupies_spawn_or_height(board)
        and fast_holes(board) <= 50
    )


def exact_move(state, action, visible, arrival):
    queue = deque(state.queue)
    pressure = pending_change(queue, action.attack, action.lines, *arrival)
    pushed, hole = pressure[2:4]
    board = after_push(action.board, pushed, hole)
    advancing, held = consume(visible, action.keys)
    next_state = Position(
        state.index + 1,
        state.cursor + advancing,
        held,
        action.bank,
        action.combo,
        board,
        tuple(queue),
    )
    return next_state, not living(action.board, board), pressure


def forecast_action(board, visible, bank, combo, keys, rules):
    active, held, preview = visible[:3]
    effective = (held or preview) if keys[0] == 1 else active
    after, clears, spin, _ = move_board(board, active, effective, keys, rules)
    (next_bank, next_combo, attack), _, _ = score(
        clears, spin, bool(clears and not any(after)), bank, combo
    )
    return Action(keys, tuple(after), next_bank, next_combo, clears, attack)


def project(action, packet_lengths):
    queue = deque((n, 0) for n in packet_lengths)
    _, _, pushed, _, _ = pending_change(queue, action.attack, action.lines, 0, 0)
    future = tuple(n for n, _ in queue)
    boards = [
        after_push(action.board, pushed, col) for col in (range(10) if pushed else (0,))
    ]
    return [(b, living(action.board, b)) for b in boards], future


def infer_next(action, packet_lengths, observed, pending_after):
    # Each possible hole is tested against the board exposed by the game.
    projections, post_waves = project(action, packet_lengths)
    possible = {b for b, _ in projections if b[-VISIBLE:] == tuple(observed)}
    if len(possible) != 1:
        raise ValueError("Public history does not identify an exact board")
    arrival = pending_after - sum(post_waves)
    if not 0 <= arrival <= 4:
        raise ValueError("Public pending changes violate the pressure law")
    return possible.pop(), post_waves + ((arrival,) if arrival else ()), arrival


class Audit:
    def __init__(
        self, engine, rules, environment, game, length, chance, *, require_death=True
    ):
        self.engine = engine
        self.seed = game["seed"]
        self.events = list(pressure_events(self.seed, length, chance))
        self.raw = tuple(PIECES.index(p) for p in seed_draws(self.seed, length + 10))
        self.rules = rules
        self.env_type = environment
        self.visits = 0
        self.actions = lru_cache(maxsize=8000)(self._actions)
        self.factual, self.timeline = self.replay(game, require_death=require_death)

    def _actions(self, board, visible, bank, combo):
        values = self.engine.enumerate([board], [visible], [bank], [combo])
        return [
            Action(
                lock_keys(values.keys[i].tolist()),
                tuple(values.boards[i].tolist()),
                *map(int, values.effects[i][:4]),
            )
            for i in range(values.offsets[0], values.offsets[1])
        ]

    def visible(self, state):
        return draw_at(self.raw, state.cursor, state.held)

    def replay(self, game, *, require_death=True):
        env = self.env_type(self.seed, self.events)
        st = env._reset()
        b = (0,) * 40
        state = Position(0, 0, 0, -1, -1, b, ())
        waves = ()
        events, timeline = [], []
        for event in game["trajectory"]:
            visible = self.visible(state)
            keys = lock_keys(event["keys"])
            if (
                list(visible) != event["pieces_before"]
                or list(visible) != st.observation["pieces"].tolist()
            ):
                raise ValueError("Replay root piece queue disagrees")
            chosen = forecast_action(
                state.board, visible, state.bank, state.combo, keys, self.rules
            )
            advanced, died, pressure = exact_move(
                state, chosen, visible, self.events[state.index]
            )
            st = env._step(pad(keys))
            new_pressure = event["pressure"]
            seen_pending = int(st.observation["b2b_combo_garbage"][2])
            observed = ((st.observation["board"][..., 0] != 0) @ COLS).tolist()
            scanned, observed_waves, arrival = infer_next(
                chosen, waves, observed, seen_pending
            )
            if (
                scanned != advanced.board
                or list(advanced.board) != event["board"]
                or ((env._board != 0) @ COLS).tolist() != event["board"]
                or [chosen.bank, chosen.combo, chosen.lines, chosen.attack, int(died)]
                != event["effect"]
                or bool(env._episode_ended) != died
                or fast_holes(advanced.board) != holes(advanced.board)
                or list(self.visible(advanced)) != event["pieces_after"]
                or observed_waves != tuple(n for n, _ in advanced.queue)
                or arrival != new_pressure["incoming"]
                or (pressure[0], pressure[1], pressure[2], pressure[4])
                != tuple(
                    new_pressure[x]
                    for x in ("pending_before", "cancelled", "pushed", "pending_after")
                )
            ):
                raise ValueError(
                    "Source disagrees with independent or production replay"
                )
            events.append((state, chosen))
            timeline.append(
                {
                    "lock": state.index + 1,
                    "reason": event["decision_reason"],
                    "before_height": height(state.board),
                    "before_holes": fast_holes(state.board),
                    "public_waves_before": waves,
                    "after_height": height(advanced.board),
                    "after_holes": fast_holes(advanced.board),
                    "pressure": new_pressure,
                    "keys": keys,
                    "attack": chosen.attack,
                    "lines": chosen.lines,
                    "died": died,
                    "above_visible_before": any(state.board[:-VISIBLE]),
                }
            )
            state, waves = advanced, observed_waves
        if require_death and not game["own_death"]:
            raise ValueError("Expected a complete trace to a pressure death")
        if bool(game["own_death"]) != timeline[-1]["died"]:
            raise ValueError(
                "Terminal pressure death differs from the archived outcome"
            )
        return events, timeline

    def exact_search(self, state, goal, first=None):
        started = perf_counter()
        seen = set()
        visits = 0
        terminal = "unreachable"

        def walk(pos):
            nonlocal visits, terminal
            if pos.index == goal:
                return []
            if perf_counter() - started >= SEARCH_SECONDS or visits >= SEARCH_NODES:
                terminal = "limit"
                return None
            if pos in seen:
                return None
            seen.add(pos)
            visits += 1
            visible = self.visible(pos)
            options = (
                [first]
                if pos == state and first is not None
                else self.actions(pos.board, visible, pos.bank, pos.combo)
            )
            children = []
            for move in options:
                branch, dead, _ = exact_move(pos, move, visible, self.events[pos.index])
                if not dead:
                    children.append((move, branch))
            children.sort(
                key=lambda x: (
                    height(x[1].board),
                    fast_holes(x[1].board),
                    sum(n for n, _ in x[1].queue),
                    -x[0].attack,
                    x[0].keys,
                )
            )
            for action, child in children:
                path = walk(child)
                if path is not None:
                    return [action, *path]
                if terminal == "limit":
                    break
            return None

        path = walk(state)
        return {
            "status": "survives" if path is not None else terminal,
            "nodes": visits,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "keys": [x.keys for x in path] if path is not None else None,
        }

    def public_choices(self, board, visible, bank, combo, packets, preserve_ties=False):
        candidates = []
        for action in self.actions(board, visible, bank, combo):
            outcomes, queue = project(action, packets)
            alive, count = sum(ok for _, ok in outcomes), len(outcomes)
            breaks = int(action.bank < bank)
            shape_rank = (
                max(height(b) for b, _ in outcomes),
                max(fast_holes(b) for b, _ in outcomes),
                sum(queue),
            )
            second = (breaks, *shape_rank) if preserve_ties else (*shape_rank, breaks)
            rank = (
                -alive / count,
                *second,
                -action.attack,
                len(action.keys),
                action.keys,
            )
            candidates.append((rank, action))
        return [action for _, action in sorted(candidates, key=lambda row: row[0])]

    def public_two(self, state, factual):
        started = perf_counter()
        known = self.visible(state)
        packets = tuple(n for n, _ in state.queue)
        cache = {}
        checked = 0

        def possible_one(board, queue, visible, bank, combo):
            nonlocal checked
            identity = board, queue, visible, bank, combo
            if identity not in cache:
                certain = possible = False
                for move in self.actions(board, visible, bank, combo):
                    children, _ = project(move, queue)
                    if any(alive for _, alive in children):
                        possible = True
                    if all(alive for _, alive in children):
                        certain = True
                        break
                cache[identity] = available = (possible, certain)
                checked += 1
                return available
            return cache[identity]

        def status(first, seek_certainty):
            advance, held = consume(known, first.keys)
            raw = (known[0], *known[2:])
            remaining = raw[advance:]
            next_visible = (remaining[0], held, *remaining[1:])
            next_visible += (1,) * (7 - len(next_visible))
            branches, future = project(first, packets)
            possible_any = False
            certain_all = True
            for board, alive in branches:
                if not alive:
                    certain_all = False
                    if seek_certainty:
                        return False
                    continue
                for received in range(5):
                    if perf_counter() - started >= PUBLIC_SECONDS:
                        return None
                    later = future + ((received,) if received else ())
                    possible, certain = possible_one(
                        board, later, next_visible, first.bank, first.combo
                    )
                    possible_any |= possible
                    certain_all &= certain
                    if seek_certainty and not certain_all:
                        return False
                    if not seek_certainty and possible_any:
                        return True
            return certain_all if seek_certainty else possible_any

        factual_possible = status(factual, False)
        robust = None
        limit = False
        for action in self.public_choices(
            state.board, known, state.bank, state.combo, packets
        ):
            if action == factual:
                continue
            possible = status(action, True)
            if possible is None:
                limit = True
                break
            if possible:
                robust = action
                break
        return {
            "factual_possible_for_two_locks": factual_possible,
            "robust_alternative": robust.keys if robust else None,
            "alternative_break": bool(robust and robust.bank < state.bank),
            "projection_cases": checked,
            "limit": limit,
        }

    def play(self, start, first, length, policy=False, preserve_ties=False):
        state = start
        waves = tuple(n for n, _ in state.queue)
        observed_board = state.board
        moves = []
        for index in range(length):
            if state.index >= len(self.events):
                break
            visible = self.visible(state)
            if first is not None and index < len(first):
                action = forecast_action(
                    observed_board,
                    visible,
                    state.bank,
                    state.combo,
                    first[index],
                    self.rules,
                )
            elif policy:
                choices = self.public_choices(
                    observed_board,
                    visible,
                    state.bank,
                    state.combo,
                    waves,
                    preserve_ties,
                )
                if not choices:
                    break
                action = choices[0]
            else:
                break
            updated, died, pressure = exact_move(
                state, action, visible, self.events[state.index]
            )
            observed_board, waves, received = infer_next(
                action, waves, updated.board[-VISIBLE:], pressure[4]
            )
            if observed_board != updated.board or waves != tuple(
                n for n, _ in updated.queue
            ):
                raise ValueError(
                    "Counterfactual public tracking differs from actual effects"
                )
            moves.append(
                {
                    "lock": updated.index,
                    "keys": action.keys,
                    "board": updated.board,
                    "hold": updated.held,
                    "bank": action.bank,
                    "combo": action.combo,
                    "lines": action.lines,
                    "attack": action.attack,
                    "died": died,
                    "break": action.bank < state.bank,
                    "arrived": received,
                }
            )
            if died:
                break
            state = updated
        self.production(start, moves)
        return {"survived_locks": sum(not r["died"] for r in moves), "steps": moves}

    def production(self, start, trace):
        env = self.env_type(self.seed, self.events)
        env._reset()
        # The archived prefix is the real factual execution in this arm.
        for _, chosen in self.factual[: start.index]:
            env._step(pad(chosen.keys))
        for event in trace:
            result = env._step(pad(event["keys"]))
            bank, combo, _ = map(int, result.observation["b2b_combo_garbage"])
            if (
                ((env._board != 0) @ COLS).tolist() != list(event["board"])
                or (bank, combo) != (event["bank"], event["combo"])
                or int(result.observation["pieces"][1]) != event["hold"]
                or int(result.reward["attack"]) != event["attack"]
                or int(result.reward["clear"]) != event["lines"]
                or bool(env._episode_ended) != event["died"]
                or holes(event["board"]) != fast_holes(event["board"])
            ):
                raise ValueError("Counterfactual keys did not reproduce in production")


def one_game(audit):
    death = len(audit.factual)
    roots = []
    for i in range(max(0, death - LOOKBACK - 1), death - 1):
        state, actual = audit.factual[i]
        goal = death
        forced = audit.exact_search(state, goal, first=actual)
        free = audit.exact_search(state, goal)
        row = {
            "lock": i + 1,
            "through_original_death": death,
            "pieces_before": audit.visible(state),
            "before": state.board,
            "public_packet_lengths": [n for n, _ in state.queue],
            "factual_keys": actual.keys,
            "fixed_first": forced,
            "unrestricted": free,
            "matched_avoidable": forced["status"] == "unreachable"
            and free["status"] == "survives",
        }
        if row["matched_avoidable"]:
            row["verified_matched_escape"] = audit.play(state, free["keys"], goal - i)
        if i == death - 2:
            certificate = audit.public_two(state, actual)
            row["public_two_lock"] = certificate
            if certificate["robust_alternative"]:
                row["verified_public_escape"] = audit.play(
                    state, [certificate["robust_alternative"]], HORIZON, True
                )
                row["same_guard_after_factual"] = audit.play(
                    state, [actual.keys], HORIZON, True
                )
        roots.append(row)
    return {
        "seed": audit.seed,
        "death_lock": death,
        "timeline": audit.timeline,
        "last_preterminal_roots": roots,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a fresh report")
    blob = a.source.read_bytes()
    src = json.loads(blob)
    if src["pressure"]["chance"] != 0.15 or len(src["episodes"]) != 8:
        raise ValueError("Expected the paired 15% pressure panel")
    engine = type(load_rollout())(max_holes=None)
    rules, environment = shapes_and_kicks(), pressure_environment()
    rows = []
    for game in src["episodes"]:
        if not game["own_death"]:
            continue
        audit = Audit(
            engine, rules, environment, game, src["cap"], src["pressure"]["chance"]
        )
        game_result = one_game(audit)
        roots = game_result["last_preterminal_roots"]
        print(
            game["seed"],
            "death",
            game["locks"],
            [
                (r["lock"], r["fixed_first"]["status"], r["unrestricted"]["status"])
                for r in roots
            ],
            roots[-1]["public_two_lock"] if roots else None,
            flush=True,
        )
        rows.append(game_result)
        audit.actions.cache_clear()
    if "tensorflow" in sys.modules:
        raise RuntimeError("Offline pressure audit imported TensorFlow")
    result = {
        "source_sha256": sha256(blob).hexdigest(),
        "lookback": LOOKBACK,
        "continuation_horizon": HORIZON,
        "search_seconds": SEARCH_SECONDS,
        "search_nodes": SEARCH_NODES,
        "public_seconds": PUBLIC_SECONDS,
        "games": rows,
    }
    with a.output.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
