"""Compile exact reorderable perfect clears and measure public ten-lock coverage."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache, lru_cache
import json
from math import log1p
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from chain_frontier import offline
from retile import FULL, Layout, footprint, payable
from template_route import replay
from tsd_pc2 import PIECES, cells


LOCKS = 10
COMPLETE = (1 << LOCKS) - 1
ALL = (1 << 7) - 1
MIRROR = "?ILJOZTS"
FORMAT = "qtris-retile-pc10-v1"


def bit(piece):
    return 1 << (piece - 1)


def revealed(mask, pieces):
    for piece in pieces:
        mask = mask or ALL
        if not mask & bit(piece):
            raise ValueError("Public pieces violate seven-bag supply")
        mask ^= bit(piece)
    return mask


def encode_footprint(kind, physical):
    column = min(x for x, _ in physical)
    top = 39 - max(y for _, y in physical)
    for rotation in range(4):
        shape = cells(PIECES[kind - 1], rotation)
        row = top - min(y for y, _ in shape)
        move = 0, rotation, column, row, 0
        if set(footprint(kind, move)) == set(physical):
            return move
    raise ValueError("Unknown reflected footprint")


def layout_from_example(example, reflected):
    supply = [PIECES.index(name) + 1 for name in example["raw"]]
    events = example["witness"]["steps"]
    draw = hold = 0
    board = [0] * 40
    events_for_layout = []
    for event in events:
        move = event["move"]
        active = supply[draw]
        kind = (hold or supply[draw + 1]) if move[0] else active
        if move[0]:
            draw += int(not hold)
            hold = active
        draw += 1
        physical = footprint(kind, move)
        if reflected:
            kind = PIECES.index(MIRROR[kind]) + 1
            physical = tuple((9 - x, y) for x, y in physical)
            move = encode_footprint(kind, physical)
        for x, y in physical:
            if not (0 <= x < 10 and 0 <= y < 40) or board[y] & (1 << x):
                raise ValueError("Saved placement overlaps in replay geometry")
            board[y] |= 1 << x
        after = [row for row in board if row != FULL]
        cleared = 40 - len(after)
        if cleared != event["effects"][2]:
            raise ValueError("Saved clear count disagrees with replay geometry")
        board = after + [0] * cleared
        events_for_layout.append(
            dict(piece=kind, move=move, clears=cleared, board_rows=board.copy())
        )
    if len(events_for_layout) != LOCKS:
        raise ValueError("Expected exactly ten saved locks")
    return Layout({"locks": events_for_layout})


def compile_layout(engine, layout):
    nodes = {0: ()}
    edges = {}
    used = {0: 0}
    for _ in layout.tiles:
        roots = []
        for mask, filled in used.items():
            board, _ = layout.boards(filled)
            for kind in layout.by_kind:
                possible = layout.options(mask, filled, kind)
                if possible:
                    roots.append((mask, filled, kind, possible, board))
        next_used = {}
        for start in range(0, len(roots), 128):
            cohort = roots[start : start + 128]
            queue = [[kind, kind, 1, 2, 3, 4, 5] for _, _, kind, _, _ in cohort]
            batch = engine.enumerate(
                [state[4] for state in cohort],
                queue,
                [4] * len(cohort),
                [-1] * len(cohort),
            )
            for j, (mask, filled, kind, possible, _) in enumerate(cohort):
                choices = {}
                for slot in range(batch.offsets[j], batch.offsets[j + 1]):
                    _, rot, col, row, _ = map(int, batch.moves[slot])
                    index = possible.get((rot, col, row))
                    if index is None:
                        continue
                    bank, _, lines, base, died = map(int, batch.effects[slot])
                    if died or bank < 4 or bool(lines) != (bank == 5):
                        continue
                    dest = mask | (1 << index)
                    after = filled | layout.tiles[index].occupied
                    expected = layout.boards(after)[0]
                    if not np.array_equal(batch.boards[slot], expected):
                        raise ValueError(
                            "Permanent rows disagree with native exact lock"
                        )
                    next_used[dest] = after
                    nodes[dest] = tuple(
                        expected[next((i for i, x in enumerate(expected) if x), 40) :]
                    )
                    keys = tuple(map(int, batch.keys[slot][batch.keys[slot] != 11]))
                    for hold in (False, True):
                        if hold and len(keys) >= 15:
                            continue
                        path = (1, *keys) if hold else keys
                        entry = dest, kind, hold, lines, base, path
                        old = choices.get((dest, hold))
                        if old is None or (-base, len(path), path) < (
                            -old[4],
                            len(old[5]),
                            old[5],
                        ):
                            choices[dest, hold] = entry
                if choices:
                    edges.setdefault(mask, []).extend(choices.values())
        used = next_used

    useful = {layout.all_tiles}
    for mask in sorted(edges, key=int.bit_count, reverse=True):
        entries = [edge for edge in edges[mask] if edge[0] in useful]
        if entries:
            edges[mask] = entries
            useful.add(mask)
    return {
        "boards": {i: board for i, board in nodes.items() if i in useful},
        "edges": {i: edges[i] for i in useful if i in edges},
    }


def compile_book(args):
    rows = [json.loads(line) for line in args.source.read_text().splitlines() if line]
    rollout, _ = offline().native_modules()
    engine = rollout()
    seen = set()
    layouts = []
    for example in rows[1:]:
        if not example.get("witness"):
            continue
        for reflected in (False, True):
            layout = layout_from_example(example, reflected)
            signature = tuple(
                sorted((tile.kind, tile.occupied) for tile in layout.tiles)
            )
            if signature in seen:
                continue
            seen.add(signature)
            graph = compile_layout(engine, layout)
            if 0 in graph["edges"]:
                layouts.append(dict(seed=example["seed"], mirrored=reflected, **graph))
    if not layouts:
        raise ValueError("No native reachable layouts were compiled")
    return dict(
        format=FORMAT,
        source=str(args.source),
        discovery_seeds=[row["seed"] for row in rows[1:]],
        layouts=layouts,
    )


@dataclass(frozen=True)
class Action:
    states: tuple
    board: tuple
    keys: tuple
    held: int
    consumed: int
    lines: int
    base: int


def score_lock(bank, combo, lines, base):
    if not lines:
        return bank, -1, 0
    attack = base - int(bank < 0)
    if combo > 0:
        attack = attack * (4 + combo) // 4 if attack else int(log1p(1.25 * combo))
    return bank + 1, combo + 1, attack


class Book:
    def __init__(self, payload):
        if payload["format"] != FORMAT:
            raise ValueError("Unrecognized compiled book")
        self.layouts = payload["layouts"]
        self.roots = tuple((i, 0) for i in range(len(self.layouts)))
        self.choices = lru_cache(maxsize=50000)(self._choices)

    def done(self, states):
        return states[0][1] == COMPLETE

    def _choices(self, states, active, preview0, held):
        groups = defaultdict(set)
        keys = {}
        for layout, mask in states:
            graph = self.layouts[layout]
            for dest, piece, used_hold, rows, base, path in graph["edges"].get(
                str(mask), ()
            ):
                if used_hold:
                    if held == active or piece != (held or preview0):
                        continue
                elif piece != active:
                    continue
                board = tuple(graph["boards"][str(dest)])
                effect = (
                    board,
                    (active if used_hold else held),
                    1 + int(used_hold and not held),
                    rows,
                    base,
                )
                groups[effect].add((layout, dest))
                path = tuple(path)
                if effect not in keys or (len(path), path) < (
                    len(keys[effect]),
                    keys[effect],
                ):
                    keys[effect] = path
        return tuple(
            Action(tuple(sorted(graph)), effect[0], keys[effect], *effect[1:])
            for effect, graph in groups.items()
        )

    def best(self, stream, deadline=None):
        @cache
        def suffix(states, draw, hold, bank, combo):
            if deadline is not None and perf_counter() >= deadline:
                raise TimeoutError("Public book budget expired")
            if self.done(states):
                return payable(bank)
            best = -1
            for move in self.choices(states, stream[draw], stream[draw + 1], hold):
                new_bank, new_combo, attack = score_lock(
                    bank, combo, move.lines, move.base
                )
                following = suffix(
                    move.states, draw + move.consumed, move.held, new_bank, new_combo
                )
                if following >= 0:
                    best = max(best, following + attack)
            return best

        return suffix

    def scenario_values(
        self, states, visible, remaining, held, bank, combo, samples, salt, deadline
    ):
        """Return unadjusted completion credit under each public-compatible hypothesis."""
        rng = Random(repr((salt, states, visible, remaining, held, bank, combo)))
        actions = self.choices(states, visible[0], visible[1], held)
        values = np.full((samples, len(actions)), -1, dtype=np.int64)
        for row in values:
            if deadline is not None and perf_counter() >= deadline:
                raise TimeoutError("Public book budget expired")
            best = self.best(hypothetical(visible, remaining, rng), deadline)
            for i, action in enumerate(actions):
                after_bank, after_combo, attack = score_lock(
                    bank, combo, action.lines, action.base
                )
                suffix = best(
                    action.states, action.consumed, action.held, after_bank, after_combo
                )
                if suffix >= 0:
                    row[i] = suffix + attack
        return values


def hypothetical(known, remainder, rng):
    tail = list(known)
    bag = [piece for piece in range(1, 8) if remainder & bit(piece)]
    while len(tail) < LOCKS + 2:
        rng.shuffle(bag)
        tail.extend(bag)
        bag = list(range(1, 8))
    return tuple(tail)


def choose(
    book,
    states,
    visible,
    remaining,
    held,
    bank,
    combo,
    samples,
    salt,
    target,
    earned,
    starting_bank,
    *,
    deadline=None,
):
    if deadline is not None and perf_counter() >= deadline:
        raise TimeoutError("Public book budget expired")
    actions = book.choices(states, visible[0], visible[1], held)
    if not actions:
        return None
    values = book.scenario_values(
        states, visible, remaining, held, bank, combo, samples, salt, deadline
    )
    complete = values >= 0
    credit = values + earned - payable(starting_bank)
    ranks = zip(
        ((credit >= target) & complete).sum(axis=0),
        complete.sum(axis=0),
        np.where(complete, credit, 0).sum(axis=0),
        strict=True,
    )
    index, rank = max(
        enumerate(ranks),
        key=lambda item: (
            item[1],
            -len(actions[item[0]].keys),
            tuple(-key for key in actions[item[0]].keys),
        ),
    )
    return (actions[index], *map(int, rank[:2])) if rank[1] else None


def play(book, stream, draw, hold, initial_bank, combo, args):
    bank = initial_bank
    mask = revealed(0, stream[: draw + 6])
    states = book.roots
    events = []
    warm_bank = 4 if initial_bank < 0 else initial_bank
    cold_bank = -1
    warm_combo = cold_combo = combo
    realized = warm = cold = 0
    for lock in range(LOCKS):
        visible = tuple(stream[draw : draw + 6])
        decision = choose(
            book,
            states,
            visible,
            mask,
            hold,
            bank,
            combo,
            args.samples,
            args.salt,
            args.target,
            realized,
            initial_bank,
        )
        if decision is None:
            break
        action, target_hypotheses, complete_hypotheses = decision
        bank, combo, attack = score_lock(bank, combo, action.lines, action.base)
        warm_bank, warm_combo, w = score_lock(
            warm_bank, warm_combo, action.lines, action.base
        )
        cold_bank, cold_combo, c = score_lock(
            cold_bank, cold_combo, action.lines, action.base
        )
        realized += attack
        warm += w
        cold += c
        events.append(
            dict(
                stage="retro",
                lock=lock + 1,
                active=visible[0],
                hold=hold,
                preview=visible[1:],
                keys=action.keys,
                remainder_mask=mask,
                target_hypotheses=target_hypotheses,
                completion_hypotheses=complete_hypotheses,
                effects=[bank, combo, action.lines, attack, 0],
                board=[0] * (40 - len(action.board)) + list(action.board),
            )
        )
        states, hold = action.states, action.held
        mask = revealed(mask, stream[draw + 6 : draw + 6 + action.consumed])
        draw += action.consumed
    done = len(events) == LOCKS
    if done and any(events[-1]["board"]):
        raise RuntimeError("Book failed to return to empty")
    return dict(
        locks=len(events),
        complete=done,
        credit=realized + payable(bank) - payable(initial_bank) if done else None,
        warm_credit=warm + payable(warm_bank) - payable(max(initial_bank, 4))
        if done
        else None,
        cold_credit=cold + payable(cold_bank) if done else None,
        held=hold,
        draw=draw,
        bank=bank,
        combo=combo,
        attack=realized,
        events=events,
    )


def evaluate(args):
    payload = json.loads(args.book.read_text())
    book = load_book(payload, merged=args.merged)
    _, rng = offline().native_modules()
    random = Random(args.seed)
    train = set(payload["discovery_seeds"])
    test = []
    while len(test) < args.games:
        seed = random.randrange(1, 2147483647)
        if seed not in train and seed not in test:
            test.append(seed)
    results = {}
    for mode in ("cold_reset", "warm_empty_hold", "occupied_hold"):
        counts = Counter()
        games = []
        for seed in test:
            stream = tuple(
                map(int, offline().piece_stream(rng, seed, 100 + 11 * args.cycles))
            )
            if mode == "occupied_hold":
                draw = 5 * random.randrange(1, 15) + 1
                hold = random.choice(stream[:draw])
                combo = 0
            else:
                draw = hold = 0
                combo = -1
            bank = -1 if mode == "cold_reset" else 4
            ceiling = book.best(stream)(book.roots, draw, hold, bank, combo)
            if ceiling >= 0:
                ceiling -= payable(bank)
            plan = play(book, stream, draw, hold, bank, combo, args)
            counts["offline_completions"] += ceiling >= 0
            counts["offline_at_target"] += ceiling >= args.target
            counts["entered"] += plan["locks"] > 0
            counts["public_completions"] += plan["complete"]
            counts["public_at_target"] += (
                plan["complete"] and plan["credit"] >= args.target
            )
            if args.verify and plan["complete"]:
                replay(
                    seed,
                    dict(
                        draw=draw,
                        hold=hold,
                        bank=bank,
                        combo=combo,
                        board=np.zeros(40, np.uint16),
                    ),
                    plan,
                )
                counts["real_key_replays"] += 1
            if mode == "cold_reset" and plan["complete"] and args.cycles > 1:
                chain = [plan]
                aborted = None
                for _ in range(args.cycles - 1):
                    previous = chain[-1]
                    next_cycle = play(
                        book,
                        stream,
                        previous["draw"],
                        previous["held"],
                        previous["bank"],
                        previous["combo"],
                        args,
                    )
                    if not next_cycle["complete"]:
                        aborted = next_cycle
                        break
                    chain.append(next_cycle)
                count = len(chain)
                counts[f"reset_completed_{count}_consecutive_cycles"] += 1
                attack = sum(cycle["attack"] for cycle in chain)
                stops = aborted["locks"] if aborted is not None else 0
                last_bank = (
                    aborted["bank"] if aborted is not None else chain[-1]["bank"]
                )
                all_attack = attack + (aborted["attack"] if aborted is not None else 0)
                plan["reset_chain"] = dict(
                    cycles=count,
                    completed_locks=count * LOCKS,
                    aborted_next_locks=stops,
                    attack=attack,
                    bank=chain[-1]["bank"],
                    empty_prefix_app=(attack + payable(chain[-1]["bank"]))
                    / (count * LOCKS),
                    attempted_prefix_app=(all_attack + payable(last_bank))
                    / (count * LOCKS + stops),
                )
                if args.verify and count > 1:
                    events = [event for cycle in chain for event in cycle["events"]]
                    replay(
                        seed,
                        dict(
                            draw=0,
                            hold=0,
                            bank=-1,
                            combo=-1,
                            board=np.zeros(40, np.uint16),
                        ),
                        dict(events=events, locks=count * LOCKS),
                    )
                    counts["real_key_chain_replays"] += 1
            games.append(
                dict(
                    seed=seed,
                    initial_draw=draw,
                    initial_hold=hold,
                    ceiling=ceiling,
                    **plan,
                )
            )
        results[mode] = dict(counts=counts, games=games)
    report = dict(
        discovery_seeds=len(train),
        sampled_seeds=test,
        n_layouts=len(book.layouts),
        completion_target=args.target,
        hypotheses_per_decision=args.samples,
        verified_completed_keys=args.verify,
        results=results,
    )
    if args.merged:
        report["merged_graph"] = book.stats()
    return report


def load_book(payload, *, merged=False):
    if merged:
        from retro_merge import MergedBook

        return MergedBook(payload)
    return Book(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("compile")
    build.add_argument("source", type=Path)
    build.add_argument("output", type=Path)
    run = commands.add_parser("evaluate")
    run.add_argument("book", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--games", type=int, default=128)
    run.add_argument("--samples", type=int, default=16)
    run.add_argument("--seed", type=int, default=61500)
    run.add_argument("--salt", type=int, default=0)
    run.add_argument("--target", type=int, default=12)
    run.add_argument("--cycles", type=int, default=3)
    run.add_argument("--verify", action="store_true")
    run.add_argument("--merged", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh output")
    if (
        args.command == "evaluate"
        and min(args.games, args.target, args.samples, args.cycles) < 1
    ):
        parser.error("Expected positive games, target and hypotheses")
    start = perf_counter()
    result = compile_book(args) if args.command == "compile" else evaluate(args)
    result["seconds"] = perf_counter() - start
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print("elapsed", round(result["seconds"], 3))
    if args.command == "compile":
        print("layouts", len(result["layouts"]))
    else:
        print(
            json.dumps({name: arm["counts"] for name, arm in result["results"].items()})
        )


if __name__ == "__main__":
    main()
