"""Search whole zero-garbage trajectories with privileged knowledge of the piece stream."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType

import numpy as np

BITS = np.array([row.bit_count() for row in range(1024)], dtype=np.uint8)
PIECES = "?IJLOSTZ"


@dataclass
class Frontier:
    boards: np.ndarray
    hold: np.ndarray
    raw: np.ndarray
    bank: np.ndarray
    combo: np.ndarray
    attack: np.ndarray
    cost: np.ndarray

    def observations(self, stream):
        previews = stream[self.raw[:, None] + np.arange(1, 6)]
        return np.column_stack((stream[self.raw], self.hold, previews))


@dataclass
class Locks:
    parents: np.ndarray
    moves: np.ndarray
    keys: np.ndarray
    clears: np.ndarray
    attack: np.ndarray
    volume: np.ndarray
    search_seconds: float


def native_modules():
    directory = Path(__file__).resolve().parents[3] / "tetrisenv/TetrisEnv"
    name = "_offline_qtris_native"
    package = ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package
    rollout = importlib.import_module(f"{name}.CSurvivalRollout")
    rng = importlib.import_module(f"{name}.TetrioRandom")
    return rollout.CSurvivalRollout, rng.TetrioRNG


def piece_stream(rng_class, seed, count):
    rng = rng_class(seed)
    return np.array(
        [piece.value for _ in range((count + 6) // 7) for piece in rng.next_bag()],
        dtype=np.int32,
    )[:count]


def template_rows():
    path = Path(__file__).with_name("pc_patterns") / "verified.json"
    if not path.exists():
        return np.empty((0, 4), dtype=np.uint16)
    mirrored = [int(f"{i:010b}"[::-1], 2) for i in range(1024)]
    result = []
    for case in json.loads(path.read_text()).values():
        events = case["events"]
        index = next(i for i, event in enumerate(events) if event["attack"] == 5)
        rows = events[index - 1]["bottom_four_masks"]
        result.extend((rows, [mirrored[row] for row in rows]))
    return np.unique(np.array(result, dtype=np.uint16).reshape(-1, 4), axis=0)


def guide_score(
    boards,
    attack,
    bank,
    combo,
    hold,
    raw,
    volume,
    height,
    cost,
    stream,
    templates,
    args,
):
    cells = args.cell_value * np.minimum(volume, args.storage_cap)
    solvent_rows = None
    if args.near_rows_weight:
        missing = 10 - BITS[boards[:, -12:]]
        solvent_rows = np.sum((missing > 0) & (missing <= 4), axis=1)
    score = attack + np.where(bank >= 4, bank, 0) + cells
    score += args.activation_weight * (bank >= 0)
    score -= args.board_penalty * cost
    score -= args.height_penalty * np.maximum(height - args.soft_height, 0) ** 2
    if solvent_rows is not None:
        score += args.near_rows_weight * np.minimum(solvent_rows, 5)
    score += args.combo_weight * np.clip(combo, 0, 5)
    score += args.pc_weight * np.where(
        (height <= 2) & (volume > 0), np.minimum(volume / 20, 1), 0
    )

    if len(templates) and args.template_weight:
        advantage = np.zeros(len(boards))
        contains_t = (hold == 6) | np.any(
            stream[raw[:, None] + np.arange(6)] == 6, axis=1
        )
        for pattern in templates:
            extra = BITS[boards[:, -4:] & (~pattern & 1023)].sum(axis=1)
            overlap = BITS[boards[:, -4:] & pattern].sum(axis=1)
            fraction = overlap / BITS[pattern].sum()
            qualifies = (height <= 4) & (extra == 0) & contains_t
            advantage = np.maximum(advantage, np.where(qualifies, fraction, 0))
        score += args.template_weight * advantage
    return score


def unique_state_order(order, boards, raw, hold, bank, combo):
    keys = np.column_stack(
        (
            boards[order],
            raw[order],
            hold[order],
            combo[order] + 1,
            np.minimum(bank[order], 4) + 1,
        )
    ).astype(np.uint16)
    width = keys.shape[1] * keys.dtype.itemsize
    blobs = np.ascontiguousarray(keys).view(np.dtype((np.void, width))).ravel()
    _, first = np.unique(blobs, return_index=True)
    return order[np.sort(first)]


def choose_states(order, width, combo, hold, volume, height, raw, stream):
    if len(order) <= width:
        return order
    cutoff = max(1, 2 * width // 3)
    selected = list(order[:cutoff])
    buckets = {
        (
            min(combo[i], 4),
            hold[i],
            min(volume[i] // 8, 16),
            height[i] // 4,
            int(stream[raw[i]] == 6),
        )
        for i in selected
    }
    picked = set(selected)
    for i in order[cutoff:]:
        key = (
            min(combo[i], 4),
            hold[i],
            min(volume[i] // 8, 16),
            height[i] // 4,
            int(stream[raw[i]] == 6),
        )
        if key in buckets:
            continue
        buckets.add(key)
        picked.add(i)
        selected.append(i)
        if len(selected) == width:
            break
    if len(selected) < width:
        selected += [i for i in order[cutoff:] if i not in picked][
            : width - len(selected)
        ]
    return np.asarray(selected, dtype=np.intp)


def expand(frontier, stream, engine, templates, args):
    start = perf_counter()
    batch = engine.enumerate(
        frontier.boards,
        frontier.observations(stream),
        frontier.bank,
        frontier.combo,
    )
    parents = np.repeat(np.arange(len(frontier.bank)), np.diff(batch.offsets))
    safe = (batch.effects[:, 4] == 0) & (batch.effects[:, 0] >= frontier.bank[parents])
    active = np.flatnonzero(safe)
    counts = {
        "enumerated": int(len(parents)),
        "known_deaths": int(np.count_nonzero(batch.effects[:, 4])),
        "living_breaks": int(np.count_nonzero(~safe & (batch.effects[:, 4] == 0))),
        "living_keeps": int(len(active)),
    }
    if not len(active):
        return None, None, counts
    parent = parents[active]
    boards = batch.boards[active]
    moves = batch.moves[active]
    after = batch.effects[active]
    hold = batch.next_pieces[active, 1]
    raw = (
        frontier.raw[parent]
        + 1
        + (moves[:, 0].astype(bool) & (frontier.hold[parent] == 0))
    )
    if not np.array_equal(batch.next_pieces[active, 0], stream[raw]):
        raise ValueError("Rollout advance disagrees with the recorded piece stream")
    bank, combo, clears, attack, _ = after.T
    total = frontier.attack[parent] + attack
    cost = batch.board_cost[active]
    volume = BITS[boards].sum(axis=1, dtype=np.int32)
    height = np.where(volume > 0, 40 - np.argmax(boards != 0, axis=1), 0)
    score = guide_score(
        boards,
        total,
        bank,
        combo,
        hold,
        raw,
        volume,
        height,
        cost,
        stream,
        templates,
        args,
    )
    order = np.lexsort((active, cost, -bank, -score))
    order = unique_state_order(order, boards, raw, hold, bank, combo)
    counts["distinct_keeps"] = len(order)
    selected = choose_states(
        order, args.width, combo, hold, volume, height, raw, stream
    )
    counts["kept"] = len(selected)
    final = Frontier(
        boards[selected],
        hold[selected],
        raw[selected],
        bank[selected],
        combo[selected],
        total[selected],
        cost[selected],
    )
    edges = Locks(
        parent[selected],
        moves[selected],
        batch.keys[active[selected]],
        clears[selected],
        attack[selected],
        volume[selected],
        perf_counter() - start,
    )
    return final, edges, counts


def classify_productive(clears, spin, before_bank, after_bank, attack, volume):
    if not clears:
        return "build", 0, False
    if volume == 0:
        name, base = f"PC{clears}", 5
    elif spin == 2:
        name, base = f"T{clears}", 2 * clears
    elif spin:
        name, base = f"mini{clears}", (0, 0, 1, 2, 4)[clears]
    else:
        name = "quad" if clears == 4 else f"ordinary{clears}"
        base = (0, 0, 1, 2, 4)[clears]
    base += before_bank >= 0
    return name, attack - base, after_bank > before_bank


def episodes(path, stream):
    frontier = path[-1][0]
    paid = frontier.attack + np.where(frontier.bank >= 4, frontier.bank, 0)
    node = int(np.lexsort((frontier.cost, -paid, -(frontier.bank >= 0).astype(int)))[0])
    events = []
    for step in range(len(path) - 1, 0, -1):
        final, locks = path[step]
        prior = path[step - 1][0]
        parent = int(locks.parents[node])
        piece_raw = int(prior.raw[parent])
        before_bank = int(prior.bank[parent])
        bank = int(final.bank[node])
        clears = int(locks.clears[node])
        attack = int(locks.attack[node])
        occupied = int(locks.volume[node])
        descriptor = locks.moves[node].tolist()
        label, uplift, difficult = classify_productive(
            clears, descriptor[4], before_bank, bank, attack, occupied
        )
        if descriptor[0]:
            piece = int(prior.hold[parent] or stream[piece_raw + 1])
        else:
            piece = int(stream[piece_raw])
        events.append(
            {
                "lock": step,
                "descriptor": descriptor,
                "keys": [int(key) for key in locks.keys[node] if key != 11],
                "active": PIECES[stream[piece_raw]],
                "hold": PIECES[prior.hold[parent]],
                "locked": PIECES[piece],
                "preview": "".join(
                    PIECES[p] for p in stream[piece_raw + 1 : piece_raw + 6]
                ),
                "initial_raw_position": piece_raw,
                "next_raw_position": int(final.raw[node]),
                "clear": label,
                "rows": clears,
                "attack": attack,
                "combo_uplift": uplift,
                "difficult": difficult,
                "bank": bank,
                "combo": int(final.combo[node]),
                "occupied": occupied,
                "post_board": final.boards[node].tolist(),
                "beam_seconds": locks.search_seconds,
            }
        )
        node = parent
    return list(reversed(events))


def summarize(events):
    final_bank = events[-1]["bank"] if events else -1
    payable = final_bank if final_bank >= 4 else 0
    count = len(events)
    attack = sum(event["attack"] for event in events)
    productive = sum(event["attack"] for event in events if event["difficult"])
    longest = run = 0
    for event in events:
        run = run + 1 if event["difficult"] else 0
        longest = max(run, longest)
    return {
        "locks": count,
        "attack": attack,
        "productive_attack": productive,
        "ending_bank": final_bank,
        "payable_ending_bank": payable,
        "total_including_bank": attack + payable,
        "total_app_including_bank": (attack + payable) / count if count else None,
        "productive_app": productive / count if count else None,
        "ending_occupied": events[-1]["occupied"] if events else 0,
        "perfect_clears": sum(event["clear"].startswith("PC") for event in events),
        "building_run_max": longest,
        "combo_uplift": sum(event["combo_uplift"] for event in events),
        "productive_combo_uplift": sum(
            event["combo_uplift"] for event in events if event["difficult"]
        ),
        "b2b_breaks": 0,
        "deaths": 0,
    }


def start_frontier():
    return Frontier(
        np.zeros((1, 40), dtype=np.uint16),
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.full(1, -1, dtype=np.int32),
        np.full(1, -1, dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        np.zeros(1, dtype=np.float32),
    )


def search(args):
    rollout_class, rng_class = native_modules()
    engine = rollout_class(max_holes=50)
    templates = template_rows()
    stream = piece_stream(rng_class, args.seed, args.steps + 8)
    frontier = start_frontier()
    path = [(frontier, None)]
    counters = []
    status = "requested_horizon"
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    for lock in range(1, args.steps + 1):
        if args.seconds and perf_counter() - started >= args.seconds:
            status = "time_limit"
            break
        frontier, locks, counts = expand(frontier, stream, engine, templates, args)
        counters.append({"lock": lock, **counts})
        if frontier is None:
            status = "no_living_preserve_in_beam"
            break
        path.append((frontier, locks))
        if args.progress and lock % args.progress == 0:
            print(
                f"{lock}/{args.steps} locks, {perf_counter() - started:.2f}s",
                flush=True,
            )
    events = episodes(path, stream)
    summary = summarize(events)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    output = {
        "method": (
            "Privileged offline trajectory search. Future draws are real for the stated "
            "TetrioRNG seed and known to every retained hypothesis through expansion. "
            "The search score bonuses for occupied cells, combo, board geometry and "
            "templates are ordering heuristics. Returned scores count only generated "
            "attack and payable ending bank."
        ),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "seconds": perf_counter() - started,
        "config": config,
        "status": status,
        "requested_horizon_completed": len(events) == args.steps,
        "summary": summary,
        "frontier_counts": counters,
        "trajectory": events,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"status": status, "seconds": output["seconds"], **summary}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--progress", type=int, default=16)
    parser.add_argument("--cell-value", type=float, default=0.2)
    parser.add_argument("--storage-cap", type=int, default=400)
    parser.add_argument("--soft-height", type=int, default=8)
    parser.add_argument("--height-penalty", type=float, default=0.0)
    parser.add_argument("--near-rows-weight", type=float, default=0.0)
    parser.add_argument("--activation-weight", type=float, default=1)
    parser.add_argument("--board-penalty", type=float, default=0.045)
    parser.add_argument("--combo-weight", type=float, default=0.4)
    parser.add_argument("--pc-weight", type=float, default=0.8)
    parser.add_argument("--template-weight", type=float, default=1.2)
    args = parser.parse_args()
    if not 0 < args.steps < 32760 or not 0 < args.width <= 8192:
        parser.error("Expected positive width <= 8192 and horizon < 32760")
    if not 0 < args.seed < 2147483647:
        parser.error("Seed must be a positive TetrioRNG state")
    values = [value for value in vars(args).values() if isinstance(value, float)]
    if args.progress < 0 or any(
        not np.isfinite(value) or value < 0 for value in values
    ):
        parser.error("Time, progress and weights must be finite and nonnegative")
    search(args)


if __name__ == "__main__":
    main()
