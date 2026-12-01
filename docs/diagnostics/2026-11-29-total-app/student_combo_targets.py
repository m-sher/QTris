"""Audit and search public three-clear paid combos on saved student trajectories."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

from offline_frontier import native_modules


PATTERNS = Path(__file__).parent / "pc_patterns"
sys.path.insert(0, str(PATTERNS))
chain_audit = import_module("chain_audit")
landing, payable, score = chain_audit.landing, chain_audit.payable, chain_audit.score
seed_draws, shapes_and_kicks = chain_audit.seed_draws, chain_audit.shapes_and_kicks


EMPTY = (0,) * 40
NAMES = "?IJLOSTZ"


@dataclass(frozen=True)
class Step:
    board: tuple
    effects: tuple
    keys: tuple
    draw: int
    hold: int
    spin: int
    uplift: int

    @property
    def bank(self):
        return self.effects[0]

    @property
    def combo(self):
        return self.effects[1]

    @property
    def lines(self):
        return self.effects[2]

    @property
    def attack(self):
        return self.effects[3]


def replay_step(board, raw, draw, hold, bank, combo, keys, rules):
    active = raw[draw]
    swap = keys[0] == 1
    if swap and active == hold:
        raise ValueError("The chosen keys attempt a redundant hold")
    piece = (hold or raw[draw + 1]) if swap else active
    desc, cells = landing(board, piece, keys[int(swap) :], rules)
    placed = list(board)
    for row, col in cells:
        placed[row] |= 1 << col
    compacted = [r for r in placed if r != 1023]
    lines = 40 - len(compacted)
    after = (0,) * lines + tuple(compacted)
    (new_bank, new_combo, attack), base, difficult = score(
        lines,
        desc[-1],
        not any(after),
        bank,
        combo,
    )
    return Step(
        after,
        (new_bank, new_combo, lines, attack, 0),
        keys,
        draw + 1 + int(swap and not hold),
        active if swap else hold,
        desc[-1],
        attack - base if difficult else 0,
    )


def input_games(path):
    if path.suffix == ".gz":
        game = json.loads(gzip.decompress(path.read_bytes()))
        if game["category"] != "attention":
            raise ValueError("Expected an attention replay in the gallery")
        frames = game["frames"]
        events = [
            dict(
                keys=next_frame["keys"],
                pieces_before=prior["pieces"],
                pieces_after=next_frame["pieces"],
                board=[
                    sum((char != "0") << x for x, char in enumerate(row))
                    for row in next_frame["rows"]
                ],
                effect=[
                    next_frame["bank"],
                    next_frame["combo"],
                    next_frame["lines"],
                    next_frame["last_attack"],
                    int(game["died"] and i == len(frames) - 2),
                ],
            )
            for i, (prior, next_frame) in enumerate(zip(frames, frames[1:]))
        ]
        yield game["seed"], events
        return
    data = json.loads(path.read_text())
    for game in data.get("trajectories", data.get("episodes", [data])):
        yield game["seed"], game["trajectory"]


def known_games(sources, rules):
    for path in sources:
        digest = sha256(path.read_bytes()).hexdigest()
        for seed, events in input_games(path):
            raw = tuple(map(NAMES.index, seed_draws(seed, len(events) + 10)))
            original = Step(EMPTY, (-1, -1, 0, 0, 0), (), 0, 0, 0, 0)
            trace = [original]
            for event in events:
                old = trace[-1]
                draw, hold, bank, combo = old.draw, old.hold, old.bank, old.combo
                assert event["pieces_before"] == [
                    raw[draw],
                    hold,
                    *raw[draw + 1 : draw + 6],
                ]
                keys = tuple(event["keys"][: event["keys"].index(10) + 1])
                step = replay_step(old.board, raw, draw, hold, bank, combo, keys, rules)
                assert step.effects[:4] == tuple(event["effect"][:4])
                assert step.board[-len(event["board"]) :] == tuple(event["board"])
                assert event["pieces_after"] == [
                    raw[step.draw],
                    step.hold,
                    *raw[step.draw + 1 : step.draw + 6],
                ]
                if event["effect"][4]:
                    step = Step(
                        step.board,
                        (*step.effects[:4], 1),
                        step.keys,
                        step.draw,
                        step.hold,
                        step.spin,
                        step.uplift,
                    )
                trace.append(step)
            yield path.name, digest, seed, raw, trace


def public_at(raw, root, base_draw):
    cursor = root.draw - base_draw
    known = raw[cursor : cursor + 6]
    if not known:
        raise ValueError("Search would consume a piece outside the public horizon")
    return [known[0], root.hold, *known[1:], *([1] * (6 - len(known)))]


def evaluate(engine, frontier, public, origin):
    queues = [public_at(public, path[-1], origin.draw) for path in frontier]
    return queues, engine.enumerate(
        [path[-1].board for path in frontier],
        queues,
        [path[-1].bank for path in frontier],
        [path[-1].combo for path in frontier],
    )


def read_native(batch, i, before, active):
    bank, combo, rows, attack, died = map(int, batch.effects[i])
    board = tuple(map(int, batch.boards[i]))
    swap, _, _, _, spin = map(int, batch.moves[i])
    keys = tuple(int(k) for k in batch.keys[i] if k != 11)
    expected, base, difficult = score(
        rows, spin, not any(board), before.bank, before.combo
    )
    assert expected == (bank, combo, attack)
    return Step(
        board,
        (bank, combo, rows, attack, died),
        keys,
        before.draw + 1 + int(swap and not before.hold),
        active if swap else before.hold,
        spin,
        attack - base if difficult else 0,
    )


def fingerprint(step):
    return step.board, step.effects, step.draw, step.hold


def occupied(board):
    return sum(r.bit_count() for r in board)


def board_shape(board):
    heights = [
        next((40 - i for i, rows in enumerate(board) if rows & (1 << col)), 0)
        for col in range(10)
    ]
    return max(heights), sum(heights) - occupied(board)


def outcome(origin, plan):
    amounts = sum(step.attack for step in plan)
    edge = plan[-1]
    net = (payable(edge.bank) if not edge.effects[-1] else 0) - payable(origin.bank)
    productive = 0
    for prior, state in zip((origin, *plan[:-1]), plan, strict=True):
        productive += state.attack if state.bank > prior.bank else 0
    rows = sum(step.lines for step in plan)
    credit = amounts + net
    spent = max(0, occupied(origin.board) - occupied(edge.board))
    height, holes = board_shape(edge.board)
    return dict(
        locks=len(plan),
        rows=rows,
        attack=amounts,
        productive=productive,
        net_payable=net,
        total=credit,
        margin=credit - 2 * rows,
        productive_margin=productive - 2 * rows,
        debt_adjusted_total_app=credit / (len(plan) + spent / 4),
        height=height,
        holes=holes,
        uplift=sum(step.uplift for step in plan),
        stayed_live=not any(step.effects[-1] for step in plan),
        bank_preserved=all(
            right.bank >= left.bank
            for left, right in zip((origin, *plan[:-1]), plan, strict=True)
        ),
        first_lock_keys=plan[0].keys,
    )


def future_material(public, origin, step, needed):
    stock = occupied(step.board)
    remaining = len(public) - (step.draw - origin.draw)
    return needed <= remaining and stock + 4 * needed >= 10 * needed


def search(engine, origin, public, observed, max_setup, max_starts, *, min_setup=0):
    """Find three or four consecutive clears after the permitted build moves."""
    frontier = [(origin,)]
    results = defaultdict(list)
    stats = Counter()
    for depth in range(1, max_setup + 5):
        next_states = {}
        queries = [
            path for path in frontier if path[-1].draw - origin.draw < len(public)
        ]
        if not queries:
            break
        stats["expanded"] += len(queries)
        queues, batch = evaluate(engine, queries, public, origin)
        for j, path in enumerate(queries):
            before = path[-1]
            count = sum(step.lines > 0 for step in path[1:])
            setup = depth - 1 - count
            first, last = batch.offsets[j : j + 2]
            slots = np.arange(first, last)
            ids = slots[
                (batch.effects[slots, 4] == 0)
                & (batch.effects[slots, 0] >= before.bank)
            ]
            for i in ids:
                swap = bool(batch.moves[i, 0])
                if before.draw - origin.draw + int(swap and not before.hold) >= len(
                    public
                ):
                    continue
                lines = int(batch.effects[i, 2])
                if lines and setup < min_setup:
                    continue
                if not lines and (count or setup >= max_setup):
                    continue
                child = read_native(batch, i, before, queues[j][0])
                row = (*path, child)
                new_count = count + bool(lines)
                if lines:
                    stats[f"legal_clear_{new_count}"] += 1
                if new_count >= 3:
                    stats["triples" if new_count == 3 else "four_clear_runs"] += 1
                    if any(step.uplift for step in row[1:]):
                        stats["paid_runs"] += 1
                    results[depth].append(row[1:])
                if new_count == 4 or depth >= max_setup + 4:
                    continue
                remaining_clears = max(3 - new_count, int(new_count == 3))
                if not future_material(public, origin, child, remaining_clears):
                    continue
                signature = (
                    fingerprint(row[1]),
                    child.board,
                    child.draw,
                    child.hold,
                    child.bank,
                    child.combo,
                    new_count,
                    any(step.uplift for step in row[1:]),
                )
                existing = next_states.get(signature)
                prepared_rows = sum(
                    max(0, r.bit_count() - 6) ** 2 for r in child.board[-8:]
                )
                ranking = (
                    new_count,
                    sum(step.attack for step in row),
                    prepared_rows,
                    -float(batch.board_cost[i]),
                )
                if existing is None or ranking > existing[0]:
                    next_states[signature] = ranking, row
        exact, bounded = [], []
        for ranking, path in next_states.values():
            (exact if depth - ranking[0] <= 1 else bounded).append((ranking, path))
        if len(bounded) > max_starts:
            stats["truncated_layers"] += 1
            bounded.sort(key=lambda item: item[0], reverse=True)
        frontier = [path for _, path in (*exact, *bounded[:max_starts])]
    winners = []
    for depth, plans in sorted(results.items()):
        baseline = outcome(origin, observed[:depth])
        best = {}
        for plan in plans:
            metrics = outcome(origin, plan)
            equal_rows = metrics["rows"] == baseline["rows"]
            safe_shape = (
                metrics["height"] <= baseline["height"]
                and metrics["holes"] <= baseline["holes"]
            )
            paid = bool(metrics["uplift"])
            if (
                not paid
                and metrics["productive_margin"] <= baseline["productive_margin"]
            ):
                continue
            rank = (
                equal_rows
                and safe_shape
                and metrics["productive"] > baseline["productive"],
                metrics["margin"],
                metrics["productive_margin"],
                metrics["uplift"],
                -metrics["height"],
                -metrics["holes"],
            )
            matched = fingerprint(plan[0]) == fingerprint(observed[0])
            key = ("factual_first" if matched else "alternative"), paid
            current = best.get(key)
            if current is None or rank > current[0]:
                best[key] = rank, plan, metrics
        for (option_type, paid), (rank, plan, metrics) in best.items():
            winners.append(
                dict(
                    kind=option_type,
                    paid=paid,
                    control=baseline,
                    alternative=metrics,
                    same_draw_advance=plan[-1].draw == observed[depth - 1].draw,
                    equal_rows_safe_productive_gain=bool(
                        rank[0]
                        and baseline["stayed_live"]
                        and baseline["bank_preserved"]
                    ),
                    path=plan,
                )
            )
    return stats, winners


def third(engine, trace, raw, rules):
    witnesses, totals = [], Counter()
    for i, (root, actual) in enumerate(zip(trace, trace[1:])):
        if root.bank < 0 or root.combo != 1:
            continue
        totals["actual_third_turns"] += 1
        queue = public_at(raw, root, 0)
        totals["T_available_third"] += 6 in queue[:2]
        totals["I_available_third"] += 1 in queue[:2]
        batch = engine.enumerate([root.board], [queue], [root.bank], [root.combo])
        effects = batch.effects
        possible = np.flatnonzero((effects[:, 4] == 0) & (effects[:, 0] > root.bank))
        payable_slots = []
        for slot in possible:
            edge = read_native(batch, slot, root, queue[0])
            if edge.uplift:
                payable_slots.append(edge)
        totals["any_difficult_third"] += bool(len(possible))
        totals["any_paid_third"] += bool(payable_slots)
        totals["actual_difficult_third"] += actual.bank > root.bank
        totals["actual_paid_third"] += bool(actual.uplift)
        if payable_slots:
            best = max(payable_slots, key=lambda s: (s.attack - 2 * s.lines, s.attack))
            verified = encode(root, (queue[0], *queue[2:]), (best,), rules)
            witnesses.append(
                dict(
                    lock=i + 1,
                    board=root.board,
                    bank=root.bank,
                    combo=root.combo,
                    public=queue,
                    choice_keys=actual.keys,
                    alternative_keys=best.keys,
                    alternative_effect=best.effects,
                    actual_effect=actual.effects,
                    path=verified,
                )
            )
    return totals, witnesses


def selected_roots(trace, count, max_setup):
    observed_horizon = min(6, max_setup + 4)
    eligible = [
        i
        for i in range(1, len(trace) - observed_horizon)
        if trace[i].bank >= 0 and occupied(trace[i].board) >= 30 - 4 * (max_setup + 3)
    ]
    order = sorted(
        eligible,
        key=lambda i: (
            40 - board_shape(trace[i].board)[0],
            sum(1 for r in trace[i].board if 7 <= r.bit_count() <= 9),
        ),
        reverse=True,
    )
    seeded = Random(20261130)
    after_clear = [i for i in eligible if trace[i].combo >= 0]
    half = count // 2
    if trace[-1].effects[-1]:
        last_clear = max((i for i in eligible if trace[i].lines), default=0)
        landmarks = [i for i in eligible if last_clear <= i < last_clear + 24][::4]
    else:
        landmarks = []
    selected = dict.fromkeys(landmarks[:half], "pre-death drought")
    prior_runs = [
        i for i in eligible if trace[i].bank < trace[i + 1].bank < trace[i + 2].bank
    ]
    selected.update(
        {
            i: "before observed double run"
            for i in seeded.sample(prior_runs, min(len(prior_runs), half))
            if i not in selected
        }
    )
    selected.update(
        {
            i: "after difficult clear"
            for i in seeded.sample(
                after_clear, min(half, len(after_clear), count - len(selected))
            )
            if i not in selected
        }
    )
    remaining = [i for i in order if i not in selected]
    pool = remaining[: max(4 * count, 16)]
    selected.update(
        {
            i: "low-board setup"
            for i in seeded.sample(pool, min(count - len(selected), len(pool)))
        }
    )
    return sorted(selected.items())


def encode(root, public, plan, rules):
    before = root
    output = []
    for edge in plan:
        actual = replay_step(
            before.board,
            public,
            before.draw - root.draw,
            before.hold,
            before.bank,
            before.combo,
            edge.keys,
            rules,
        )
        assert (edge.board, edge.effects, edge.hold, edge.spin, edge.uplift) == (
            actual.board,
            actual.effects,
            actual.hold,
            actual.spin,
            actual.uplift,
        )
        assert edge.draw - root.draw == actual.draw
        output.append(
            dict(
                keys=edge.keys,
                effects=edge.effects,
                board=edge.board,
                hold=edge.hold,
                draw=edge.draw - root.draw,
                spin=edge.spin,
                uplift=edge.uplift,
            )
        )
        before = edge
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--roots-per-game", type=int, default=8)
    p.add_argument("--max-setup", type=int, choices=(0, 1, 2, 3), default=1)
    p.add_argument("--max-states", type=int, default=200)
    args = p.parse_args()
    if args.output.exists() or min(args.roots_per_game, args.max_states) < 1:
        p.error("Use a fresh output and positive limits")
    roller, _ = native_modules()
    engine = roller(max_holes=50)
    rules = shapes_and_kicks()
    reports = []
    for source, digest, seed, raw, trace in known_games(args.sources, rules):
        stats, paid = third(engine, trace, raw, rules)
        records = []
        for i, origin in selected_roots(trace, args.roots_per_game, args.max_setup):
            root = trace[i]
            public = raw[root.draw : root.draw + 6]
            work, found = search(
                engine, root, public, trace[i + 1 :], args.max_setup, args.max_states
            )
            for record in found:
                record["path"] = encode(root, public, record["path"], rules)
            records.append(
                dict(
                    lock=i + 1,
                    source=origin,
                    board=root.board,
                    bank=root.bank,
                    combo=root.combo,
                    raw_known=public,
                    held=root.hold,
                    work=work,
                    witnesses=found,
                )
            )
        reports.append(
            dict(
                source=source,
                sha256=digest,
                seed=seed,
                died=bool(trace[-1].effects[-1]),
                locks=len(trace) - 1,
                third_turns=dict(stats),
                third_turn_witnesses=paid,
                roots=records,
            )
        )
        print(
            source,
            seed,
            dict(stats),
            "roots",
            len(records),
            "with paid",
            sum(any(w["paid"] for w in r["witnesses"]) for r in records),
            flush=True,
        )
    with args.output.open("x") as output:
        json.dump(
            dict(
                format="qtris-student-public-combo-witnesses-v1",
                options=vars(args),
                games=reports,
            ),
            output,
            default=str,
            separators=(",", ":"),
        )


if __name__ == "__main__":
    main()
