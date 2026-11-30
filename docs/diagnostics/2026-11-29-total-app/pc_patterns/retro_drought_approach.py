"""Look for preserving public bridges into occupied PC10 graph suffixes."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter

import numpy as np

from chain_audit import PIECES, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import (
    digest,
    independent_step,
    ledger,
    lock_keys,
    public_roots,
    volume,
)
from retro_bellman import Budget, reveal_sequences, suffix_count
from retro_book import LOCKS, payable, revealed, score_lock
from retro_merge import board_key
from retro_reentry import Reentry, canonical_keys, load_rollout
from retro_rollout_helpers import fallback, load_graph, raw_tail


RATE = 1.2
STOCK = 0.3
DROUGHT = 10
BRIDGE = 4
SHIFT = np.array((30, 20, 10, 0), dtype=np.uint64)
COLS = 1 << np.arange(10, dtype=np.uint16)
REASONS = {"anytime_mcts", "anytime_prior"}


def full_board(rows):
    return (0,) * (40 - len(rows)) + tuple(rows)


def graph_word(rows):
    return sum(row << (10 * i) for i, row in enumerate(reversed(rows)))


@dataclass(frozen=True)
class Move:
    board: tuple
    hold: int
    bank: int
    combo: int
    lines: int
    attack: int
    keys: tuple

    def record(self):
        return dict(
            board=list(self.board),
            hold=self.hold,
            keys=self.keys,
            effect=[self.bank, self.combo, self.lines, self.attack, 0],
        )


@dataclass(frozen=True)
class Prefix:
    board: tuple
    hold: int
    bank: int
    combo: int
    earned: int = 0
    trail: tuple = ()
    touched_graph: bool = False


class Approach:
    def __init__(self, planner, engine, width, nodes, budget_ms):
        self.planner, self.engine = planner, engine
        self.width, self.nodes, self.budget_ms = width, nodes, budget_ms
        self.words = {}
        for board, ids in planner.by_board.items():
            assert len(board) <= 4
            self.words[graph_word(board)] = tuple(ids)
        self.targets = np.array(sorted(self.words), dtype=np.uint64)

    def evaluate(self, prefix, node, visible, remainder, stock, budget, counts):
        depth = len(prefix.trail)
        suffix = LOCKS - self.planner.book.nodes[node][0]
        horizon = depth + suffix
        if horizon > LOCKS:
            return None
        keep = visible[depth:]
        unseen = max(0, suffix - len(keep))
        reveal = min(depth, unseen)
        worlds = suffix_count(remainder, unseen)
        target = ceil(RATE * horizon + STOCK * stock - 1e-9)
        credit = 0
        for more, mask in reveal_sequences(remainder, reveal):
            _, value, earned, locks = self.planner.value(
                node,
                (*keep, *more),
                mask,
                prefix.hold,
                prefix.bank,
                prefix.combo,
                target - prefix.earned,
                budget,
            )
            if value.completed:
                counts["causal"] += 1
            mass = suffix_count(mask, unseen - reveal)
            assert 0 <= value.targeted <= value.completed <= mass
            if value.targeted < mass:
                return None
            assert locks == mass * suffix and value.credit == earned
            credit += earned + prefix.earned * mass
        headroom = credit / worlds - RATE * horizon - STOCK * stock
        assert headroom >= -1e-9
        return dict(
            node=node,
            bridge=prefix.trail,
            bridge_locks=depth,
            joined_board=prefix.board,
            horizon=horizon,
            minimum_credit=target,
            world_credit=credit,
            worlds=worlds,
            expected_headroom=headroom,
            first_matches=graph_word(prefix.trail[0].board[-4:]) in self.words
            and not any(prefix.trail[0].board[:-4]),
            any_prior_join=prefix.touched_graph,
        )

    def search(self, board, visible, remainder, hold, bank, combo):
        began = perf_counter()
        budget = Budget(self.nodes, began + self.budget_ms / 1000)
        stock = volume(board)
        assert hold
        layer = [Prefix(tuple(board), hold, bank, combo)]
        spans, best = [], None
        limited = False
        for d in range(1, BRIDGE + 1):
            if not layer:
                break
            supply = visible[d - 1 :]
            rows = [(supply[0], p.hold, *supply[1:], *((1,) * (d - 1))) for p in layer]
            batch = self.engine.enumerate(
                [p.board for p in layer],
                rows,
                [p.bank for p in layer],
                [p.combo for p in layer],
            )
            owner = np.repeat(np.arange(len(layer)), np.diff(batch.offsets))
            starts = np.array([p.bank for p in layer])
            banks, combos, lines, attack, died = batch.effects.T
            valid = (died == 0) & (banks >= starts[owner]) & batch.boards.any(axis=1)
            ids = np.flatnonzero(valid & ~batch.boards[:, :-4].any(axis=1))
            words = np.sum(batch.boards[ids, -4:].astype(np.uint64) << SHIFT, axis=1)
            loc = np.minimum(
                np.searchsorted(self.targets, words), len(self.targets) - 1
            )
            match = self.targets[loc] == words
            joins = {
                int(i): self.words[int(w)] for i, w in zip(ids[match], words[match])
            }
            counts = Counter(
                depth=d,
                parents=len(layer),
                actions=len(owner),
                candidates=int(valid.sum()),
                joins=len(joins),
                nodes=sum(map(len, joins.values())),
            )
            spans.append(counts)

            def extend(i):
                parent = layer[owner[i]]
                after = Move(
                    tuple(map(int, batch.boards[i])),
                    int(batch.next_pieces[i, 1]),
                    int(banks[i]),
                    int(combos[i]),
                    int(lines[i]),
                    int(attack[i]),
                    canonical_keys(batch.keys[i]),
                )
                return Prefix(
                    after.board,
                    after.hold,
                    after.bank,
                    after.combo,
                    parent.earned
                    + after.attack
                    + payable(after.bank)
                    - payable(parent.bank),
                    (*parent.trail, after),
                    parent.touched_graph,
                )

            tried = {}
            for i, nodes in joins.items():
                prefix = extend(i)
                key = (
                    prefix.board,
                    prefix.hold,
                    prefix.bank,
                    prefix.combo,
                    prefix.touched_graph,
                )
                old = tried.get(key)
                if old is None or prefix.earned > old[0].earned:
                    tried[key] = prefix, nodes
            try:
                budget.check()
                for prefix, nodes in tried.values():
                    for node in nodes:
                        budget.check()
                        candidate = self.evaluate(
                            prefix, node, visible, remainder, stock, budget, counts
                        )
                        if candidate is None:
                            continue
                        counts["qualifying"] += 1
                        if d > 1 and prefix.touched_graph:
                            counts["qualifying_intermediate_graph"] += 1
                            continue
                        if best is None or rank(candidate) > rank(best):
                            best = candidate
            except TimeoutError:
                limited = True
            if limited or best or d == BRIDGE:
                break

            potential = (
                batch.board_cost
                - 3.0 * (attack + banks - starts[owner])
                - 0.6 * np.maximum(combos, 0)
                - 3.0 * np.array([p.earned for p in layer])[owner]
            )
            nxt = {}
            limit = self.width if d > 1 else len(owner)
            for i in np.argsort(potential, kind="stable"):
                if not valid[i]:
                    continue
                s = extend(i)
                touched = s.touched_graph or int(i) in joins
                key = s.board, s.hold, s.bank, s.combo, touched
                if key not in nxt:
                    nxt[key] = Prefix(
                        s.board, s.hold, s.bank, s.combo, s.earned, s.trail, touched
                    )
                old = nxt[key]
                if old.earned < s.earned:
                    nxt[key] = Prefix(
                        s.board, s.hold, s.bank, s.combo, s.earned, s.trail, touched
                    )
                if len(nxt) >= limit:
                    break
            counts["next"] = len(nxt)
            counts["width_capped"] = len(nxt) == limit and d > 1
            layer = list(nxt.values())
        return best, dict(
            depth=spans,
            limited=limited,
            native_keys_nodes=budget.computed,
            milliseconds=(perf_counter() - began) * 1000,
        )


def rank(candidate):
    return (
        candidate["expected_headroom"],
        -candidate["horizon"],
        tuple((-len(m.keys), tuple(-k for k in m.keys)) for m in candidate["bridge"]),
    )


def witness(planner, chosen, raw, remainder, original, rules):
    visible, hold, board, bank, combo = original
    initial_bank = bank
    steps = []
    credit = 0
    node = chosen["node"]
    for i in range(chosen["horizon"]):
        if i < chosen["bridge_locks"]:
            move = chosen["bridge"][i]
        else:
            action = planner.follow(
                node,
                raw[i : i + 6],
                hold,
                remainder,
                bank,
                combo,
                chosen["minimum_credit"] - credit,
                nodes=100_000,
                deadline=perf_counter() + 1.0,
            )
            assert action is not None
            node = action.states[0]
            post, c, attack = score_lock(bank, combo, action.lines, action.base)
            move = Move(
                full_board(action.board),
                action.held,
                post,
                c,
                action.lines,
                attack,
                action.keys,
            )
        row = move.record()
        before = bank
        board, bank, combo, hold = independent_step(
            board, raw[i], hold, bank, combo, row, rules
        )
        assert bank >= before and hold == move.hold
        credit += move.attack + payable(bank) - payable(before)
        remainder = revealed(remainder, raw[i + 6 : i + 7])
        steps.append(row)
    final = ledger(steps, initial_bank)
    assert planner.book.done((node,)) and not any(board) and credit == final["credit"]
    assert credit >= chosen["minimum_credit"]
    return dict(**final, steps=steps, hold=hold)


def production(environment, seed, original, raw, route):
    _, hold, board, bank, combo = original
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=seed - 1,
        idx=0,
        use_shaping=False,
    )
    env._reset()
    piece = type(env._hold_piece)
    env._board[:] = (np.asarray(board)[:, None] & COLS) != 0
    env._active_piece = env._spawn_piece(piece(raw[0]))
    env._hold_piece = piece(hold)
    env._queue = [piece(x) for x in raw[1:6]]
    env._next_bag = [piece(x) for x in raw[6:]]
    env._scorer._b2b, env._scorer._combo = bank, combo
    for i, event in enumerate(route["steps"]):
        keys = event["keys"]
        out = env._step(np.asarray([*keys, *([11] * (15 - len(keys)))], dtype=np.int64))
        assert event["effect"] == [
            env._scorer._b2b,
            env._scorer._combo,
            int(out.reward["clear"]),
            int(out.reward["attack"]),
            int(env._episode_ended),
        ]
        assert ((env._board != 0) @ COLS).tolist() == event["board"]
        assert out.observation["pieces"].tolist() == [
            raw[i + 1],
            event["hold"],
            *raw[i + 2 : i + 7],
        ]


def scan(game, search, rules, environment, limit):
    seed = game["seed"]
    raw = tuple(map(PIECES.index, seed_draws(seed, game["locks"] + 17)))
    trace = game["trajectory"]
    draw = 0
    seam = 0
    totals, rows, trials = Counter(), [], []
    for i, board, bank, combo, pieces, remainder in public_roots(game, rules):
        visible = (pieces[0], *pieces[2:])
        assert visible == raw[draw : draw + 6]
        raw_tail = raw[draw : draw + LOCKS + 7]
        draw += 1 + (lock_keys(trace[i]["keys"])[0] == 1 and not pieces[1])
        if not any(board):
            seam = i
        drought = i - seam
        if (
            not drought
            or not pieces[1]
            or bank < 4
            or trace[i]["decision_reason"] not in REASONS
            or i + LOCKS > game["locks"]
        ):
            continue
        totals["mature_fallback"] += 1
        if drought < DROUGHT:
            continue
        totals["drought"] += 1
        if len(rows) >= limit:
            continue
        chosen, detail = search.search(
            board, visible, remainder, pieces[1], bank, combo
        )
        row = dict(
            lock=i + 1,
            previous_pc=seam,
            drought=drought,
            origin_stock=volume(board),
            root_indexed=board_key(board) in search.planner.by_board,
            **detail,
        )
        rows.append(row)
        if not chosen:
            continue
        original = visible, pieces[1], board, bank, combo
        alternate = witness(
            search.planner, chosen, raw_tail, remainder, original, rules
        )
        production(environment, seed, original, raw_tail, alternate)
        base = ledger(trace[i : i + chosen["horizon"]], bank)
        raw_delta = alternate["credit"] - base["credit"]
        candidate = {k: v for k, v in chosen.items() if k != "bridge"}
        first_move = alternate["steps"][0]
        baseline = trace[i]
        changed = (first_move["board"], first_move["hold"], first_move["effect"]) != (
            baseline["board"],
            baseline["pieces_after"][1],
            baseline["effect"],
        )
        row["chosen"] = trial = dict(
            **candidate,
            changed_first=changed,
            baseline=base,
            alternate=alternate,
            raw_delta=raw_delta,
            stock_adjusted_delta=raw_delta - STOCK * base["ending_cells"],
            original_first_keys=lock_keys(baseline["keys"]),
            visible=visible,
            bag_remainder=remainder,
            hold=pieces[1],
            bank=bank,
            combo=combo,
            board=board,
        )
        trials.append(
            (row["lock"], trial["bridge_locks"], trial["stock_adjusted_delta"])
        )
    print(seed, "census", totals, "scanned", len(rows), "joins", trials, flush=True)
    return dict(seed=seed, census=totals, rows=rows)


def summary(games):
    rows = [r for g in games for r in g["rows"]]
    wins = [r for r in rows if r.get("chosen")]
    fresh = [r for r in wins if r["chosen"]["bridge_locks"] > 1]
    earliest = {}
    for g in games:
        for row in g["rows"]:
            choice = row.get("chosen")
            if choice and choice["bridge_locks"] > 1:
                earliest.setdefault((g["seed"], row["previous_pc"]), (g["seed"], row))
    timings = [r["milliseconds"] for r in rows]
    return dict(
        scanned=len(rows),
        roots_by_depth=Counter(d["depth"] for r in rows for d in r["depth"]),
        root_geometry=Counter(
            d["depth"] for r in rows for d in r["depth"] if d["joins"]
        ),
        root_causal=Counter(
            d["depth"] for r in rows for d in r["depth"] if d["causal"]
        ),
        root_indexed=sum(r["root_indexed"] for r in rows),
        limited=sum(r["limited"] for r in rows),
        winners=Counter(r["chosen"]["bridge_locks"] for r in wins),
        off_graph_winners=sum(not r["root_indexed"] for r in fresh),
        changed_multi_first=sum(r["chosen"]["changed_first"] for r in fresh),
        earliest_droughts=[
            (seed, r["lock"], r["drought"]) for seed, r in earliest.values()
        ],
        winner_raw=sum(r["chosen"]["raw_delta"] for r in fresh),
        winner_adjusted=sum(r["chosen"]["stock_adjusted_delta"] for r in fresh),
        median_ms=median(timings),
        p95_ms=quantiles(timings, n=100, method="inclusive")[94],
    )


def extend_scalar(engine, raw, original, first_steps, horizon):
    _, hold, board, bank, combo = original
    steps = list(first_steps)
    if steps:
        last = steps[-1]
        board, hold = last["board"], last["hold"]
        bank, combo = last["effect"][:2]
    for i in range(len(steps), horizon):
        move = fallback(engine, board, raw[i : i + 6], hold, bank, combo)
        if move is None:
            break
        board, hold = move["board"], move["hold"]
        bank, combo = move["effect"][:2]
        steps.append(move)
    return steps


def paired_follow(source, prior, engine, planner, rules, environment):
    games = {game["seed"]: game for game in source["episodes"]}
    results = []
    for scanned in prior["games"]:
        seed = scanned["seed"]
        game = games[seed]
        trace = game["trajectory"]
        last_seam = None
        for row in scanned["rows"]:
            chosen = row.get("chosen")
            if (
                not chosen
                or chosen["bridge_locks"] == 1
                or row["previous_pc"] == last_seam
            ):
                continue
            last_seam = row["previous_pc"]
            predicted = {
                **chosen,
                "bridge": [
                    Move(
                        tuple(move["board"]),
                        move["hold"],
                        *move["effect"][:4],
                        tuple(move["keys"]),
                    )
                    for move in chosen["alternate"]["steps"][: chosen["bridge_locks"]]
                ],
            }
            lock = row["lock"]
            horizon = min(24, game["locks"] - lock + 1)
            root = dict(
                seed=seed,
                lock=lock,
                public=(
                    tuple(chosen["visible"]),
                    chosen["bag_remainder"],
                    chosen["hold"],
                    chosen["bank"],
                    chosen["combo"],
                ),
            )
            original = (
                tuple(chosen["visible"]),
                chosen["hold"],
                chosen["board"],
                chosen["bank"],
                chosen["combo"],
            )
            alt_ends = []
            for trial in range(8):
                tail = raw_tail(
                    root, trial, horizon + 7, "public-drought-approach-follow-v1"
                )
                route = witness(
                    planner, predicted, tail, chosen["bag_remainder"], original, rules
                )
                start = trace[lock - 1]
                first = dict(
                    board=start["board"],
                    keys=lock_keys(start["keys"]),
                    effect=start["effect"],
                    hold=start["pieces_after"][1],
                )
                independent_step(
                    chosen["board"],
                    tail[0],
                    chosen["hold"],
                    chosen["bank"],
                    chosen["combo"],
                    first,
                    rules,
                )
                arms = {}
                for label, start in (("control", [first]), ("bridge", route["steps"])):
                    steps = extend_scalar(engine, tail, original, start, horizon)
                    production(environment, seed, original, tail, dict(steps=steps))
                    arms[label] = dict(
                        locks=len(steps),
                        route_horizon=ledger(steps[: chosen["horizon"]], chosen["bank"])
                        if len(steps) >= chosen["horizon"]
                        else None,
                        final=ledger(steps, chosen["bank"])
                        if len(steps) == horizon
                        else None,
                        pcs=sum(not any(move["board"]) for move in steps),
                        keys=[move["keys"] for move in steps],
                    )
                alt_ends.append(dict(trial=trial, **arms))
            results.append(
                dict(
                    seed=seed,
                    lock=lock,
                    horizon=horizon,
                    route_horizon=chosen["horizon"],
                    before_age=row["drought"],
                    results=alt_ends,
                )
            )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "closure", "overlay", "native", "panel", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--nodes", type=int, default=100_000)
    p.add_argument("--ms", type=float, default=100)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--paired-scan", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    data = json.loads(args.panel.read_bytes())
    assert (
        data["book_sha256"],
        data["overlay_sha256"],
        data["boundary_overlay_sha256"],
    ) == tuple(map(digest, (args.book, args.closure, args.overlay)))
    graph = load_graph(args.book, args.closure, args.overlay)
    planner = Reentry(graph, args.native)
    engine = load_rollout()
    rules, environment = shapes_and_kicks(), core()
    if args.paired_scan:
        try:
            prior = json.loads(args.paired_scan.read_bytes())
            for path in (
                args.book,
                args.closure,
                args.overlay,
                args.panel,
                args.native,
            ):
                assert prior["hashes"][path.name] == digest(path)
            paired = paired_follow(data, prior, engine, planner, rules, environment)
            args.output.write_text(
                json.dumps(
                    dict(
                        prior=str(args.paired_scan),
                        sha256=digest(args.paired_scan),
                        pairs=paired,
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
            assert "tensorflow" not in sys.modules
        finally:
            planner.close()
        return
    search = Approach(planner, engine, args.width, args.nodes, args.ms)
    try:
        games = [
            scan(game, search, rules, environment, args.limit)
            for game in data["episodes"][: args.games]
        ]
    finally:
        planner.close()
    result = dict(
        hashes={
            f.name: digest(f)
            for f in (args.book, args.closure, args.overlay, args.native, args.panel)
        },
        settings=dict(
            width=args.width,
            nodes=args.nodes,
            ms=args.ms,
            drought=DROUGHT,
            rate=RATE,
            stock=STOCK,
        ),
        totals=summary(games),
        games=games,
    )
    assert "tensorflow" not in sys.modules
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(result["totals"], flush=True)


if __name__ == "__main__":
    main()
