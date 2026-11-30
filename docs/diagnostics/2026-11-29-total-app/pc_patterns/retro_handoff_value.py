"""Compare measured and constant PC10 stop values on common public forks."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

import numpy as np

from chain_audit import PIECES, seed_draws, shapes_and_kicks
from column_pc_repair import COLS
from known_book_keycheck import core
from mcts_pc_options import digest, independent_step, public_roots, volume
from pressure_preterminal_audit import living
from retro_book import LOCKS, payable, score_lock
from retro_merge import board_key
from retro_reentry import load_rollout
from retro_rollout_helpers import fallback, load_graph, raw_tail, step_book


FIT_H = 16
CHECK_H = 32
FIT_TAILS = 4
CHECK_TAILS = 8
PER_SEED = 3
RATE_TENTHS = 12
STOCK_TENTHS = 3
METHODS = ("completion", "constant", "constant_pc_bonus", "stock", "measured")
BOOK_REASONS = {"pc_book_cold", "pc_book_warm"}


@dataclass(frozen=True)
class Stop:
    node: int
    hold: int
    bank: int
    combo: int
    credit: int
    generated: int
    steps: tuple

    def key_path(self):
        return tuple((len(a.keys), a.keys) for a in self.steps)


def roots(sources, book, rules, closed_miss):
    nodes = {n: i for i, n in enumerate(book.nodes)}
    sampled, census = [], []
    for path in sources:
        body = json.loads(path.read_bytes())
        for game in body["episodes"]:
            if (
                game["own_death"]
                or game["censored"]
                or game["breaks"]
                or game["locks"] != body["cap"]
            ):
                raise ValueError("Source lacks a complete preserving trajectory")
            seed = game["seed"]
            draw_stream = tuple(map(PIECES.index, seed_draws(seed, game["locks"] + 8)))
            draw = 0
            seam = None
            eligible = []
            steps = game["trajectory"]
            queries = {q["lock"]: q for q in game["book"]["queries"]}
            misses = {q["lock"]: q for q in game["book"]["salvages"] if q["entering"]}
            for i, board, bank, combo, pieces, remainder in public_roots(game, rules):
                visible = (pieces[0], *pieces[2:])
                assert visible == tuple(draw_stream[draw : draw + 6])
                if not any(board):
                    seam = i
                depth = i - seam
                receipt = misses.get(i + 1)
                query = queries.get(i + 1, {})
                mode_match = (
                    receipt
                    and query.get("completed_suffixes") == 0
                    and not query.get("partial")
                    and not query.get("stopped")
                    if closed_miss
                    else 6 <= depth < LOCKS
                )
                if (
                    mode_match
                    and 0 < depth < LOCKS
                    and bank >= 4
                    and pieces[1]
                    and i + CHECK_H <= game["locks"]
                    and all(s["decision_reason"] in BOOK_REASONS for s in steps[seam:i])
                ):
                    node = nodes.get((depth, board_key(board)))
                    if node is None:
                        raise ValueError("Recorded graph prefix lacks its board")
                    if closed_miss:
                        assert node == receipt["node"]
                    actual = tuple(draw_stream[draw : draw + CHECK_H + 6])
                    eligible.append(
                        dict(
                            seed=seed,
                            lock=i + 1,
                            depth=depth,
                            node=node,
                            public=(visible, remainder, pieces[1], bank, combo),
                            actual=actual,
                            reason=steps[i]["decision_reason"],
                            archived_salvage=receipt if closed_miss else None,
                        )
                    )
                draw += 1 + (steps[i]["keys"][0] == 1 and not pieces[1])
            eligible.sort(
                key=lambda r: sha256(
                    f"pc10-handoff-v1/{seed}/{r['lock']}".encode()
                ).digest()
            )
            census.append(dict(seed=seed, eligible=len(eligible)))
            picked = eligible if closed_miss else eligible[:PER_SEED]
            sampled.extend((path.stem, r) for r in picked)
    return sampled, census


def full_board(book, node):
    board = book.nodes[node][1]
    return [0] * (40 - len(board)) + list(board)


def stopping_states(book, root):
    visible, _, hold, bank, combo = root["public"]
    assert hold
    first = Stop(root["node"], hold, bank, combo, 0, 0, ())
    stops, layer = [first], [first]
    for i in range(min(LOCKS - root["depth"], len(visible))):
        better = {}
        for s in layer:
            for action in book.choices((s.node,), visible[i], 0, s.hold):
                b, c, attack = score_lock(s.bank, s.combo, action.lines, action.base)
                assert b >= s.bank and action.consumed == 1
                dest = action.states[0]
                candidate = Stop(
                    dest,
                    action.held,
                    b,
                    c,
                    s.credit + attack + payable(b) - payable(s.bank),
                    s.generated + attack,
                    (*s.steps, action),
                )
                k = dest, action.held, b, c
                old = better.get(k)
                if old is None or (-candidate.credit, candidate.key_path()) < (
                    -old.credit,
                    old.key_path(),
                ):
                    better[k] = candidate
        layer = list(better.values())
        stops.extend(layer)
    return stops


def fallback_path(engine, book, root, stop, raw, end, capture=False):
    _, _, _, starting_bank, _ = root["public"]
    board, bank, combo, hold = (
        full_board(book, stop.node),
        stop.bank,
        stop.combo,
        stop.hold,
    )
    generated, pcs = stop.generated, int(book.done((stop.node,)))
    checks, events = {}, []
    played = len(stop.steps)
    targets = {FIT_H, end}
    while played < end:
        move = fallback(engine, board, raw[played : played + 6], hold, bank, combo)
        if move is None:
            break
        board, hold = move["board"], move["hold"]
        bank, combo, _, attack, _ = move["effect"]
        generated += attack
        pcs += not any(board)
        if capture:
            events.append(move)
        played += 1
        if played in targets:
            checks[played] = dict(
                generated=generated,
                net_bank=payable(bank) - payable(starting_bank),
                stock=volume(board),
                pcs=pcs,
            )
    return dict(alive_locks=played, endpoints=checks), events


def verify(environment, rules, book, root, raw, stop, continuation):
    _, _, hold, bank, combo = root["public"]
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=root["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    env._reset()
    piece = type(env._hold_piece)
    board = full_board(book, root["node"])
    env._board[:] = (np.asarray(board)[:, None] & COLS) != 0
    env._active_piece = env._spawn_piece(piece(raw[0]))
    env._hold_piece = piece(hold)
    env._queue = [piece(x) for x in raw[1:6]]
    env._next_bag = [piece(x) for x in raw[6:]]
    env._scorer._b2b, env._scorer._combo = bank, combo
    step_hash = sha256()
    for i in range(len(stop.steps) + len(continuation)):
        if i < len(stop.steps):
            row = step_book(stop.steps[i], bank, combo)
        else:
            row = continuation[i - len(stop.steps)]
        board, bank, combo, hold = independent_step(
            board, raw[i], hold, bank, combo, row, rules
        )
        assert living(tuple(board), tuple(board))
        keys = row["keys"]
        state = env._step(
            np.asarray([*keys, *([11] * (15 - len(keys)))], dtype=np.int64)
        )
        if (
            row["effect"]
            != [
                env._scorer._b2b,
                env._scorer._combo,
                int(state.reward["clear"]),
                int(state.reward["attack"]),
                int(env._episode_ended),
            ]
            or ((env._board != 0) @ COLS).tolist() != board
            or state.observation["pieces"].tolist()
            != [raw[i + 1], hold, *raw[i + 2 : i + 7]]
            or hold != row["hold"]
        ):
            raise ValueError("QTris key replay differs from graph/fallback fork")
        step_hash.update(json.dumps(row, sort_keys=True).encode())
    return step_hash.hexdigest()


def credit(row):
    return row["generated"] + row["net_bank"]


def calibrate(book, root, engine, stops):
    initial_stock = volume(book.nodes[root["node"]][1])
    tapes = [
        raw_tail(root, i, FIT_H + 6, domain="pc10-handoff-fit-v1")
        for i in range(FIT_TAILS)
    ]
    estimates = []
    for s in stops:
        ledger = {
            "attempted": len(s.steps),
            "generated": s.generated,
            "prefix_credit": s.credit,
            "completed": book.done((s.node,)),
            "exit_node": s.node,
            "exit_hold": s.hold,
            "exit_bank": s.bank,
            "exit_combo": s.combo,
            "exit_stock": volume(book.nodes[s.node][1]),
            "keys": [a.keys for a in s.steps],
        }
        flat = 10 * s.credit - RATE_TENTHS * len(s.steps)
        samples = [fallback_path(engine, book, root, s, raw, FIT_H)[0] for raw in tapes]
        alive_ends = [r["endpoints"][FIT_H] for r in samples if FIT_H in r["endpoints"]]
        estimates.append(
            dict(
                **ledger,
                fit_samples=samples,
                fit_survivors=len(alive_ends),
                completion=1000 + 10 * s.credit if ledger["completed"] else 0,
                constant=flat,
                constant_r1=10 * (s.credit - len(s.steps)),
                constant_pc_bonus=flat + 40 * ledger["completed"],
                stock=flat + STOCK_TENTHS * (ledger["exit_stock"] - initial_stock),
                measured=sum(credit(r) for r in alive_ends),
                measured_stock=sum(
                    10 * credit(r) + STOCK_TENTHS * r["stock"] for r in alive_ends
                ),
            )
        )
    return estimates


def winner(estimates, stops, method):
    estimates_payoff = method in ("measured", "measured_stock")
    if not estimates_payoff and max(r[method] for r in estimates) <= 0:
        return 0
    return min(
        range(len(stops)),
        key=lambda i: (
            -estimates[i]["fit_survivors"] if estimates_payoff else 0,
            -estimates[i][method],
            -estimates[i]["constant"] if estimates_payoff else 0,
            -estimates[i]["completed"],
            len(stops[i].steps),
            stops[i].key_path(),
        ),
    )


def matched_board_pair(estimates):
    groups = defaultdict(list)
    for i, row in enumerate(estimates):
        if row["fit_survivors"] != FIT_TAILS:
            continue
        key = tuple(
            row[name]
            for name in (
                "attempted",
                "exit_stock",
                "exit_hold",
                "exit_bank",
                "exit_combo",
                "prefix_credit",
            )
        )
        groups[key].append(i)
    pairs = []
    for indexes in groups.values():
        if len(indexes) < 2:
            continue
        ranked = sorted(indexes, key=lambda i: estimates[i]["measured"])
        low, high = ranked[0], ranked[-1]
        shift = estimates[high]["measured"] - estimates[low]["measured"]
        if shift and estimates[high]["exit_node"] != estimates[low]["exit_node"]:
            pairs.append((shift, -low, -high))
    if pairs:
        _, low, high = max(pairs)
        return -high, -low
    return None


def compare(engine, book, root, rules, environment, methods):
    started = perf_counter()
    stops = stopping_states(book, root)
    enumeration_ms = (perf_counter() - started) * 1000
    estimates = calibrate(book, root, engine, stops)
    calibrated_ms = (perf_counter() - started) * 1000
    chosen = {m: winner(estimates, stops, m) for m in methods}
    equal_pair = matched_board_pair(estimates)
    branches = {}
    arms = dict.fromkeys([*chosen.values(), 0, *(equal_pair or ())])
    for i in range(CHECK_TAILS + 1):
        raw = (
            raw_tail(root, i, CHECK_H + 6, domain="pc10-handoff-holdout-v1")
            if i
            else root["actual"]
        )
        pairs = {}
        for index in arms:
            stop = stops[index]
            outcome, path = fallback_path(engine, book, root, stop, raw, CHECK_H, True)
            checksum = verify(environment, rules, book, root, raw, stop, path)
            pairs[index] = {**outcome, "path_sha256": checksum}
        branches[i] = pairs
    return {
        **root,
        "stops": estimates,
        "chosen": chosen,
        "equal_board_control": equal_pair,
        "branches": branches,
        "enumeration_ms": enumeration_ms,
        "calibrated_ms": calibrated_ms,
    }


def compare_endpoints(rows, choose, reserved, horizon):
    pairs = []
    incomplete = [0, 0]
    for r in rows:
        a_idx, b_idx = choose(r)
        for i, branches in r["branches"].items():
            if bool(i) != reserved:
                continue
            a = branches[a_idx]["endpoints"].get(horizon)
            b = branches[b_idx]["endpoints"].get(horizon)
            incomplete[0] += a is None
            incomplete[1] += b is None
            if a is not None and b is not None:
                pairs.append(
                    (
                        r["seed"],
                        credit(a) - credit(b),
                        a["stock"] - b["stock"],
                        a["pcs"] - b["pcs"],
                    )
                )
    seeds = {s for s, *_ in pairs}
    split = {
        seed: [mean(p[j] for p in pairs if p[0] == seed) for j in range(1, 4)]
        for seed in sorted(seeds)
    }
    return dict(
        pairs=len(pairs),
        incomplete=incomplete,
        per_seed=split,
        credit=mean(x[0] for x in split.values()) if split else None,
        stock_adjusted=mean(x[0] + STOCK_TENTHS / 10 * x[1] for x in split.values())
        if split
        else None,
        pcs=mean(x[2] for x in split.values()) if split else None,
        better=sum(p[1] > 0 for p in pairs),
        tied=sum(p[1] == 0 for p in pairs),
        worse=sum(p[1] < 0 for p in pairs),
    )


def summary(rows, methods, choice):
    selected = {
        m: Counter(
            "handoff"
            if not r["stops"][r["chosen"][m]]["attempted"]
            else "pc"
            if r["stops"][r["chosen"][m]]["completed"]
            else "partial"
            for r in rows
        )
        for m in methods
    }
    measured = {
        m: dict(
            changed_route=sum(r["chosen"][choice] != r["chosen"][m] for r in rows),
            changed_first=sum(
                r["stops"][r["chosen"][choice]]["keys"][:1]
                != r["stops"][r["chosen"][m]]["keys"][:1]
                for r in rows
            ),
            endpoints={},
        )
        for m in methods
        if m != choice
    }
    measured["immediate"] = {"endpoints": {}}
    for m, cohort in measured.items():

        def choose(row):
            return row["chosen"][choice], row["chosen"].get(m, 0)

        for label in ("original", "reserved"):
            for horizon in (FIT_H, CHECK_H):
                cohort["endpoints"][f"{label}_h{horizon}"] = compare_endpoints(
                    rows, choose, label == "reserved", horizon
                )
    matched = [r for r in rows if r["equal_board_control"]]
    return dict(
        roots=len(rows),
        candidate_stops=sum(len(r["stops"]) for r in rows),
        selected=selected,
        measured_relative=measured,
        matched_board_control=dict(
            roots=len(matched),
            reserved_h16=compare_endpoints(
                matched, lambda r: r["equal_board_control"], True, FIT_H
            ),
            reserved_h32=compare_endpoints(
                matched, lambda r: r["equal_board_control"], True, CHECK_H
            ),
        ),
        median_calibration_ms=median(r["calibrated_ms"] for r in rows),
        median_enumeration_ms=median(r["enumeration_ms"] for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "closure", "overlay", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("panels", type=Path, nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--closed-miss", action="store_true")
    p.add_argument("--stock-valued", action="store_true")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    hashes = {
        f.name: digest(f) for f in (args.book, args.closure, args.overlay, *args.panels)
    }
    graph = load_graph(args.book, args.closure, args.overlay)
    for path in args.panels:
        raw = json.loads(path.read_bytes())
        assert (
            raw["book_sha256"],
            raw["overlay_sha256"],
            raw["boundary_overlay_sha256"],
        ) == tuple(hashes[f.name] for f in (args.book, args.closure, args.overlay))
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    cases, counts = roots(args.panels, graph, rules, args.closed_miss)
    choice = "measured_stock" if args.stock_valued else "measured"
    methods = (*METHODS[:-1], choice)
    if args.closed_miss:
        methods = (*methods, "constant_r1")
    result = {}
    for panel, root in cases[: args.limit]:
        r = compare(engine, graph, root, rules, environment, methods)
        result.setdefault(panel, []).append(r)
        print(panel, r["seed"], r["lock"], len(r["stops"]), r["chosen"], flush=True)
    summaries = {
        panel: summary(rows, methods, choice) for panel, rows in result.items()
    }
    pooled = summary([r for rows in result.values() for r in rows], methods, choice)
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(
            dict(
                hashes=hashes,
                settings=dict(
                    fit_horizon=FIT_H,
                    check_horizon=CHECK_H,
                    fit_tails=FIT_TAILS,
                    check_tails=CHECK_TAILS,
                    per_seed=None if args.closed_miss else PER_SEED,
                    closed_miss=args.closed_miss,
                    measured_objective=choice,
                    constant_rate=RATE_TENTHS / 10,
                    stock_rate=STOCK_TENTHS / 10,
                ),
                census=counts,
                pooled=pooled,
                summaries=summaries,
                panels=result,
            ),
            f,
            separators=(",", ":"),
        )
        f.write("\n")
    print(
        {
            m: s["endpoints"]["reserved_h32"]["credit"]
            for m, s in pooled["measured_relative"].items()
        }
    )


if __name__ == "__main__":
    main()
