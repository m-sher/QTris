"""Evaluate complete fifteen-lock alternatives at public PC10 starting positions."""

import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

from anchor_tilings import TileSet
from chain_audit import PIECES, landing, payable, score, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import lock_keys, public_roots
from retro_book import MIRROR, compile_layout, score_lock
from retro_reentry import load_rollout


def reflected(shapes):
    return [
        (
            PIECES.index(MIRROR[kind]),
            sum(
                1 << (10 * (i // 10) + 9 - i % 10) for i in range(60) if mask & (1 << i)
            ),
        )
        for kind, mask in shapes
    ]


def compile_routes(records):
    engine = load_rollout()
    edges = defaultdict(dict)
    for record in records:
        if len(record["tiles"]) != 15:
            raise ValueError("Expected a six-row, fifteen-piece discovery layout")
        for tiles in (record["tiles"], reflected(record["tiles"])):
            g = compile_layout(engine, TileSet(tiles))
            for mask, options in g["edges"].items():
                depth = mask.bit_count()
                board = tuple(g["boards"][mask])
                for dst, kind, swap, rows, base, keys in options:
                    after = tuple(g["boards"][dst])
                    if not after and depth != 14:
                        continue
                    index = (depth, board, kind, int(swap))
                    result = (after, rows, base)
                    if result not in edges[index] or len(keys) < len(
                        edges[index][result]
                    ):
                        edges[index][result] = tuple(keys)
    return edges


def solve(edges, draws, hand, start_combo):
    @cache
    def best(i, board, hold, combo):
        if i == len(draws):
            return (0, ()) if not board else (-1, ())
        top, route = -1, ()
        active = draws[i]
        for swap, piece, next_hold in ((0, active, hold), (1, hold, active)):
            for (after, rows, base), keys in edges.get(
                (i, board, piece, swap), {}
            ).items():
                _, next_combo, hit = score_lock(4, combo, rows, base)
                tail, following = best(i + 1, after, next_hold, next_combo)
                if tail >= 0 and hit + bool(rows) + tail > top:
                    top = hit + bool(rows) + tail
                    route = (keys, *following)
        return top, route

    return best(0, (), hand, start_combo)


def verify(game, index, raw, hand, bank, combo, keys, rules, environment):
    board = [0] * 40
    initial = bank
    ledger = list(game["trajectory"][:index])
    generated = 0
    for i, (active, path) in enumerate(zip(raw, keys, strict=True)):
        natural = lock_keys(path)
        swap = natural[0] == 1
        original = game["trajectory"][index + i]
        before = original["pieces_before"].copy()
        before[1] = hand
        move, cells = landing(
            board, hand if swap else active, natural[int(swap) :], rules
        )
        if swap:
            hand = active
        for row, col in cells:
            board[row] |= 1 << col
        after = [row for row in board if row != 1023]
        rows = 40 - len(after)
        board = [0] * rows + after
        (next_bank, combo, hit), _, _ = score(
            rows, move[-1], not any(board), bank, combo
        )
        if next_bank < bank or bool(any(board)) != (i < 14):
            raise ValueError(
                "Wrong first empty return or spent B2B in fifteen-lock path"
            )
        bank = next_bank
        generated += hit
        after = original["pieces_after"].copy()
        after[1] = hand
        ledger.append(
            dict(
                keys=list(natural) + [11] * (15 - len(natural)),
                board=board.copy(),
                effect=[bank, combo, rows, hit, 0],
                pieces_before=before,
                pieces_after=after,
            )
        )
    verify_keys(
        dict(
            game,
            trajectory=ledger,
            locks=len(ledger),
            realized_attack=sum(e["effect"][3] for e in ledger),
            terminal_bank=bank,
            cashable_terminal_surge_potential=payable(bank),
        ),
        environment,
        rules,
    )
    return generated + bank - initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_bytes())
    records = corpus["cycles"]["15"]
    excluded = set(corpus["excluded_seeds"])
    discovery = {r["seed"] for record in records for r in record["routes"]}
    if discovery & excluded:
        raise ValueError("Held-out seeds appear in the discovery corpus")
    edges = compile_routes(records)
    print("compiled", len(edges), flush=True)
    rules, environment = shapes_and_kicks(), core()
    cases = []
    for path in args.traces:
        for game in json.loads(path.read_bytes())["episodes"]:
            if game["seed"] not in excluded:
                raise ValueError("Only held-out seeds are eligible")
            trace = game["trajectory"]
            queries = {
                q["lock"]: q
                for q in game["book"]["queries"]
                if q["entering"] and q["mature"] and q.get("total_future_suffixes")
            }
            for i, board, bank, combo, pieces, _ in public_roots(game, rules):
                if i + 1 not in queries or i + 15 > len(trace):
                    continue
                if any(board) or not pieces[1] or bank < 4:
                    raise ValueError("Unexpected warm entry")
                query = queries[i + 1]
                if trace[i]["decision_reason"] != "pc_book_warm" or lock_keys(
                    trace[i]["keys"]
                ) != tuple(query["keys"]):
                    raise ValueError(
                        "Warm forecast differs from the played PC10 action"
                    )
                future = trace[i : i + 15]
                raw = tuple(e["pieces_before"][0] for e in future)
                credit, keys = solve(edges, raw, pieces[1], combo)
                if (
                    keys
                    and verify(
                        game, i, raw, pieces[1], bank, combo, keys, rules, environment
                    )
                    != credit
                ):
                    raise ValueError("Native graph and independent keys disagree")
                cases.append(
                    dict(
                        seed=game["seed"],
                        lock=i + 1,
                        oracle_credit=credit,
                        keys=keys,
                        pc10_forecast=query["completion_probability"],
                        recorded_credit=sum(e["effect"][3] for e in future)
                        + future[-1]["effect"][0]
                        - bank,
                        recorded_stock=sum(
                            row.bit_count() for row in future[-1]["board"]
                        ),
                    )
                )
    args.output.write_text(
        json.dumps(
            dict(
                corpus_sha256=sha256(args.corpus.read_bytes()).hexdigest(),
                traces={
                    p.name: sha256(p.read_bytes()).hexdigest() for p in args.traces
                },
                typed_board_keys=len(edges),
                cases=cases,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
