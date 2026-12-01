"""Replay every lawful four-reveal continuation of the timed root choices."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from functools import cache
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from burst_depth4_anytime_pilot import ARMS, SOURCE, BurstDepth4Overlay, allocate, cases
from live_tsd_union import D, cpu_metadata, digest
from qtris.survival import live_pc10

from chain_audit import payable, score, shapes_and_kicks
from public_pressure_verify import move_board
from revealed_survival_audit import offers
from retro_book import revealed


@cache
def futures(mask, n):
    if not n:
        return ((),)
    return tuple(
        (p, *tail) for p in offers(mask) for tail in futures(revealed(mask, [p]), n - 1)
    )


class AllWorlds:
    def __init__(self, player, index, receipt, rules, piece_type, serialize):
        self.player, self.index, self.rules = player, index, rules
        self.receipt = receipt
        self.piece_type, self.serialize = piece_type, serialize
        self.worlds = {}
        self.decision_us = []
        self.notes = Counter()
        self.root_timed_same_key = False

    def record(self, path, mask, remaining, category, credit, flags):
        for tail in futures(mask, remaining):
            world = "".join(map(str, (*path, *tail)))
            assert world not in self.worlds and len(world) == 4
            self.worlds[world] = [category, credit, flags]

    def play(self, env, bot, position, candidate, keys, draw, expected):
        board = tuple(
            int(sum(bool(v) << i for i, v in enumerate(row)))
            for row in position.features.board
        )
        active, held, *_ = position.observation.pieces
        p = held if candidate.is_hold else active
        shape, lines, spin, swapped = move_board(
            board, active, p, candidate.keys, self.rules
        )
        obs = position.observation
        ledger, _, difficult = score(
            lines, spin, bool(lines and not any(shape)), obs.b2b, obs.combo
        )
        assert swapped == candidate.is_hold and (not lines or difficult)
        assert (*ledger[:2], lines, ledger[2], 0) == tuple(expected)
        branch_env = env.fork()
        branch_env._next_bag = [self.piece_type(draw)]
        branch_bot = bot.fork()
        branch_bot.commit(position, candidate)
        actual = branch_env.play(keys)
        assert not actual.died and not actual.broke
        assert (actual.bank, actual.lines, actual.attack) == tuple(
            expected[j] for j in (0, 2, 3)
        )
        assert actual.observation["b2b_combo_garbage"].tolist() == [
            ledger[0],
            ledger[1],
            0,
        ]
        assert actual.observation["pieces"][-1] == draw
        assert actual.observation["pieces"][1] == (active if swapped else held)
        assert not any(shape[:16])
        assert [
            sum(bool(v) << i for i, v in enumerate(row))
            for row in actual.observation["board"][..., 0]
        ] == shape[16:]
        return branch_env, branch_bot

    def search(self, env, bot, attempt, depth, mask, seen, credit, flags):
        player = self.player
        player.attempt, player.fallback = deepcopy(attempt), bot
        previous_queries = len(player.queries)
        counts = player.counts.copy()
        lock = self.index + depth + 1
        began = perf_counter()
        pos = bot.collect(env.public(), deadline=began + 0.088)
        assert pos.bag_remainders == (mask,)
        if not depth:
            active, held, *preview = pos.observation.pieces
            forecast = {
                key: value
                for key, value in self.receipt["first"].items()
                if key not in ("lock", "entering", "mature", "target")
            }
            rated, _ = player._book_query(
                player.packed.book.roots,
                (active, *preview),
                mask,
                held,
                pos.observation.b2b,
                pos.observation.combo,
                12,
                entry=True,
                deadline=began + 0.082,
            )
            choice = player.packed.action(forecast["edge"], active, held)
            self.root_timed_same_key = bool(rated and rated.keys == choice.keys)
            assert (
                list(choice.keys) == list(self.receipt["keys"][0])[: len(choice.keys)]
            )
            with patch.object(player, "_book_query", return_value=(choice, forecast)):
                pick = player._plan(pos, lock, perf_counter() + 0.082)
            assert pick is not None
        else:
            pick = player._plan(pos, lock, began + 0.082)
        keys = self.serialize(pick[0].keys) if pick else None
        ms = (perf_counter() - began) * 1000
        query = player.queries[-1] if len(player.queries) > previous_queries else {}
        stop = query.get("stopped")
        if depth:
            self.decision_us.append(round(ms * 1000))
            self.notes[f"depth{depth}/{stop or 'uncapped'}"] += 1
        # Bit 0 is any continuation deadline; bit 1 is any continuation node cap.
        flags |= int(depth > 0 and stop == "deadline") | (
            int(depth > 0 and stop == "nodes") << 1
        )
        if not pick or (depth and ms > 100):
            reason = next(iter(player.counts - counts), "no_plan")
            if ms > 100:
                reason = "decision_deadline"
                flags |= 1
            self.record(seen, mask, max(0, 4 - depth), reason, credit, flags)
            return
        cand, _, _, effect = pick
        next_attempt = player.attempt
        attack = effect[3] + payable(effect[0]) - payable(pos.observation.b2b)
        if depth == 9:
            endpoint, _ = self.play(env, bot, pos, cand, keys, offers(mask)[0], effect)
            empty = not endpoint.public()["board"].any()
            category = (
                "nonempty"
                if not empty
                else "target"
                if credit + attack >= 12
                else "low_pc"
            )
            self.record(seen, mask, 0, category, credit + attack, flags)
            return
        draws = offers(mask)
        # Reveals more than ten raw pieces from the entry cannot affect the ten locks.
        for draw in draws if depth < 4 else draws[:1]:
            nxt_env, nxt_bot = self.play(env, bot, pos, cand, keys, draw, effect)
            self.search(
                nxt_env,
                nxt_bot,
                next_attempt,
                depth + 1,
                revealed(mask, [draw]),
                (*seen, draw) if depth < 4 else seen,
                credit + attack,
                flags,
            )


def audit(option, g, i, raw, context, entry, rules):
    from verify_finish_polish import prepared, serialize

    make, pack, lib, openings = option
    bot, env = prepared(g, i, g["locks"], rules)
    args = SimpleNamespace(
        steps=g["locks"],
        nodes=750_000,
        cache_bits=19,
        decision_ms=94,
        planner_ms=82,
        prefetch_forced_exit=True,
        fallback_finish=True,
        warm_credit_target=12,
        anytime_book=True,
    )
    player = make(bot.fork(), pack, lib, args, openings)
    player.reset()
    assert "tensorflow" not in sys.modules
    piece_type = type(env._active_piece.piece_type)
    worlds = AllWorlds(player, i, entry, rules, piece_type, serialize)
    try:
        worlds.search(env, bot, None, 0, context[1], (), 0, 0)
    finally:
        player.close()
    assert len(worlds.worlds) == entry["first"]["total_future_suffixes"]
    ordered = sorted(worlds.decision_us)
    return dict(
        worlds=worlds.worlds,
        notes=worlds.notes,
        root_timed_same_key=worlds.root_timed_same_key,
        factual_world="".join(map(str, raw[6:10])),
        max_continuation_ms=ordered[-1] / 1000 if ordered else None,
        queried=len(ordered),
    )


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("receipt", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    prior = json.loads(args.receipt.read_bytes())
    source = json.loads(SOURCE.read_bytes())
    graph = BurstDepth4Overlay()
    with cpu_metadata():
        configs = dict(
            closed=live_pc10._load_planner(D, "closed2649"), expanded=allocate(graph)
        )
    by_seed = {x["seed"]: x for x in prior["samples"] if x["scope"] == "first"}
    starts = [c for c in cases(source) if c[-1] == "first"]
    assert len(starts) == len(by_seed) == 16
    rules = shapes_and_kicks()
    result = dict(timed_source=digest(args.receipt), checked_first_moves=16, rows=[])
    for game, i, raw, context, _ in starts:
        original = by_seed[game["seed"]]
        assert i == original["lock"] - 1
        row = dict(seed=game["seed"], lock=i + 1, arms={})
        for arm in original["order"]:
            row["arms"][arm] = audit(
                configs[arm], game, i, raw, context, original["arms"][arm], rules
            )
        assert (
            row["arms"][ARMS[0]]["worlds"].keys()
            == row["arms"][ARMS[1]]["worlds"].keys()
        )
        result["rows"].append(row)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(args.output)
        print(
            game["seed"],
            i + 1,
            {
                k: Counter(x[0] for x in r["worlds"].values())
                for k, r in row["arms"].items()
            },
            flush=True,
        )
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
