"""Replay the warm depth-three H7 intervention under every lawful seventh reveal."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from gzip import decompress
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

from burst_depth4_anytime_pilot import D, BurstDepth4Overlay, allocate, cpu_metadata
from live_single_burst_union import compile_indexed
from terminal_index_finish_panel import (
    Controller,
    MatchedEnv,
    PressureLaw,
    advance,
    serialize,
)
from warm_h7 import board_word_ints, h7_factory

from chain_audit import payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from pc10_early_pc5 import replay
from revealed_survival_audit import offers
from retro_book import revealed
from retro_warm import load_library
from terminal_index_benchmark import digest, install
from visible_survival_audit import core, real_replay

SOURCE = D / "live_terminal_finisher512_16.json.gz"
VERIFIED = D / "live_terminal_finisher512_16_verified.json"
INDEX = Path("build/pc10-research/reverse-terminal")
WILD = Path("build/pc10-research/wild-terminal/filtered.so")
KNOWN_BINARY = "b04440bd7e83f1a7a8928504f703c5abb42ca9cb0c57b3825b971484f885e744"
BELLMAN = "5f527f35c281b8727aa88fce48ec82048218408243a28ae002aa3a6a108528ea"
CAP = 512


def actual_roots(game):
    trace = game["trajectory"]
    for r in game["book"]["attempts"]:
        i = r["start_lock"] + 2
        if r["mature"] and r["locks"] >= 3 and i + 7 <= len(trace):
            assert all(e["decision_reason"] == "pc_book_warm" for e in trace[i - 3 : i])
            yield i, r


def attempt_at(trace, i, record, type_, nodes):
    start = i - 3
    board = board_word_ints(trace[i - 1]["board"])
    hand = trace[i]["pieces_before"][1]
    bank, combo = trace[i - 1]["effect"][:2]
    initial_bank = trace[start - 1]["effect"][0]
    assert initial_bank == record["start_bank"]
    return type_(
        number=record["number"],
        start_lock=start + 1,
        start_bank=initial_bank,
        target=record["target"],
        mature=True,
        root_forecast=record["first_forecast"],
        states=(nodes[3, board],),
        board=board,
        hold=hand,
        bank=bank,
        combo=combo,
        raw_prefix=tuple(trace[i - 1]["pieces_before"][2:]),
        attack=sum(e["effect"][3] for e in trace[start:i]),
        proposals=[
            (
                j + 1,
                tuple(e["keys"][: e["keys"].index(10) + 1]),
                e["effect"],
                board_word_ints(e["board"]),
                e["pieces_after"][1],
            )
            for j, e in enumerate(trace[start:i], start)
        ],
    )


def choice_summary(player, position, attempt, index):
    player.attempt = deepcopy(attempt)
    player.queries.clear()
    started = perf_counter()
    pick = player._plan(position, index + 1, started + 0.082)
    keys = serialize(pick[0].keys) if pick else None
    elapsed = (perf_counter() - started) * 1000
    out = dict(
        decision_ms=elapsed,
        graph=player.queries[-1] if player.queries else None,
        keys=keys.tolist() if pick else None,
        effect=pick[3] if pick else None,
        board=pick[2].board if pick else None,
        hold=pick[2].held if pick else None,
    )
    assert not pick or elapsed <= 100
    return pick, out


def legal_frame(six, mask, seventh):
    raw = [*six, seventh]
    remainder = revealed(mask, [seventh])
    while len(raw) < 13:
        p = min(offers(remainder))
        raw.append(p)
        remainder = revealed(remainder, [p])
    return raw


def branch(player, first, pos, bot, environment, raw, index, rules, core_type):
    env, bot = environment.fork(), bot.fork()
    piece_type = type(env._hold_piece)
    board = tuple(
        sum(bool(b) << i for i, b in enumerate(row)) for row in pos.features.board
    )
    initial = pos.observation
    root = (*raw[:6],)
    old = pos
    steps = []
    maximum_ms = 0
    for j in range(7):
        if j:
            started = perf_counter()
            pos = bot.collect(env.public(), deadline=started + 0.088)
            choice = player._plan(pos, index + j + 1, started + 0.082)
            assert choice is not None
        else:
            started = perf_counter()
            choice = first
        candidate, _, action, effect = choice
        key_array = serialize(candidate.keys)
        elapsed = (perf_counter() - started) * 1000
        assert elapsed <= 100
        maximum_ms = max(maximum_ms, elapsed)
        bot.commit(pos, candidate)
        env._next_bag = [piece_type(raw[6 + j])]
        actual = env.play(key_array)
        assert not actual.died and not actual.broke
        full = [0] * (40 - len(action.board)) + list(action.board)
        steps.append(
            dict(keys=key_array.tolist(), board=full, effect=effect, hold=action.held)
        )
    state = (root, old.bag_remainders[0], initial.pieces[1], initial.b2b, initial.combo)
    assert replay(core_type, 1, state, raw, steps, board, rules) == 7
    assert player.h7 is None and player.attempt is None and not any(steps[-1]["board"])
    return steps, maximum_ms


def validate_worlds(player, first, position, bot, env, seed_game, i, rules, core_type):
    base = deepcopy(player.attempt)
    commitment = deepcopy(player.h7)
    picked = commitment.record
    mask = position.bag_remainders[0]
    outs = []
    factual_next = seed_game["trajectory"][i + 6]["pieces_before"][0]
    for seventh in offers(mask):
        player.attempt, player.h7 = deepcopy(base), deepcopy(commitment)
        raw = legal_frame(commitment.supply, mask, seventh)
        steps, max_ms = branch(
            player, first, position, bot, env, raw, i, rules, core_type
        )
        final = steps[-1]
        assert final["hold"] == seventh
        first_keys = final["keys"][: final["keys"].index(10) + 1]
        reserve = picked["final_reserve"]
        assert (first_keys[0] == 1) == (seventh != reserve)
        if seventh == factual_next:
            actual = real_replay(
                seed_game, i, [s["keys"] for s in steps], rules, core_type
            )
            assert [r["board"] for r in actual] == [s["board"] for s in steps]
            assert [r["effect"] for r in actual] == [s["effect"] for s in steps]
        outs.append(
            dict(
                draw=seventh,
                terminal_keys=first_keys,
                terminal_effect=final["effect"],
                observed=seventh == factual_next,
                max_ms=max_ms,
            )
        )
    assert sum(x["observed"] for x in outs) == 1
    player.h7 = None
    return outs, base, commitment


class Timeout:
    def solve_wild_final(self, *args, **kwargs):
        return SimpleNamespace(plan=None, status="deadline", milliseconds=0.0, nodes=0)


def certify(options, g, rules, core_type, attempts):
    original, modified, timeout, packed, library, openings = options
    args = SimpleNamespace(
        steps=CAP,
        nodes=750_000,
        cache_bits=19,
        decision_ms=94,
        planner_ms=82,
        prefetch_forced_exit=True,
        warm_credit_target=12,
        anytime_book=True,
        fallback_finish=True,
    )
    game = MatchedEnv(g["seed"], PressureLaw(), CAP)
    bot = Controller()
    cases = dict(actual_roots(g))
    actors = {
        label: fn(bot.fork(), packed, library, args, openings)
        for label, fn in (
            ("baseline", original),
            ("candidate", modified),
            ("timeout", timeout),
        )
    }
    nodes = {node: i for i, node in enumerate(packed.book.nodes)}
    for actor in actors.values():
        actor.reset()
        actor.fallback = bot
    outs = []
    try:
        for i, e in enumerate(g["trajectory"]):
            position = bot.collect(game.public())
            if i in cases:
                start = attempt_at(g["trajectory"], i, cases[i], attempts, nodes)
                row = dict(
                    lock=i + 1,
                    original_start=start.start_lock,
                    state=[start.board, start.hold, start.bank, start.combo],
                    decisions={},
                )
                order = (
                    ("baseline", "candidate")
                    if len(outs) % 2 == 0
                    else ("candidate", "baseline")
                )
                picks = {}
                for label in order:
                    picks[label], row["decisions"][label] = choice_summary(
                        actors[label], position, start, i
                    )
                candidate = actors["candidate"]
                row["query"] = (
                    candidate.h7_queries[-1]
                    if candidate.h7_queries
                    and candidate.h7_queries[-1]["lock"] == i + 1
                    else None
                )
                fields = ("keys", "effect", "board", "hold")
                row["same"] = all(
                    row["decisions"]["candidate"][f] == row["decisions"]["baseline"][f]
                    for f in fields
                )
                if candidate.h7 is not None:
                    query = row["query"]
                    row["worlds"], saved, reserve = validate_worlds(
                        candidate,
                        picks["candidate"],
                        position,
                        bot,
                        game,
                        g,
                        i,
                        rules,
                        core_type,
                    )
                    assert all(x["max_ms"] <= 100 for x in row["worlds"])
                    sunk = (
                        start.attack + payable(start.bank) - payable(start.start_bank)
                    )
                    assert query["credit"] + sunk >= start.target
                    if not any("expiry_checked" in x for x in outs):
                        candidate.attempt, candidate.h7 = saved, reserve
                        assert (
                            candidate._plan(position, i + 3, perf_counter() + 0.082)
                            is None
                        )
                        assert candidate.h7 is None and candidate.attempt is None
                        row["expiry_checked"] = True
                        _, fake_deadline = choice_summary(
                            actors["timeout"], position, start, i
                        )
                        assert all(
                            fake_deadline[f] == row["decisions"]["baseline"][f]
                            for f in fields
                        )
                        row["timeout_checked"] = True
                    query["status"] = "completed_all_worlds"
                    candidate.h7 = None
                outs.append(row)
            advance(game, bot, position, e, rules)
    finally:
        for a in actors.values():
            a.close()
    return outs


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    raw = decompress(SOURCE.read_bytes())
    from hashlib import sha256

    proof = json.loads(VERIFIED.read_bytes())
    assert sha256(raw).hexdigest() == proof["raw_sha256"]
    assert not proof["arms"]["guarded"]["totals"]["deaths"]
    source = json.loads(raw)
    assert digest(WILD) == KNOWN_BINARY
    tables = install(WILD, INDEX, 3, 22, INDEX / "physical6-b22.bin", True)
    solver = ColumnPC(WILD)
    so, _ = compile_indexed(args.cache)
    assert digest(so) == BELLMAN
    with cpu_metadata():
        from public_mcts_closed_book import Attempt

        original, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
        modified = h7_factory(original, solver)
        timeout = h7_factory(original, Timeout())
    options = original, modified, timeout, packed, load_library(so), openings
    rules, env_type = shapes_and_kicks(), core()
    result = dict(
        trace_sha256=sha256(raw).hexdigest(),
        wild_sha256=KNOWN_BINARY,
        bellman_sha256=BELLMAN,
        indexed_bytes=tables[3][1].nbytes,
        inputs={
            p.name: digest(p)
            for p in (
                Path(__file__),
                D / "warm_h7.py",
                INDEX / "physical6-b22.bin",
                INDEX / "physical2",
                INDEX / "physicalwords2",
            )
        },
        games=[],
    )
    for game in source["guarded"]:
        rows = certify(options, game, rules, env_type, Attempt)
        result["games"].append(dict(seed=game["seed"], rows=rows))
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(args.output)
        print(
            game["seed"],
            len(rows),
            sum(len(r.get("worlds", ())) for r in rows),
            Counter(r["query"]["status"] for r in rows if r["query"]),
            flush=True,
        )
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
