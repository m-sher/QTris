"""Graft physically verified reserve-final seven-lock repairs into wildcard197."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from gzip import compress
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from burst_depth4_anytime_pilot import (
    BURST,
    CATALOG,
    SOURCE,
    BurstDepth4Overlay,
    cases,
    cpu_metadata,
)
from live_single_burst_union import (
    append_nodes,
    check_opening_ids,
    preserved,
    profiles_by_depth,
)
from live_tsd_union import D, NINTH, PaidOverlay, allocate, digest
from verify_burst_depth4_indexed import compile_indexed

from burst_depth4_catalog import MIRROR
from burst_depth4_public import empty_contexts
from chain_audit import payable, score, shapes_and_kicks
from column_pc_repair import ColumnPC
from combo_refill_play import fixture, replay
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_book import score_lock
from retro_cold import NativePublic
from retro_merge import board_key
from retro_reentry import load_rollout
from terminal_index_benchmark import install
from terminal_tsd_pc2_public import public_path, variants
from verify_departure_contingency import root_supply
from visible_survival_audit import core, root
from wild_terminal_benchmark import CAPPED, load, setup, timing, verify_plan
import retro_transforms
import retro_warm


TARGETS = (12, 14)
SOURCES = tuple(
    D / f"public_finish_retile_closed2649_{name}.json"
    for name in ("dev08", "rep08", "long512_08")
)
REFLECT = tuple(int(f"{i:010b}"[::-1], 2) for i in range(1024))


def full(short):
    return [0] * (40 - len(short)) + list(short)


def geometry(path, tape, hand, bank, combo, rules):
    before = [0] * 40
    route, measured = [], []
    for d, (keys, active) in enumerate(zip(path, tape[:10], strict=True)):
        keys = tuple(lock_keys(keys))
        swap = keys[0] == 1
        piece = hand if swap else active
        after, n, spin, swapped = move_board(before, active, hand, keys, rules)
        assert swapped == swap and bool(any(after)) == (d != 9)
        effect, base, hard = score(n, spin, bool(n and not any(after)), bank, combo)
        assert (not n or hard) and effect[0] >= bank
        assert score_lock(bank, combo, n, base) == effect
        route.append(
            (d, board_key(before), board_key(after), piece, n, base, keys[swap:])
        )
        if swap:
            hand = active
        bank, combo, earned = effect
        measured.append(
            dict(board=after, hold=hand, keys=keys, effect=[bank, combo, n, earned, 0])
        )
        before = after
    assert sum(s["effect"][2] for s in measured) == 4
    return route, measured


def reflector(rules):
    engine = load_rollout()

    @lru_cache(maxsize=8192)
    def witness(before, after, piece, lines, base, swap):
        batch = engine.enumerate(
            [full(before)], [(piece, piece, 1, 2, 3, 4, 5)], [4], [-1]
        )
        options = []
        for j, move in enumerate(batch.moves):
            if move[0] or batch.effects[j, 4] or batch.effects[j, 2] != lines:
                continue
            if board_key(tuple(map(int, batch.boards[j]))) != after:
                continue
            if score(lines, int(move[-1]), not after, 4, -1)[1] != base:
                continue
            keys = tuple(lock_keys(batch.keys[j].tolist()))
            if len(keys) + swap <= 15:
                options.append(keys)
        if not options:
            return None
        keys = min(options, key=lambda k: (len(k), k))
        got, n, spin, h = move_board(full(before), piece, piece, keys, rules)
        assert not h and board_key(got) == after and n == lines
        assert score(n, spin, not after, 4, -1)[1] == base
        return (1, *keys) if swap else keys

    return witness


def mirror_path(route, played, witness):
    result = []
    for (_, before, after, p, n, base, _), w in zip(route, played, strict=True):
        reflected = (
            tuple(REFLECT[row] for row in before),
            tuple(REFLECT[row] for row in after),
        )
        keys = witness(*reflected, MIRROR[p], n, base, int(w["keys"][0] == 1))
        if keys is None:
            return None
        result.append(keys)
    return result


def save(path, result):
    with path.open("xb") as file:
        raw = json.dumps(result, separators=(",", ":")).encode() + b"\n"
        file.write(compress(raw, mtime=0))


def replay_normalized_effects(data, rules):
    checked = Counter()
    for _, (source, target, piece, n, base, keys) in ExtraPaths(data).records():
        swap = keys[0] == 1
        active = piece % 7 + 1 if swap else piece
        after, lines, spin, used = move_board(
            full(source[1]), active, piece, keys, rules
        )
        assert used == swap and board_key(after) == target[1] and lines == n
        assert score(n, spin, bool(n and not any(after)), 4, -1)[1] == base
        checked["hold" if swap else "direct"] += 1
    return checked


def compile_catalog(tables, library, output):
    layers = install(library, tables, 3, 22, tables / "physical6-b22.bin", True)
    assert {d: len(layer[0]) for d, layer in layers.items()} == {1: 100, 2: 13626, 3: 0}
    solver = ColumnPC(library)
    rules, env = shapes_and_kicks(), core()
    mirror = reflector(rules)
    games = [g for p in SOURCES for g in load(p)["episodes"]]
    seeds = {g["seed"] for g in games}
    assert len(games) == len(seeds) == 24 and seeds.isdisjoint(load(SOURCE)["seeds"])
    rows, stats, inventory = [], Counter(), {}
    for game in games:
        for i, tape, context in empty_contexts(game):
            j = i + 3
            sunk, _ = setup(game, j)
            state = root(game, j)
            visible, actual, mask, draws = root_supply(game, j)
            assert state[1] == visible == tape[3:9] and actual == tape[9]
            assert state[2] and state[3] >= 4
            stats["roots"] += 1
            answers, added = {}, {}
            for target in TARGETS:
                query = timing(solver, state, max(0, target - sunk), 600)
                assert query.status not in CAPPED
                answers[target] = dict(
                    status=query.status, nodes=query.nodes, ms=query.milliseconds
                )
                plan = query.plan
                if plan is None:
                    continue
                stats[f"certified{target}"] += 1
                if any(not any(s.board) for s in plan.prefix):
                    stats[f"earlier_empty{target}"] += 1
                    continue
                spot = added.get(plan)
                if spot is not None:
                    spot["targets"].append(target)
                    continue
                checked = verify_plan(
                    plan, game, j, state, mask, draws, actual, rules, env
                )
                stats["world_keys"] += 7 * len(draws)
                original = [e["keys"] for e in game["trajectory"][i:j]]
                keys = [
                    *original,
                    *(s.keys for s in plan.prefix),
                    plan.final.resolve(actual, plan.final.held).keys,
                ]
                hold, bank, combo = context[2:]
                physical, actual_steps = geometry(keys, tape, hold, bank, combo, rules)
                credit = (
                    sum(s["effect"][3] for s in actual_steps)
                    + payable(actual_steps[-1]["effect"][0])
                    - payable(bank)
                )
                assert credit == plan.credit + sunk >= target
                mirrored = mirror_path(physical, actual_steps, mirror)
                total_routes = list(physical)
                if mirrored is not None:
                    raw = tuple(MIRROR[p] for p in tape)
                    extra, actions = geometry(
                        mirrored, raw, MIRROR[hold], bank, combo, rules
                    )
                    assert [s["effect"] for s in actions] == [
                        s["effect"] for s in actual_steps
                    ]
                    assert (
                        replay(
                            env,
                            game["seed"],
                            fixture(raw, MIRROR[hold], bank, combo),
                            raw,
                            actions,
                            [0] * 40,
                            rules,
                        )
                        == 10
                    )
                    stats["mirror_keys"] += 10
                    total_routes.extend(extra)
                for *effect, keys_no_hold in total_routes:
                    sig = tuple(effect)
                    old = inventory.get(sig)
                    if old is None or (len(keys_no_hold), keys_no_hold) < (
                        len(old),
                        old,
                    ):
                        inventory[sig] = keys_no_hold
                added[plan] = dict(
                    targets=[target],
                    credit=credit,
                    sunk=sunk,
                    reserve=checked["held"],
                    actual=actual,
                    draws=list(draws),
                    keys=keys,
                    mirror=mirrored,
                    anchor=physical[3][1],
                )
            rows.append(
                dict(
                    seed=game["seed"],
                    lock=i + 1,
                    answers=answers,
                    routes=list(added.values()),
                )
            )
    stats["certificates"] = sum(len(r["routes"]) for r in rows)
    stats["effects"] = len(inventory)
    stats["anchors"] = len({before for d, before, *_ in inventory if d == 3})
    result = dict(
        sources={p.name: digest(p) for p in SOURCES},
        seeds=sorted(seeds),
        solver=digest(library),
        table_hashes={
            n: digest(tables / n)
            for n in ("physical2", "physicalwords2", "physical6-b22.bin")
        },
        totals=stats,
        roots=rows,
        records=[(*effect, keys) for effect, keys in sorted(inventory.items())],
    )
    print(
        "normalized effects", dict(replay_normalized_effects(result, rules)), flush=True
    )
    save(output, result)
    print(dict(stats), flush=True)


class ExtraPaths(PaidOverlay):
    def __init__(self, data):
        self.data = data

    def records(self):
        for d, before, after, p, n, base, keys in self.data["records"]:
            yield from (
                ("held_finish", r)
                for r in variants(
                    (d, tuple(before)), (d + 1, tuple(after)), p, n, base, tuple(keys)
                )
            )


class Graft(BurstDepth4Overlay):
    def __init__(self, data):
        super().__init__()
        self.seeds.update(data["seeds"])
        self.extra = ExtraPaths(data)

    def apply(self, book):
        super().apply(book)
        existing_nodes = tuple(book.nodes)
        existing_edges = dict(book.edges)
        ids = {node: idx for idx, node in enumerate(existing_nodes)}
        self.new = set()
        for _, (src, dst, piece, lines, base, keys) in self.extra.records():
            before, after = ids.get(src), ids.get(dst)
            uses_hold = keys[0] == 1
            previous = dict(existing_edges.get((before, piece, uses_hold), ()))
            if (after, lines, base) not in previous:
                self.new.add((src, dst, piece, lines, base, uses_hold))
        with patch.object(retro_transforms, "expand_nodes", append_nodes):
            self.extra.apply(book)
        self.untouched = preserved(book, existing_nodes, existing_edges)
        self.new_anchors = len(
            {src for src, *_ in self.new if src[0] == 3 and src not in ids}
        )
        assert len(self.new) == self.extra.novel["held_finish"]


def evaluate(catalog, cache, output):
    data, source = load(catalog), load(SOURCE)
    assert all(digest(p) == data["sources"][p.name] for p in SOURCES)
    original = BurstDepth4Overlay()
    joined = Graft(data)
    assert joined.seeds.isdisjoint(source["seeds"])
    rules, env = shapes_and_kicks(), core()
    index, _ = compile_indexed(cache)
    with (
        cpu_metadata(),
        patch.object(retro_warm, "inventory_profiles", profiles_by_depth),
    ):
        baseline = allocate(original, verify_cpu=True)
        expanded = allocate(joined, verify_cpu=True)
    assert check_opening_ids(baseline, expanded) == (5040, 5040)
    lib = retro_warm.load_library(index)
    proof = dict(
        inputs={
            p.name: digest(p) for p in (catalog, SOURCE, CATALOG, NINTH, BURST, index)
        },
        new_effects=len(joined.new),
        new_anchors=joined.new_anchors,
        old_aliases=joined.untouched,
        nodes=[len(cfg[1].book.nodes) for cfg in (baseline, expanded)],
        effects_by_depth=Counter(edge[0][0] for edge in joined.new),
        rows=[],
    )
    print({k: v for k, v in proof.items() if k != "rows"}, flush=True)
    with NativePublic(lib, baseline[1]) as old, NativePublic(lib, expanded[1]) as new:
        for game, i, raw, context, scope in cases(source):
            row = dict(seed=game["seed"], lock=i + 1, scope=scope, targets={})
            for target in TARGETS:
                results = {}
                for arm, opp in (("wildcard", old), ("graft", new)):
                    action, info = opp.decide(
                        opp.book.roots,
                        *context,
                        target,
                        deadline=perf_counter() + 6,
                        nodes=20_000_000,
                    )
                    assert info["stopped"] is None
                    factual = public_path(
                        game,
                        i,
                        raw,
                        context,
                        opp,
                        action,
                        info,
                        rules,
                        env,
                        credit_target=target,
                    )
                    if factual["status"] == "goal":
                        effects, steps = geometry(
                            factual["keys"], raw, *context[2:], rules
                        )
                        factual["graft_edges"] = sum(
                            ((d, before), (d + 1, after), p, n, b, s["keys"][0] == 1)
                            in joined.new
                            for (d, before, after, p, n, b, _), s in zip(
                                effects, steps, strict=True
                            )
                        )
                    results[arm] = dict(estimate=info, path=factual)
                a, b = (results[arm]["estimate"] for arm in ("wildcard", "graft"))
                assert a["total_future_suffixes"] == b["total_future_suffixes"]
                assert a["target_suffixes"] <= b["target_suffixes"]
                row["targets"][target] = results
            proof["rows"].append(row)
            print(
                game["seed"],
                i + 1,
                [
                    (t, [v["estimate"]["target_suffixes"] for v in x.values()])
                    for t, x in row["targets"].items()
                ],
                flush=True,
            )
    assert len(proof["rows"]) == 31 and "tensorflow" not in sys.modules
    save(output, proof)


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for name, args in (
        ("compile", ("tables", "library", "output")),
        ("evaluate", ("catalog", "cache", "output")),
    ):
        command = sub.add_parser(name)
        for argument in args:
            command.add_argument(argument, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.phase == "compile":
        compile_catalog(args.tables, args.library, args.output)
    else:
        evaluate(args.catalog, args.cache, args.output)


if __name__ == "__main__":
    main()
