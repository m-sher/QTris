"""Test target-12 public mass for the missing staggered development route."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from burst_depth4_anytime_pilot import cases, cpu_metadata
from live_single_burst_union import (
    D,
    SOURCE,
    FullBurstOverlay,
    append_nodes,
    profiles_by_depth,
)
from live_tsd_union import PaidOverlay, allocate

from burst_depth4_catalog import MIRROR
from burst_depth4_public import graph_edges
from chain_audit import payable, score, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_cold import NativePublic
from retro_reentry import load_rollout
import retro_transforms
import retro_warm
from terminal_tsd_pc2 import pack, rows
from terminal_tsd_pc2_public import public_path
from tsd_discovery_overlay import reflect
from visible_survival_audit import core, real_replay


def gather(game, start, rules):
    before = [0] * 40
    result = []
    for depth, event in enumerate(game["trajectory"][start : start + 10]):
        active, hold = event["pieces_before"][:2]
        keys = lock_keys(event["keys"])
        swap = keys[0] == 1
        p = hold if swap else active
        after, lines, spin, used = move_board(before, active, hold, keys, rules)
        assert used == swap and after == event["board"] and not any(after[:-4])
        _, base, hard = score(lines, spin, bool(lines and not any(after)), 4, -1)
        assert not lines or hard
        result.append(
            (depth, pack(before), pack(after), p, lines, base, keys[int(swap) :])
        )
        before = after
    assert not any(before) and len(result) == 10
    return result


def reflected(saved, rules, engine):
    result = []
    for depth, b, a, p, n, base, _ in saved:
        b, a, p = reflect(b), reflect(a), MIRROR[p]
        batch = engine.enumerate([rows(b)], [(p, p, 1, 2, 3, 4, 5)], [4], [-1])
        witnesses = []
        for j, move in enumerate(batch.moves):
            if (
                move[0]
                or batch.effects[j, 4]
                or batch.effects[j, 2] != n
                or pack(batch.boards[j]) != a
            ):
                continue
            _, got, _ = score(n, int(move[-1]), not a, 4, -1)
            if got == base:
                witnesses.append(lock_keys(batch.keys[j].tolist()))
        if not witnesses:
            return None
        keys = min(witnesses, key=lambda k: (len(k), k))
        next_board, lines, spin, swap = move_board(rows(b), p, p, keys, rules)
        assert rows(a) == next_board and lines == n and not swap
        assert score(n, spin, bool(n and not a), 4, -1)[1] == base
        result.append((depth, b, a, p, n, base, keys))
    return result


class ExtraStagger(PaidOverlay):
    def __init__(self, routes):
        self.routes = routes

    def records(self):
        yield from (("staggered", edge) for edge in graph_edges(self.routes))


class FullWithStagger(FullBurstOverlay):
    def __init__(self, routes):
        super().__init__()
        self.extra = ExtraStagger(routes)

    def apply(self, book):
        super().apply(book)
        with patch.object(retro_transforms, "expand_nodes", append_nodes):
            self.extra.apply(book)


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("facts", "baseline", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    census = json.loads(args.facts.read_bytes())
    baseline = json.loads(args.baseline.read_bytes())
    selected = json.loads(SOURCE.read_bytes())
    available = {}
    for name, digest in census["sources"].items():
        f = D / name
        assert sha256(f.read_bytes()).hexdigest() == digest
        data = json.loads(f.read_bytes())
        if "episodes" in data:
            available.update({g["seed"]: g for g in data["episodes"]})
    assert len(available) == 24 and set(available).isdisjoint(selected["seeds"])
    rules, env = shapes_and_kicks(), core()
    engine = load_rollout()
    raw = []
    discoveries = []
    for game in census["arms"]["discovery"]["games"]:
        for row in game["rows"]:
            if not (row["staggered"] and row["credit"] >= 12 and row["missing_full"]):
                continue
            source = available[game["seed"]]
            begin = row["lock"] - 1
            record = gather(source, begin, rules)
            proof = real_replay(
                source,
                begin,
                [e["keys"] for e in source["trajectory"][begin : begin + 10]],
                rules,
                env,
            )
            assert not any(proof[-1]["board"])
            raw.extend(record)
            mirror = reflected(record, rules, engine)
            if mirror:
                raw.extend(mirror)
            discoveries.append(
                dict(
                    seed=game["seed"],
                    lock=row["lock"],
                    mirrored=mirror is not None,
                    credit=row["credit"],
                )
            )
    assert len(discoveries) == 1
    graph = FullWithStagger(raw)
    with (
        cpu_metadata(),
        patch.object(retro_warm, "inventory_profiles", profiles_by_depth),
    ):
        _, packed, library, _ = allocate(graph)
    assert (
        sha256(Path(library._name).read_bytes()).hexdigest()
        == baseline["ordinary_sha256"]
    )
    result = dict(
        facts_sha256=sha256(args.facts.read_bytes()).hexdigest(),
        baseline_sha256=sha256(args.baseline.read_bytes()).hexdigest(),
        source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        claims=discoveries,
        proposals=len(raw),
        additions=graph.extra.novel,
        nodes=len(packed.book.nodes),
        covered=[],
    )
    print("new edges", graph.extra.novel, discoveries, flush=True)
    with NativePublic(library, packed) as solver:
        for (game, i, raw, context, scope), ref in zip(
            cases(selected), baseline["parity"], strict=True
        ):
            assert (game["seed"], i + 1, scope) == (
                ref["seed"],
                ref["lock"],
                ref["scope"],
            )
            act, result_row = solver.decide(
                packed.book.roots,
                *context,
                12,
                nodes=20_000_000,
                deadline=perf_counter() + 6,
            )
            assert result_row["stopped"] is None
            old = ref["old"]
            assert result_row["total_future_suffixes"] == old["total_future_suffixes"]
            assert result_row["target_suffixes"] >= old["target_suffixes"]
            trial = dict(
                seed=game["seed"],
                lock=i + 1,
                scope=scope,
                worlds=result_row["total_future_suffixes"],
                base=old["target_suffixes"],
                new=result_row["target_suffixes"],
                same_keys=(list(act.keys) if act else None) == old["keys"],
            )
            if trial["new"] > trial["base"]:
                continuation = public_path(
                    game,
                    i,
                    raw,
                    context,
                    solver,
                    act,
                    result_row,
                    rules,
                    env,
                    credit_target=12,
                )
                original = game["trajectory"][i : i + 10]
                trial["natural"] = dict(
                    continuation=continuation,
                    factual_generated=sum(e["effect"][3] for e in original),
                    factual_bank_delta=(
                        payable(original[-1]["effect"][0]) - payable(context[-2])
                    ),
                    factual_empty=not any(original[-1]["board"]),
                )
            result["covered"].append(trial)
            print(trial, flush=True)
    with args.output.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
