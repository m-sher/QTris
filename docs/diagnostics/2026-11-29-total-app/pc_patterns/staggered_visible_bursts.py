"""Measure new staggered options from real six-piece public states after four builds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from burst_depth4_catalog import origins
from burst_depth4_public import graph_edges, host_prefix, known_routes
from burst_public_value import overlay
from chain_audit import payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from single_burst_public import single_edges
from staggered_burst_facts import read, staggered
from terminal_tsd_pc2 import pack
from terminal_tsd_pc2_public import (
    Book,
    P,
    atlas_book,
    board_key,
    closed2649,
    records,
    rows,
)
from visible_survival_audit import core, real_replay


def books():
    baseline, hashes = closed2649()
    ninth, earlier, catalog, mixed, singles = (
        P / name
        for name in (
            "terminal_tsd_pc2_prefix_atlas01.json.gz",
            "burst_discovery_overlay01.json.gz",
            "burst_depth4_catalog197_01.json.gz",
            "global_burst_prefix01.json.gz",
            "single_burst_full01.npz",
        )
    )
    hashes.update(
        {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (ninth, earlier, catalog, mixed, singles)
        }
    )
    graph = read(catalog)
    edges = [*records(baseline), *atlas_book(read(ninth)), *overlay(read(earlier))]
    existing = {b for node in edges for d, b in node[:2] if d == 4}
    missing = {
        m for m in graph["discovery"]["anchors"] if board_key(rows(m)) not in existing
    }
    edges.extend(graph_edges(host_prefix(graph["prefix_records"], missing)))
    edges.extend(graph_edges(graph["suffix_records"]))
    first = Book(edges)
    edges.extend(overlay(read(mixed)))
    edges.extend(single_edges(singles))
    complete = Book(edges)
    return ("wildcard", first), ("full", complete), hashes


def bound(book):
    index = {node: j for j, node in enumerate(book.nodes)}

    @lru_cache(maxsize=4096)
    def score(mask, raw, hold, combo):
        witness = known_routes(book, index, mask, raw, hold, combo)
        return 0 if witness is None else witness[0]

    return score


def save(path, report):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    tmp.replace(path)


def verify(game, j, plan, rules, env, prefix_lines=(0, 0, 0, 0)):
    keys = [s.keys for s in plan.steps]
    replay = real_replay(game, j, keys, rules, env)
    for expected, factual in zip(plan.steps, replay, strict=True):
        assert (
            list(expected.board),
            expected.hold,
            [expected.bank, expected.combo, expected.lines, expected.attack, 0],
        ) == (factual["board"], factual["hold"], factual["effect"])
    assert all(not any(e["board"][:-4]) and not e["break_bank"] for e in replay)
    assert all(any(e["board"]) for e in replay[:-1]) and not any(replay[-1]["board"])
    lines = [*prefix_lines, *(e["effect"][2] for e in replay)]
    assert sum(lines) == 4 and staggered(lines)
    assert plan.generated + plan.payable_delta == plan.credit
    return dict(
        keys=keys,
        generated=plan.generated,
        net_bank=plan.payable_delta,
        credit=plan.credit,
        lines=lines,
        exit_hold=plan.steps[-1].hold,
        exit_combo=plan.steps[-1].combo,
    )


def positive_controls(facts_file, inputs, data, solver, rules, env):
    facts = read(facts_file)
    assert facts["sources"] == inputs
    controls = {}
    for arm, games in data.items():
        for g, observed in zip(games, facts["arms"][arm]["games"], strict=True):
            assert g["seed"] == observed["seed"]
            for row in observed["rows"]:
                lines = row["lines"]
                if not (
                    row["staggered"] and row["credit"] >= 12 and not any(lines[:4])
                ):
                    continue
                name = "".join(map(str, lines))
                if name in controls:
                    continue
                j = row["lock"] + 3
                assert j - 4 in {position for position, _, _ in origins(g)}
                trace = g["trajectory"]
                active, hold, *preview = trace[j]["pieces_before"]
                bank, combo = trace[j - 1]["effect"][:2]
                r = solver.solve(
                    trace[j - 1]["board"],
                    (active, *preview),
                    hold,
                    bank,
                    combo,
                    locks=6,
                    deadline=perf_counter() + 0.5,
                    min_credit=12,
                    max_nodes=3_000_000,
                )
                assert r.plan is not None and r.plan.credit >= 12
                controls[name] = dict(
                    arm=arm,
                    seed=g["seed"],
                    lock=row["lock"],
                    factual=row["credit"],
                    milliseconds=r.milliseconds,
                    **verify(g, j, r.plan, rules, env),
                )
    return controls


def after_single(data, old, new, solver, rules, env):
    results = []
    for arm, games in data.items():
        for game in games:
            trace = game["trajectory"]
            for i in range(1, len(trace) - 9):
                previous, prefix = trace[i - 1], trace[i : i + 4]
                start_bank = previous["effect"][0]
                lines = tuple(e["effect"][2] for e in prefix)
                if (
                    start_bank < 4
                    or not prefix[0]["pieces_before"][1]
                    or any(previous["board"])
                    or lines != (0, 0, 0, 1)
                ):
                    continue
                board = prefix[-1]["board"]
                active, hold, *preview = trace[i + 4]["pieces_before"]
                assert hold and not any(board[:-4])
                assert sum(b.bit_count() for b in board) == 6
                bank, combo = prefix[-1]["effect"][:2]
                assert bank > start_bank
                paid = sum(e["effect"][3] for e in prefix) + (
                    payable(bank) - payable(start_bank)
                )
                raw = (active, *preview)
                mask = pack(board)
                original = trace[i : i + 10]
                r = solver.solve(
                    board,
                    raw,
                    hold,
                    bank,
                    combo,
                    locks=6,
                    deadline=perf_counter() + 0.22,
                    min_credit=12 - paid,
                    max_nodes=3_000_000,
                )
                assert r.status not in ("deadline", "nodes")
                row = dict(
                    arm=arm,
                    seed=game["seed"],
                    lock=i + 1,
                    paid=paid,
                    wildcard=old(mask, raw, hold, combo),
                    full=new(mask, raw, hold, combo),
                    factual=sum(e["effect"][3] for e in original)
                    + payable(original[-1]["effect"][0])
                    - payable(start_bank),
                    status=r.status,
                    best_suffix=r.best_credit,
                    ms=r.milliseconds,
                )
                if r.plan is not None and r.plan.credit + paid >= 12:
                    row["suffix"] = verify(game, i + 4, r.plan, rules, env, lines)
                    row["total"] = r.plan.credit + paid
                results.append(row)
    return results


def diagnostic(game, before, after, solver, rules, env):
    trace = game["trajectory"]
    results = []
    count = Counter()
    for i, mask, _ in origins(game):
        j = i + 4
        count["positions"] += 1
        active, hold, *preview = trace[j]["pieces_before"]
        raw = (active, *preview)
        bank, combo = trace[j - 1]["effect"][:2]
        assert bank >= 4 and combo == -1
        old = before(mask, raw, hold, combo)
        new = after(mask, raw, hold, combo)
        assert new >= old
        count["wildcard12"] += old >= 12
        count["full12"] += new >= 12
        if new >= 12:
            continue
        count["examined"] += 1
        actual = trace[i : i + 10]
        real_attack = sum(e["effect"][3] for e in actual)
        real_bank = payable(actual[-1]["effect"][0]) - payable(bank)
        row = dict(
            lock=i + 1,
            prefix=mask,
            known=raw,
            hold=hold,
            bank=bank,
            wildcard=old,
            full=new,
            factual=real_attack + real_bank,
            factual_empty=not any(actual[-1]["board"]),
            searches=[],
        )
        for ms in (40, 220):
            r = solver.solve(
                trace[j - 1]["board"],
                raw,
                hold,
                bank,
                combo,
                locks=6,
                deadline=perf_counter() + ms / 1000,
                min_credit=12,
                max_nodes=3_000_000,
            )
            row["searches"].append(
                dict(
                    budget=ms,
                    ms=r.milliseconds,
                    nodes=r.nodes,
                    status=r.status,
                    best=r.best_credit,
                )
            )
            if r.plan is not None and r.plan.credit >= 12:
                row.update(verify(game, j, r.plan, rules, env))
                count["staggered12"] += 1
                count["core_keys"] += j + len(row["keys"])
                break
            if r.status not in ("deadline", "nodes"):
                break
        count["last_" + row["searches"][-1]["status"]] += 1
        results.append(row)
    return dict(seed=game["seed"], counts=count, rows=results)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("confirmation", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("discovery", type=Path, nargs="+")
    p.add_argument("--positive-controls", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    files = [*sorted(args.discovery), args.confirmation]
    inputs = {f.name: sha256(f.read_bytes()).hexdigest() for f in files}
    data = defaultdict(list)
    for path in sorted(args.discovery):
        data["discovery"].extend(read(path)["episodes"])
    source = read(args.confirmation)
    for arm in ("selected", "paired_fit"):
        data[arm] = source[arm]
    train = {g["seed"] for g in data["discovery"]}
    validation = {g["seed"] for a in ("selected", "paired_fit") for g in data[a]}
    assert len(train) == 24 and len(validation) == 16 and train.isdisjoint(validation)
    solver = ColumnPC(args.library)
    rules, env = shapes_and_kicks(), core()
    if args.positive_controls:
        save(
            args.output,
            dict(
                library=sha256(args.library.read_bytes()).hexdigest(),
                sources=inputs,
                controls=positive_controls(
                    args.positive_controls, inputs, data, solver, rules, env
                ),
            ),
        )
        return
    (_, baseline), (_, extended), hashes = books()
    old, new = bound(baseline), bound(extended)
    report = dict(
        sources=inputs,
        graphs=hashes,
        library=sha256(args.library.read_bytes()).hexdigest(),
        after_single=after_single(data, old, new, solver, rules, env),
        arms={},
    )
    for arm, games in data.items():
        output = report["arms"][arm] = []
        for g in games:
            row = diagnostic(g, old, new, solver, rules, env)
            output.append(row)
            print(arm, g["seed"], row["counts"], flush=True)
            save(args.output, report)


if __name__ == "__main__":
    main()
