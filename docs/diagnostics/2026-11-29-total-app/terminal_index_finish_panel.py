"""Audit the terminal index at the genuine eight-millisecond finisher gate."""

from argparse import ArgumentParser
from collections import Counter
from gzip import decompress
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from live_finish_polish import D

sys.path.insert(0, str(D / "pc_patterns"))
from chain_audit import landing, payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from fallback_finish import FallbackFinish
from terminal_index_benchmark import digest, install
from verify_finish_polish import (
    Controller,
    MatchedEnv,
    PressureLaw,
    board_word,
    exact_action,
    prepared,
    serialize,
)
from visible_survival_audit import core, real_replay

SOURCES = {
    "polish_default": (D / "live_finish_polish512_08.json.gz", "default"),
    "tsd_closed": (D / "live_tsd_union512_08.json.gz", "closed"),
}
DISCOVERY = D / "live_fork_survival_confirm512_16.json"
ARMS = ("control", "guarded")
BITS = 1 << np.arange(10)
CAP = 512


class MeasuredSolver:
    def __init__(self, solver):
        self.solver = solver
        self.queries = []
        self.plan = None

    def solve(self, *args, **kwargs):
        result = self.solver.solve(*args, **kwargs)
        self.queries.append((kwargs["locks"], kwargs["min_credit"], result))
        if result.plan is not None:
            self.plan = result.plan
        return result


def corpus():
    examined = set(json.loads(DISCOVERY.read_bytes())["seeds"])
    for label, (source, arm) in SOURCES.items():
        data = json.loads(decompress(source.read_bytes()))
        assert not examined & set(data["seeds"])
        examined.update(data["seeds"])
        assert data["cap"] == CAP and len(data[arm]) == 8
        for g in data[arm]:
            assert g["locks"] == CAP and not (
                g["censored"] or g["own_death"] or g["breaks"]
            )
            yield label, g


def libraries(folder):
    loaded = install(folder / "guarded.so", folder)
    return {name: ColumnPC(folder / (name + ".so")) for name in ARMS}, loaded


def timed(solver, pos, index, ms):
    wrapped = MeasuredSolver(solver)
    finisher = FallbackFinish(wrapped)
    began = perf_counter()
    move = finisher.choose(
        pos, index + 1, CAP - index, began + ms / 1000, exact_action, board_word
    )
    choice_ms = (perf_counter() - began) * 1000
    keys = serialize(move[0].keys).tolist() if move else None
    elapsed = (perf_counter() - began) * 1000
    result = dict(
        ms=elapsed,
        choice_ms=choice_ms,
        released=bool(move),
        queries=[
            dict(
                locks=h,
                target=t,
                status=q.status,
                best=q.best_credit,
                nodes=q.nodes,
                ms=q.milliseconds,
            )
            for h, t, q in wrapped.queries
        ],
    )
    if move:
        assert wrapped.plan is not None and finisher.events[-1]["played"] == 1
        plan = wrapped.plan
        result.update(
            credit=plan.credit,
            generated=plan.generated,
            bank_gain=plan.payable_delta,
            keys=[keys, *(list(step.keys) for step in plan.steps[1:])],
            native_first=list(plan.steps[0].keys),
            effects=[(s.bank, s.combo, s.lines, s.attack, 0) for s in plan.steps],
            boards=[s.board for s in plan.steps],
            holds=[s.hold for s in plan.steps],
        )
    return result


def advance(game, bot, position, event, rules):
    raw = event["keys"][: event["keys"].index(10) + 1]
    active, held, preview, *_ = event["pieces_before"]
    swap = raw[0] == 1
    piece = (held or preview) if swap else active
    before = tuple(map(int, position.features.board @ BITS))
    pose, _ = landing(before, piece, raw[swap:], rules)
    (candidate,) = (
        c for c in position.candidates if c.placement == pose and c.is_hold == swap
    )
    bot.commit(position, candidate)
    played = game.play(np.asarray(event["keys"], dtype=np.int64))
    assert played.observation["pieces"].tolist() == event["pieces_after"]
    assert ((game._board != 0) @ BITS).tolist() == event["board"]
    assert [
        played.bank,
        int(played.observation["b2b_combo_garbage"][1]),
        played.lines,
        played.attack,
        int(played.died),
    ] == event["effect"]


def counts_at(g, rules, solvers):
    starts = {
        f["start"] - 1: f
        for f in g["book"]["fallback_finishes"]
        if f["played"]
        and g["trajectory"][f["start"] - 1]["decision_reason"] == "public_pc_finish"
    }
    bot, env = Controller(), MatchedEnv(g["seed"], PressureLaw(), CAP)
    rows, eligible = [], Counter()
    for i, e in enumerate(g["trajectory"]):
        obs = env.public()
        assert obs["pieces"].tolist() == e["pieces_before"]
        pos = bot.collect(obs)
        assert pos.coverage_complete and pos.features.known.all() and not pos.timed_out
        category = (
            "start"
            if i in starts
            else "ordinary"
            if e["decision_reason"] == "anytime_mcts"
            else None
        )
        if (
            category
            and pos.observation.b2b >= 4
            and e["pieces_before"][1]
            and pos.features.board.any()
        ):
            eligible[category] += 1
            order = ARMS if eligible[category] % 2 else tuple(reversed(ARMS))
            answers = {arm: timed(solvers[arm], pos, i, 8) for arm in order}
            rows.append(
                dict(
                    index=i, category=category, original=starts.get(i), answers=answers
                )
            )
        advance(env, bot, pos, e, rules)
    assert eligible["start"] == len(starts)
    return dict(seed=g["seed"], eligible=eligible, rows=rows)


def file_hashes(folder):
    names = [
        *(a + ".so" for a in ARMS),
        *(f"compact{x}" for x in (2, 3)),
        *(f"compactwords{x}" for x in (2, 3)),
    ]
    return {name: digest(folder / name) for name in names}


def measure(folder, out):
    rules, (solvers, keep_alive) = shapes_and_kicks(), libraries(folder)
    for solver in solvers.values():
        solver.solve(
            [0] * 39 + [1008],
            (1,),
            1,
            4,
            -1,
            locks=1,
            deadline=perf_counter() + 1,
        )
    hashes = file_hashes(folder)
    result = dict(
        library_inputs=hashes,
        sources={tag: digest(v[0]) for tag, v in SOURCES.items()},
        excluded_source=digest(DISCOVERY),
        budget_ms=8,
        terminal_rows={d: len(b) for d, (b, _) in keep_alive.items()},
        panels={},
    )
    for category, g in corpus():
        row = counts_at(g, rules, solvers)
        result["panels"].setdefault(category, []).append(row)
        tmp = out.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(out)
        print(
            category,
            row["seed"],
            dict(row["eligible"]),
            {
                name: sum(case["answers"][name]["released"] for case in row["rows"])
                for name in ARMS
            },
            flush=True,
        )
    assert "tensorflow" not in sys.modules


def prove_plan(g, i, claim, rules, env):
    actual = real_replay(g, i, claim["keys"], rules, env)
    assert not any(actual[-1]["board"])
    assert not any(r["break_bank"] for r in actual)
    assert [r["board"] for r in actual] == [list(x) for x in claim["boards"]]
    assert [r["effect"] for r in actual] == [list(x) for x in claim["effects"]]
    assert [r["hold"] for r in actual] == claim["holds"]
    start_bank = g["trajectory"][i - 1]["effect"][0]
    generated = sum(r["effect"][3] for r in actual)
    bank_gain = payable(actual[-1]["effect"][0]) - payable(start_bank)
    assert (generated, bank_gain, generated + bank_gain) == (
        claim["generated"],
        claim["bank_gain"],
        claim["credit"],
    )
    cells = sum(m.bit_count() for m in g["trajectory"][i - 1]["board"])
    rows, residue = divmod(cells + 4 * len(actual), 10)
    assert not residue and claim["credit"] >= 2 * rows
    factual = g["trajectory"][i : i + len(actual)]
    gen = sum(e["effect"][3] for e in factual)
    net = gen + payable(factual[-1]["effect"][0]) - payable(start_bank)
    return dict(
        locks=len(actual),
        credit=claim["credit"],
        generated=generated,
        bank=bank_gain,
        factual_generated=gen,
        factual_credit=net,
        factual_stock=sum(m.bit_count() for m in factual[-1]["board"]),
        same_hold=actual[-1]["hold"] == factual[-1]["pieces_after"][1],
        same_combo=actual[-1]["effect"][1] == factual[-1]["effect"][1],
    )


def compare(folder, path, out):
    data = json.loads(path.read_bytes())
    assert data["library_inputs"] == file_hashes(folder)
    assert data["sources"] == {tag: digest(v[0]) for tag, v in SOURCES.items()}
    rules, env = shapes_and_kicks(), core()
    solvers, keep_alive = libraries(folder)
    assert data["terminal_rows"] == {str(d): len(b) for d, (b, _) in keep_alive.items()}
    truth = {(label, g["seed"]): g for label, g in corpus()}
    result = dict(source=digest(path), rows=[])
    for label, games in data["panels"].items():
        for g in games:
            factual = truth[label, g["seed"]]
            for row in g["rows"]:
                index = row["index"]
                offered = {
                    name: r for name, r in row["answers"].items() if r["released"]
                }
                if not offered:
                    continue
                verified = dict(
                    panel=label, seed=g["seed"], index=index, category=row["category"]
                )
                verified["timed"] = {
                    name: prove_plan(factual, index, r, rules, env)
                    for name, r in offered.items()
                }
                fields = ("keys", "credit", "effects", "boards", "holds")
                same = len(offered) == 2 and all(
                    offered[ARMS[0]].get(k) == offered[ARMS[1]].get(k) for k in fields
                )
                verified["same_timed"] = same
                if not same:
                    bot, game = prepared(factual, index, CAP, rules)
                    pos = bot.collect(game.public())
                    rerun = {
                        name: timed(solvers[name], pos, index, 500) for name in ARMS
                    }
                    verified["relaxed"] = rerun
                    for name, response in rerun.items():
                        if response["released"]:
                            prove_plan(factual, index, response, rules, env)
                result["rows"].append(verified)
    assert "tensorflow" not in sys.modules
    with out.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    if args.verify:
        return compare(args.folder, args.verify, args.output)
    return measure(args.folder, args.output)


if __name__ == "__main__":
    main()
