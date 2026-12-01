"""Benchmark a reserve-only seven-lock finish against all legal last reveals."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

from chain_audit import payable, shapes_and_kicks
from column_pc_repair import ColumnPC
from combo_refill_play import fixture, replay
from mcts_pc_options import lock_keys
from retro_book import revealed
from revealed_survival_audit import masks, offers
from terminal_index_benchmark import digest, install
from verify_departure_contingency import root_supply, step
from visible_survival_audit import core, real_replay, root


BUDGETS = (8, 40, 75, 600)
CAPPED = {"deadline", "nodes"}
OPTIMAL_MS = 1800


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def setup(game, index):
    trace = game["trajectory"]
    start = index - 3
    bank = trace[index - 1]["effect"][0]
    prior = trace[start - 1]
    assert not any(prior["board"]) and prior["effect"][0] >= 4
    assert all(e["effect"][4] == 0 for e in trace[start : index + 7])
    sunk = sum(e["effect"][3] for e in trace[start:index]) + (
        payable(bank) - payable(prior["effect"][0])
    )
    assert sunk >= 0
    return sunk, max(0, 12 - sunk)


def played_signature(known, hand, piece, keys):
    result = []
    for active, path in zip((*known, piece), keys, strict=True):
        swap = path[0] == 1
        result.append((hand if swap else active, tuple(path[int(swap) :])))
        if swap:
            hand = active
    return tuple(result), hand


def oracle_roots(source, oracle):
    found = set()
    for arm, games in oracle["arms"].items():
        for game, saved in zip(source[arm], games, strict=True):
            assert game["seed"] == saved["seed"]
            for row in saved["roots"]:
                claim = row["physical"]
                worlds = len(claim["draws"])
                assert claim["best_wins"] == claim["upper"] and (
                    claim["factual_wins"] == claim["factual_upper"]
                )
                if claim["best_wins"] != worlds or claim["factual_wins"] == worlds:
                    continue
                i = claim["lock"] - 1
                board, raw, hold, _, combo = root(game, i)
                sunk, _ = setup(game, i)
                signature = (
                    game["seed"],
                    i,
                    board,
                    raw,
                    hold,
                    combo,
                    sunk,
                    tuple(claim["best_keys"]),
                )
                if signature not in found:
                    found.add(signature)
                    yield "oracle", arm, game, i, claim
    assert len(found) == 18


def held_out_roots(source, arm, oracle_seeds):
    assert len(source["seeds"]) == 8 and set(source["seeds"]).isdisjoint(oracle_seeds)
    for game in source[arm]:
        trace = game["trajectory"]
        assert not game["own_death"] and not game["breaks"] and not game["misses"]
        for start in range(1, len(trace) - 9):
            before = trace[start - 1]
            if (
                any(before["board"])
                or before["effect"][0] < 4
                or not trace[start]["pieces_before"][1]
            ):
                continue
            index = start + 3
            assert all(trace[i]["pieces_before"][1] for i in range(start, index + 1))
            yield "held_out", arm, game, index, None


def timing(solver, state, target, ms):
    return solver.solve_wild_final(
        *state,
        min_credit=target,
        deadline=perf_counter() + ms / 1000,
        max_nodes=20_000_000,
    )


def result_row(answer):
    plan = answer.plan
    return dict(
        status=answer.status,
        ms=answer.milliseconds,
        nodes=answer.nodes,
        credit=answer.best_credit,
        keys=None
        if plan is None
        else [
            *(s.keys for s in plan.prefix),
            plan.final.keys_with_hold,
        ],
    )


def compare(a, b):
    if a.status not in CAPPED and b.status not in CAPPED:
        assert (a.status, a.best_credit, a.plan) == (b.status, b.best_credit, b.plan)


def event(repair_step):
    s = repair_step
    return dict(
        keys=s.keys,
        board=list(s.board),
        hold=s.hold,
        effect=[s.bank, s.combo, s.lines, s.attack, 0],
    )


def verify_plan(plan, game, index, state, mask, draws, actual, rules, env):
    board, visible, hold, bank, combo = state
    assert len(plan.prefix) == 6
    assert not any(plan.final.board)
    assert sum(s.attack for s in plan.prefix) + plan.final.attack == plan.generated
    assert payable(plan.final.bank) - payable(bank) == plan.payable_delta
    assert plan.generated + plan.payable_delta == plan.credit
    prefix = [event(s) for s in plan.prefix]
    replayed = []
    for piece in draws:
        steps = [*prefix, event(plan.final.resolve(piece, plan.prefix[-1].hold))]
        route = [*visible, piece]
        remaining = revealed(mask, [piece])
        while len(route) < 13:
            following = offers(remaining)[0]
            route.append(following)
            remaining = revealed(remaining, [following])
        assert (
            replay(
                env,
                game["seed"],
                fixture(route, hold, bank, combo),
                route,
                steps,
                board,
                rules,
            )
            == 7
        )
        assert steps[-1]["hold"] == piece
        replayed.append(dict(piece=piece, final_keys=steps[-1]["keys"]))
        if piece == actual:
            verified = real_replay(game, index, [s["keys"] for s in steps], rules, env)
            assert [s["effect"] for s in verified] == [s["effect"] for s in steps]
            assert [s["board"] for s in verified] == [s["board"] for s in steps]
            assert [s["hold"] for s in verified] == [s["hold"] for s in steps]
    return dict(
        generated=plan.generated,
        bank=plan.payable_delta,
        held=plan.final.held,
        draws=replayed,
        early_empty=[i + 1 for i, s in enumerate(prefix) if not any(s["board"])],
    )


def effect_class(state, keys, rules):
    board, visible, hold, bank, combo = state
    return step(board, visible[0], hold, bank, combo, keys, rules)


def factual_coverage(solver, state, keys, draws, target, rules):
    board, hold, bank, combo, _, attack = effect_class(state, keys, rules)
    target = max(0, target - attack - payable(bank) + payable(state[3]))
    branches = {}
    for piece in draws:
        result = solver.solve(
            board,
            (*state[1][1:], piece),
            hold,
            bank,
            combo,
            locks=6,
            min_credit=target,
            deadline=perf_counter() + 0.6,
            max_nodes=20_000_000,
        )
        branches[piece] = result.status
    return branches


def run(case, ordinal, solvers, rules, env):
    cohort, arm, game, index, oracle = case
    trace = game["trajectory"]
    state = root(game, index)
    board, visible, hold, bank, _ = state
    observed, actual, mask, draws = root_supply(game, index)
    assert observed == visible and actual in draws
    assert actual == trace[index + 1]["pieces_before"][-1]
    assert mask == tuple(masks(trace))[index]
    cells = sum(b.bit_count() for b in board)
    assert 0 < cells <= 12 and (cells + 28) in (30, 40) and hold and bank >= 4
    sunk, target = setup(game, index)
    factual = tuple(lock_keys(trace[index]["keys"]))
    row = dict(
        cohort=cohort,
        arm=arm,
        seed=game["seed"],
        lock=index + 1,
        cells=cells,
        bank=bank,
        sunk=sunk,
        target=target,
        known=visible,
        hold=hold,
        mask=mask,
        actual=actual,
        world_count=len(draws),
        factual_keys=factual,
        timing={},
    )
    for j, ms in enumerate(BUDGETS):
        order = tuple(solvers)
        if (ordinal + j) % 2:
            order = order[::-1]
        trials = {name: timing(solvers[name], state, target, ms) for name in order}
        ordinary, filtered = trials["ordinary"], trials["filtered"]
        compare(ordinary, filtered)
        assert all(r.plan is None or r.milliseconds <= ms for r in trials.values())
        row["timing"][ms] = {n: result_row(t) for n, t in trials.items()}

    for ms in BUDGETS[:-1]:
        for name, trial in row["timing"][ms].items():
            if trial["status"] not in CAPPED:
                exact = row["timing"][600][name]
                if exact["status"] not in CAPPED:
                    assert all(
                        trial[k] == exact[k] for k in ("status", "keys", "credit")
                    )

    row["factual_worlds"] = factual_coverage(
        solvers["filtered"], state, factual, draws, target, rules
    )
    row["factual_wins"] = sum(s == "certified" for s in row["factual_worlds"].values())
    row["factual_upper"] = row["factual_wins"] + sum(
        s in CAPPED for s in row["factual_worlds"].values()
    )
    if oracle:
        assert (oracle["sunk"], oracle["mask"], oracle["draws"]) == (
            sunk,
            mask,
            list(draws),
        )
        assert row["factual_wins"] <= oracle["factual_wins"] <= row["factual_upper"]
        best = next(c for c in oracle["candidates"] if c["keys"] == oracle["best_keys"])
        common = []
        for piece in draws:
            branch = best["branches"][str(piece)]
            signature, held = played_signature(
                visible, hold, piece, (best["keys"], *branch["keys"])
            )
            common.append((signature, held))
        row["oracle"] = dict(
            factual_wins=oracle["factual_wins"],
            best_keys=best["keys"],
            canonical_reserve=all(s == common[0][0] for s, _ in common)
            and all(p == h for p, (_, h) in zip(draws, common, strict=True)),
        )
        if filtered.plan:
            effect = effect_class(state, filtered.plan.prefix[0].keys, rules)
            physical = next(
                c
                for c in oracle["candidates"]
                if effect_class(state, c["keys"], rules) == effect
            )
            assert physical["covered"] == len(draws)
            row["oracle"]["same_best_effect"] = physical["keys"] == best["keys"]

    if filtered.plan:
        plan = filtered.plan
        assert plan.credit >= target
        row["certificate"] = verify_plan(
            plan, game, index, state, mask, draws, actual, rules, env
        )
        row["same_factual_effect"] = effect_class(
            state, plan.prefix[0].keys, rules
        ) == effect_class(state, factual, rules)
        assert not row["same_factual_effect"] or row["factual_upper"] == len(draws)
    if oracle and filtered.plan:
        maximum = {
            name: timing(solver, state, None, OPTIMAL_MS)
            for name, solver in solvers.items()
        }
        compare(maximum["ordinary"], maximum["filtered"])
        row["optimum"] = {name: result_row(result) for name, result in maximum.items()}
        optimal = maximum["filtered"].plan
        if optimal is not None:
            assert optimal.credit >= plan.credit
            if optimal != plan:
                row["optimal_certificate"] = verify_plan(
                    optimal, game, index, state, mask, draws, actual, rules, env
                )
    return row


def boundary_checks(source, arm, solvers, rules, env):
    picked = set()
    checks = []
    for game in source[arm]:
        trace = game["trajectory"]
        for i in range(1, len(trace) - 6):
            state = root(game, i)
            board, shown, hand, bank, _ = state
            if not hand:
                continue
            material = 28 + sum(b.bit_count() for b in board)
            if material not in (30, 40, 50, 60, 70):
                continue
            label = material, bank < 0
            if label in picked:
                continue
            picked.add(label)
            trials = {
                name: timing(solver, state, 12, 600) for name, solver in solvers.items()
            }
            ordinary, filtered = trials["ordinary"], trials["filtered"]
            compare(ordinary, filtered)
            result = dict(
                seed=game["seed"],
                lock=i + 1,
                material=material,
                bank=bank,
                trials={name: result_row(answer) for name, answer in trials.items()},
            )
            if filtered.plan:
                known, actual, mask, draws = root_supply(game, i)
                assert known == shown
                result["certificate"] = verify_plan(
                    filtered.plan, game, i, state, mask, draws, actual, rules, env
                )
            checks.append(result)
    return checks


def save(path, report):
    partial = path.with_suffix(".partial")
    payload = json.dumps(report, separators=(",", ":")).encode() + b"\n"
    partial.write_bytes(gzip.compress(payload, mtime=0))
    partial.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in (
        "source",
        "oracle",
        "holdout",
        "tables",
        "ordinary",
        "filtered",
        "output",
    ):
        parser.add_argument(key, type=Path)
    parser.add_argument("--holdout-arm", default="closed")
    parser.add_argument("--oracle-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    source, oracle, holdout = map(load, (args.source, args.oracle, args.holdout))
    assert digest(args.source) == oracle["source"]
    path = args.tables / "physical6-b22.bin"
    layers = install(args.filtered, args.tables, 3, 22, path, True)
    assert {d: len(layer[0]) for d, layer in layers.items()} == {1: 100, 2: 13626, 3: 0}
    solvers = {n: ColumnPC(getattr(args, n)) for n in ("ordinary", "filtered")}
    rules, env = shapes_and_kicks(), core()
    receipts = [
        args.source,
        args.oracle,
        args.holdout,
        args.ordinary,
        args.filtered,
        path,
        args.tables / "physical2",
        args.tables / "physicalwords2",
    ]
    report = dict(
        hashes={p.name: digest(p) for p in receipts},
        holdout_arm=args.holdout_arm,
        budgets=BUDGETS,
        rows=[],
    )
    cases = list(oracle_roots(source, oracle))
    if not args.oracle_only:
        cases.extend(held_out_roots(holdout, args.holdout_arm, set(source["seeds"])))
    for n, case in enumerate(cases):
        row = run(case, n, solvers, rules, env)
        report["rows"].append(row)
        if n < 18 or n % 20 == 0:
            print(
                row["cohort"],
                row["seed"],
                row["lock"],
                [
                    (ms, r["ordinary"]["status"], r["filtered"]["status"])
                    for ms, r in row["timing"].items()
                ],
                flush=True,
            )
            save(args.output, report)
    if not args.oracle_only:
        report["boundary_checks"] = boundary_checks(
            holdout, args.holdout_arm, solvers, rules, env
        )
    print(Counter(r["cohort"] for r in report["rows"]), flush=True)
    save(args.output, report)


if __name__ == "__main__":
    main()
