"""Choose a B2B-safe fourth lock from certified branches over one unseen draw."""

from argparse import ArgumentParser
from collections import Counter
from ctypes import CDLL, c_double, c_int
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from chain_audit import payable, score, shapes_and_kicks
from column_pc_repair import ColumnPC, RepairStep
from departure_contingency_atlas import TerminalRank
from mcts_pc_options import lock_keys
from public_pressure_verify import holes, move_board, occupies_spawn_or_height
from retro_reentry import load_rollout
from terminal_tsd_pc2_public import masks, offers
from visible_survival_audit import core, real_replay


SOLVER = "8e0234a8ed2213c6a361e603e3bbf6d1a843466565a1a99165f862dddb278158"
CAPS = (0.001, 0.003, 0.008, 0.020, 0.050)
RESERVE = 0.004
LIMIT = 2_000_000
UNKNOWN = {"deadline", "nodes"}


@dataclass(frozen=True)
class PublicRoot:
    board: tuple[int, ...]
    pieces: tuple[int, ...]
    bank: int
    combo: int
    mask: int
    sunk: int


@dataclass(frozen=True)
class Branch:
    steps: tuple[RepairStep, ...]
    credit: int


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


class Columns:
    def __init__(self, path):
        lab = CDLL(str(path.resolve()))
        self.function = lab.departure_columns
        pointer = np.ctypeslib.ndpointer
        self.function.argtypes = [
            pointer(np.uint16, 2, flags="C_CONTIGUOUS"),
            pointer(np.uint8, 1, flags="C_CONTIGUOUS"),
            c_int,
            pointer(np.uint8, 1, flags="C_CONTIGUOUS"),
            pointer(np.uint8, 1, flags="C_CONTIGUOUS"),
            c_int,
            c_double,
            pointer(np.int8, 2, flags="C_CONTIGUOUS"),
        ]
        self.function.restype = c_int

    def prune(self, candidates, preview, draws, deadline):
        states = np.array([p.board for p in candidates], dtype=np.uint16)
        hold = np.array([p.hold for p in candidates], dtype=np.uint8)
        visible = np.array(preview, np.uint8)
        worlds = np.array(draws, np.uint8)
        status = np.empty((len(candidates), len(draws)), np.int8)
        if self.function(
            states,
            hold,
            len(hold),
            visible,
            worlds,
            len(draws),
            max(0.0, deadline - perf_counter()),
            status,
        ):
            raise RuntimeError("Native column bounds could not initialize")
        return status


def signature(step):
    return step.board, step.hold, step.bank, step.combo, step.lines, step.attack


def root_candidates(root, engine):
    out = {}
    arcs = engine.enumerate([root.board], [root.pieces], [root.bank], [root.combo])
    for index in range(arcs.offsets[-1]):
        bank, combo, lines, attack, died = map(int, arcs.effects[index])
        if died or bank < root.bank:
            continue
        step = RepairStep(
            tuple(lock_keys(arcs.keys[index].tolist())),
            tuple(map(int, arcs.boards[index])),
            int(arcs.next_pieces[index, 1]),
            bank,
            combo,
            lines,
            attack,
        )
        if not step.hold:
            raise ValueError("The fourth-lock policy expects an occupied hold")
        out.setdefault(signature(step), step)
    return list(out.values())


def grade(step):
    seen = covered = 0
    height = 0
    for i, row in enumerate(step.board):
        if row and not height:
            height = len(step.board) - i
        seen |= row
        covered += (seen & ~row).bit_count()
    return covered, height, -step.attack, len(step.keys), step.keys


def earned(step, bank):
    return step.attack + payable(step.bank) - payable(bank)


def choose(root, solver, columns, engine, slot_ms, discovery, guide, child_solver):
    start = perf_counter()
    deadline = start + slot_ms / 1000 - RESERVE
    candidates = root_candidates(root, engine)
    enumerated = perf_counter()
    draws = tuple(offers(root.mask))
    checked = Counter()
    if not candidates:
        return dict(elapsed_ms=(perf_counter() - start) * 1000), {}, ()
    preview = root.pieces[2:]
    status = columns.prune(candidates, preview, draws, min(deadline, start + 0.005))
    projected_at = perf_counter()
    projected = status.copy()
    options = [set(np.flatnonzero(row != 0).tolist()) for row in status]
    grades = [grade(step) for step in candidates]
    winner_plans = [dict() for _ in candidates]
    mapping = {signature(step): index for index, step in enumerate(candidates)}
    by_world = sorted(
        range(len(draws)),
        key=lambda w: (sum(w in group for group in options), draws[w]),
    )

    def install(index, world, steps, credit):
        first = candidates[index]
        route = (first, *steps[1:])
        if route[-1].keys[0] == 1:
            holding = route[-2].hold
            for w, p in enumerate(draws):
                assert w in options[index]
                end = route[-1]
                keys = end.keys[1:] if p == holding else end.keys
                winner_plans[index][w] = Branch(
                    (*route[:-1], replace(end, keys=keys, hold=p)), credit
                )
        else:
            assert world in options[index]
            winner_plans[index][world] = Branch(route, credit)

    guide_started = perf_counter()
    if guide is not None:
        suspects = guide.pairs(
            root,
            candidates,
            draws,
            options,
            by_world,
            grades,
            min(deadline, start + 0.014),
        )
        checked["guided_pairs"] = len(suspects)
        support = Counter(i for i, _, _ in suspects)
        suspects.sort(
            key=lambda entry: (
                -support[entry[0]],
                len(entry[2]),
                grades[entry[0]],
                draws[entry[1]],
            )
        )
        end = min(deadline, start + 0.8 * slot_ms / 1000)
        for i, w, targets in suspects:
            if perf_counter() >= end or any(len(c) == len(draws) for c in winner_plans):
                break
            if w in winner_plans[i]:
                continue
            for target in targets:
                now = perf_counter()
                if now >= end:
                    break
                result = guide.route(
                    candidates[i],
                    target,
                    (*preview, draws[w]),
                    root,
                    engine,
                    solver,
                    min(end, now + 0.004),
                )
                checked["guided_targets"] += 1
                if result is not None:
                    steps, credit = result
                    install(i, w, steps, credit)
                    checked["guided_certified"] += 1
                    break
    guide_ended = perf_counter()

    if discovery:
        explore_until = min(deadline, start + slot_ms / 1000 * 0.55)
        active = [w for w in by_world if any(w in group for group in options)]
        for i, world in enumerate(active):
            now = perf_counter()
            if now >= explore_until or any(
                len(plans) == len(draws) for plans in winner_plans
            ):
                break
            if any(world in row for row in winner_plans):
                continue
            end = min(explore_until, now + (explore_until - now) / (len(active) - i))
            answer = solver.solve(
                root.board,
                (root.pieces[0], *preview, draws[world]),
                root.pieces[1],
                root.bank,
                root.combo,
                locks=7,
                deadline=end,
                min_credit=max(0, 12 - root.sunk),
                max_nodes=LIMIT,
            )
            checked["discover:" + answer.status] += 1
            if answer.plan is not None:
                choice = mapping[signature(answer.plan.steps[0])]
                install(
                    choice, world, answer.plan.steps, root.sunk + answer.plan.credit
                )
            elif answer.status not in UNKNOWN:
                for group in options:
                    group.discard(world)

    def best_index():
        return min(
            range(len(candidates)), key=lambda i: (-len(winner_plans[i]), grades[i])
        )

    best = max(map(len, winner_plans))
    child_started = perf_counter()
    child_native_ms = 0.0
    for quantum in CAPS:
        order = sorted(
            range(len(candidates)),
            key=lambda i: (-len(winner_plans[i]), -len(options[i]), grades[i]),
        )
        for i in order:
            if perf_counter() >= deadline:
                break
            if len(options[i]) <= best:
                continue
            for world in by_world:
                if world not in options[i] or world in winner_plans[i]:
                    continue
                now = perf_counter()
                if now >= deadline:
                    break
                candidate = candidates[i]
                first = earned(candidate, root.bank)
                answer = child_solver.solve(
                    candidate.board,
                    (*preview, draws[world]),
                    candidate.hold,
                    candidate.bank,
                    candidate.combo,
                    locks=6,
                    deadline=min(deadline, now + quantum),
                    min_credit=max(0, 12 - root.sunk - first),
                    max_nodes=LIMIT,
                )
                child_native_ms += answer.milliseconds
                checked["target:" + answer.status] += 1
                checked[f"target_budget:{1000 * quantum:g}ms"] += 1
                if answer.plan is not None:
                    install(
                        i,
                        world,
                        (candidate, *answer.plan.steps),
                        root.sunk + first + answer.plan.credit,
                    )
                    best = max(best, len(winner_plans[i]))
                elif answer.status not in UNKNOWN:
                    options[i].discard(world)
                if len(winner_plans[i]) == len(draws) or len(options[i]) <= best:
                    break
        if perf_counter() >= deadline or max(map(len, options)) == best:
            break
    child_ended = perf_counter()

    index = best_index()
    plans = {draws[w]: plan for w, plan in winner_plans[index].items()}
    selected = candidates[index] if plans else None
    keys = (*selected.keys, *((11,) * (15 - len(selected.keys)))) if selected else ()
    geometry = [
        (
            candidate,
            tuple(draws[j] for j, state in enumerate(row) if state == 0),
            tuple(draws[j] for j in options[i]),
        )
        for i, (candidate, row) in enumerate(zip(candidates, projected, strict=True))
    ]
    elapsed = (perf_counter() - start) * 1000
    admitted = bool(plans) and elapsed <= slot_ms
    record = dict(
        elapsed_ms=elapsed,
        selected=admitted,
        candidates=len(candidates),
        projection_rejected=int((projected == 0).sum()),
        projection_open=int((projected < 0).sum()),
        upper=max(map(len, options)),
        selected_upper=len(options[index]) if admitted else 0,
        checked=checked,
        keys=keys if admitted else (),
        stage_ms=dict(
            enumeration=1000 * (enumerated - start),
            projection=1000 * (projected_at - enumerated),
            guided=1000 * (guide_ended - guide_started),
            child_search=1000 * (child_ended - child_started),
            child_native=child_native_ms,
        ),
    )
    return record, plans if admitted else {}, geometry


def public_root(game, i, start, mask):
    trace = game["trajectory"]
    b, c = trace[i - 1]["effect"][:2]
    paid = (
        sum(e["effect"][3] for e in trace[start:i])
        + payable(b)
        - payable(trace[start - 1]["effect"][0])
    )
    pieces = tuple(trace[i]["pieces_before"])
    assert i - start == 3 and b >= 4 and pieces[1]
    return PublicRoot(tuple(trace[i - 1]["board"]), pieces, b, c, mask, paid)


def check_route(root, p, branch, rules):
    board, hand, bank, combo = root.board, root.pieces[1], root.bank, root.combo
    raw = (root.pieces[0], *root.pieces[2:], p)
    value = root.sunk
    for active, step in zip(raw, branch.steps, strict=True):
        obs, lines, spin, swap = move_board(board, active, hand, step.keys, rules)
        nb, nc, attack = score(lines, spin, not any(obs), bank, combo)[0]
        held = active if swap else hand
        assert tuple(obs) == step.board and (nb, nc, lines, attack, held) == (
            step.bank,
            step.combo,
            step.lines,
            step.attack,
            step.hold,
        )
        assert nb >= bank and not occupies_spawn_or_height(obs) and holes(obs) <= 50
        value += attack + payable(nb) - payable(bank)
        board, hand, bank, combo = obs, held, nb, nc
    assert not any(board) and value == branch.credit >= 12


def factual_geometry(game, i, candidates):
    event = game["trajectory"][i]
    target = (tuple(event["board"]), event["pieces_after"][1], *event["effect"][:4])
    (choice,) = [step for step, *_ in candidates if signature(step) == target]
    return choice


def revealed_route(root, first, p, solver, ms):
    start = perf_counter()
    credit = earned(first, root.bank)
    path = solver.solve(
        first.board,
        (*root.pieces[2:], p),
        first.hold,
        first.bank,
        first.combo,
        locks=6,
        deadline=start + ms / 1000 - RESERVE,
        min_credit=max(0, 12 - root.sunk - credit),
        max_nodes=LIMIT,
    )
    return (
        Branch((first, *path.plan.steps), root.sunk + credit + path.plan.credit)
        if path.plan
        else None
    )


def replay_actual(game, i, plan, rules, env):
    trace = real_replay(game, i, tuple(step.keys for step in plan.steps), rules, env)
    for s, e in zip(plan.steps, trace, strict=True):
        assert list(s.board) == e["board"] and s.hold == e["hold"]
        assert [s.bank, s.combo, s.lines, s.attack, 0] == e["effect"]
        assert not e["break_bank"]


def evaluate(
    source,
    departures,
    reference,
    solver,
    columns,
    engine,
    slot,
    discovery,
    repeat,
    guide,
    guarded,
    guarded_cutoff,
):
    rules, env = shapes_and_kicks(), core()
    data = {}
    configs = [("control", slot, solver)]
    if guarded:
        configs.append(("guarded", slot, guarded))
        if guarded_cutoff:
            configs.append(("control_short", guarded_cutoff, solver))
            configs.append(("guarded_short", guarded_cutoff, guarded))
    for arm, games in departures["arms"].items():
        roots = []
        for idx, (game, original, expected) in enumerate(
            zip(source[arm], games, reference["arms"][arm], strict=True)
        ):
            assert game["seed"] == original["seed"] == expected["seed"]
            expected = expected["root"]
            entry = next(
                (
                    r
                    for r in original["roots"]
                    if any(
                        choice["depth"] == 3 and not Fraction(choice["best"])
                        for choice in r["choices"]
                    )
                ),
                None,
            )
            if entry is None:
                assert expected is None
                roots.append(dict(seed=game["seed"], root=None))
                continue
            start = entry["lock"] - 1
            i = start + 3
            public = public_root(game, i, start, tuple(masks(game["trajectory"]))[i])
            assert (
                expected["lock"],
                expected["pieces"],
                expected["mask"],
                expected["sunk"],
            ) == (i + 1, list(public.pieces), public.mask, public.sunk)
            exact = {tuple(row["keys"]): row for row in expected["candidates"]}
            trials = []
            plans_order = []
            for j in range(repeat):
                at = (idx + j) % len(configs)
                plans_order.extend(configs[at:] + configs[:at])
            for variant, budget, child in plans_order:
                decision, plans, candidates = choose(
                    public, solver, columns, engine, budget, discovery, guide, child
                )
                if len(candidates) != len(exact):
                    raise ValueError(
                        "Root first-action classes differ from the exhaustive receipt"
                    )
                called = dict()
                for step, pruned, upper in candidates:
                    match = tuple(step.keys)
                    if match not in exact:
                        raise ValueError(
                            "Canonical first keys differ from the exhaustive receipt"
                        )
                    called[match] = step
                    assert all(
                        "keys" not in exact[match]["branches"][str(p)] for p in pruned
                    )
                    assert all(
                        "keys" not in row or int(p) in upper
                        for p, row in exact[match]["branches"].items()
                    )
                factual = factual_geometry(game, i, candidates)
                assert tuple(factual.keys) == tuple(expected["factual_keys"])
                chosen = tuple(lock_keys(decision["keys"])) if plans else ()
                actual = game["trajectory"][i + 1]["pieces_before"][-1]
                assert actual == expected["actual"] and actual in expected["draws"]
                exact_wins = (
                    sum(
                        "keys" in branch
                        for branch in exact[chosen]["branches"].values()
                    )
                    if chosen
                    else 0
                )
                assert decision["upper"] >= expected["best_wins"]
                assert decision["selected_upper"] >= exact_wins
                for p, plan in plans.items():
                    check_route(public, p, plan, rules)
                    assert "keys" in exact[chosen]["branches"][str(p)]
                first = called[chosen] if chosen else factual
                reread = plans.get(actual) or revealed_route(
                    public, first, actual, solver, slot
                )
                if reread:
                    check_route(public, actual, reread, rules)
                    replay_actual(game, i, reread, rules, env)
                fallback = revealed_route(public, factual, actual, solver, slot)
                if fallback:
                    replay_actual(game, i, fallback, rules, env)
                decision.update(
                    variant=variant,
                    budget_ms=budget,
                    coverage=len(plans),
                    exact_wins=exact_wins,
                    exact_with_fallback=exact_wins
                    if chosen
                    else expected["factual_wins"],
                    factual_wins=expected["factual_wins"],
                    best_wins=expected["best_wins"],
                    worlds=len(expected["draws"]),
                    release_changes_first=bool(chosen and chosen != factual.keys),
                    actual=actual,
                    actual_in_cache=actual in plans,
                    actual_verified=bool(reread),
                    fallback_verified=bool(fallback),
                    actual_replay=None
                    if reread is None
                    else dict(
                        keys=[s.keys for s in reread.steps], credit=reread.credit
                    ),
                    certificates={
                        str(p): dict(
                            credit=plan.credit, keys=[s.keys for s in plan.steps]
                        )
                        for p, plan in plans.items()
                    },
                )
                trials.append(decision)
            roots.append(
                dict(
                    seed=game["seed"],
                    root=i + 1,
                    mask=public.mask,
                    public=public.__dict__,
                    trials=trials,
                )
            )
        data[arm] = roots
    return data


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("source", "departures", "reference", "library", "columns", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--slot", type=float, choices=(50, 60, 75), default=60)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--discovery", action="store_true")
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--covers", type=Path)
    parser.add_argument("--guarded", type=Path)
    parser.add_argument("--guarded-cutoff", type=float, choices=(35, 40, 45))
    args = parser.parse_args()
    if (args.atlas is None) != (args.covers is None):
        parser.error("Use --atlas and --covers together")
    if args.guarded_cutoff and (
        args.guarded is None or args.guarded_cutoff >= args.slot
    ):
        parser.error("The guarded comparison needs its index and a shorter cutoff")
    guide = TerminalRank(args.atlas, args.covers) if args.atlas else None
    source, depart, exact = (
        json.loads(getattr(args, k).read_bytes())
        for k in ("source", "departures", "reference")
    )
    digests = {
        k: fingerprint(getattr(args, k))
        for k in ("source", "departures", "reference", "library", "columns")
    }
    assert digests["library"] == SOLVER
    if guide is not None:
        digests.update(atlas=fingerprint(args.atlas), covers=fingerprint(args.covers))
    guarded, levels = None, {}
    if args.guarded:
        from terminal_index_benchmark import digest, install

        guarded_path = args.guarded / "guarded.so"
        guarded_arrays = install(guarded_path, args.guarded)
        guarded = ColumnPC(guarded_path)
        levels = {depth: len(data[0]) for depth, data in guarded_arrays.items()}
        names = ("guarded.so", "compact2", "compact3", "compactwords2", "compactwords3")
        digests["guarded"] = {name: digest(args.guarded / name) for name in names}
    assert all(
        exact["inputs"][k] == digests[k] for k in ("source", "departures", "library")
    )
    assert all(
        r["root"] is None
        or all(c["covered"] == c["upper"] for c in r["root"]["candidates"])
        for games in exact["arms"].values()
        for r in games
    )
    data = evaluate(
        source,
        depart,
        exact,
        ColumnPC(args.library),
        Columns(args.columns),
        load_rollout(),
        args.slot,
        args.discovery,
        args.repeat,
        guide,
        guarded,
        args.guarded_cutoff,
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as stream:
        json.dump(
            dict(
                inputs=digests,
                slot_ms=args.slot,
                discovery=args.discovery,
                guarded_levels=levels,
                data=data,
            ),
            stream,
            separators=(",", ":"),
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
