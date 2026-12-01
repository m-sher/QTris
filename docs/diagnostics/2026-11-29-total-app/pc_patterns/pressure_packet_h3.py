"""Audit three-lock emergencies with publicly reconstructed FIFO packet lengths."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import shapes_and_kicks
from pressure_preterminal_audit import (
    Audit,
    consume,
    exact_move,
    fast_holes,
    height,
    pad,
    project,
)
from pressure_preterminal_followup import PublicNode, outcome_identity
from pressure_preserving_h2 import future_events
from pressure_two_lock_guard import ARRIVAL_WEIGHTS, PublicHistory
from public_pressure_verify import pressure_environment
from retro_reentry import load_rollout

H = 3
FULL = 10**H * sum(ARRIVAL_WEIGHTS) ** (H - 1)
TYPES = ("zero_rows", "one_row", "two_rows", "more_rows")
TAKE = 4
TAILS = 8
CAP = 16
HEIGHT_GATE = 24


class Expired(Exception):
    pass


def groups(masses):
    return dict(zip(TYPES, (*masses[:3], sum(masses[3:])), strict=True))


def total_mass():
    totals = [0] * 9
    for a, x in enumerate(ARRIVAL_WEIGHTS):
        for b, y in enumerate(ARRIVAL_WEIGHTS):
            totals[a + b] += 10**H * x * y
    return groups(totals)


class Policy:
    def __init__(self, audit, view, deadline):
        self.audit = audit
        self.raw = view.pieces[0], *view.pieces[2:]
        self.start = PublicNode(
            view.board, 0, view.pieces[1], view.bank, view.combo, view.packets
        )
        self.deadline = deadline
        self.action_value = cache(self.action_value)
        self.optimum = cache(self.optimum)
        self.arrival_masses = cache(self.arrival_masses)
        self.projection = cache(project)

    def tick(self):
        if perf_counter() >= self.deadline:
            raise Expired

    def clear(self):
        self.action_value.cache_clear()
        self.optimum.cache_clear()
        self.arrival_masses.cache_clear()
        self.projection.cache_clear()

    def pieces(self, n):
        raw = self.raw[n.cursor :]
        return raw[0], n.hold, *raw[1:], *((1,) * (6 - len(raw)))

    def next(self, n, move, board, queue, incoming):
        consumed, held = consume(self.pieces(n), move.keys)
        return PublicNode(
            board,
            n.cursor + consumed,
            held,
            move.bank,
            move.combo,
            queue + ((incoming,) if incoming else ()),
        )

    def moves(self, n):
        self.tick()
        return sorted(
            self.audit.actions(n.board, self.pieces(n), n.bank, n.combo),
            key=lambda m: (
                m.bank < n.bank,
                height(m.board),
                -m.attack,
                len(m.keys),
                m.keys,
            ),
        )

    def action_value(self, n, move, h):
        self.tick()
        outcomes, rest = self.projection(move, n.packets)
        if h == 1:
            return 10 * sum(alive for _, alive in outcomes) // len(outcomes)
        return (
            10
            // len(outcomes)
            * sum(
                ARRIVAL_WEIGHTS[a]
                * self.optimum(self.next(n, move, board, rest, a), h - 1)[0]
                for board, alive in outcomes
                if alive
                for a in range(5)
            )
        )

    def optimum(self, n, h):
        maximum = 10**h * sum(ARRIVAL_WEIGHTS) ** (h - 1)
        winner = (0, None)
        for move in self.moves(n):
            value = self.action_value(n, move, h)
            if value > winner[0]:
                winner = value, move
            if value == maximum:
                break
        return winner

    def arrival_masses(self, n, move, h):
        self.tick()
        if h == 1:
            return (self.action_value(n, move, h),)
        outcomes, rest = self.projection(move, n.packets)
        masses = [0] * (4 * (h - 1) + 1)
        for board, alive in outcomes:
            if not alive:
                continue
            for a, w in enumerate(ARRIVAL_WEIGHTS):
                child = self.next(n, move, board, rest, a)
                _, first = self.optimum(child, h - 1)
                if first is None:
                    continue
                for i, count in enumerate(self.arrival_masses(child, first, h - 1)):
                    masses[a + i] += (10 // len(outcomes)) * w * count
        return masses


def continuation_id(board, pieces, bank, combo, packets):
    return board, pieces[:2], bank, combo, packets


def bounded_keep(audit, view, incumbent, limit, schedule=None):
    began = perf_counter()
    policy = Policy(audit, view, began + limit / 1000)
    visits = 0

    @cache
    def survives_move(node, move, depth, rows_left):
        nonlocal visits
        policy.tick()
        visits += 1
        outcomes, rest = policy.projection(move, node.packets)
        if not all(alive for _, alive in outcomes):
            return False
        if depth == 1:
            return True
        for board, _ in outcomes:
            for arrived in range(min(rows_left, 4), -1, -1):
                child = policy.next(node, move, board, rest, arrived)
                if pick_survivor(child, depth - 1, rows_left - arrived) is None:
                    return False
        return True

    @cache
    def pick_survivor(node, depth, rows_left):
        return next(
            (m for m in policy.moves(node) if survives_move(node, m, depth, rows_left)),
            None,
        )

    def save_continuation(node, move, depth, rows_left):
        policy.tick()
        position = continuation_id(
            node.board, policy.pieces(node), node.bank, node.combo, node.packets
        )
        tag = H - depth, position
        if tag in schedule:
            assert schedule[tag] == move.keys
            return
        schedule[tag] = move.keys
        if depth == 1:
            return
        outcomes, rest = policy.projection(move, node.packets)
        for board, alive in outcomes:
            assert alive
            for arrived in range(min(4, rows_left) + 1):
                child = policy.next(node, move, board, rest, arrived)
                child_move = pick_survivor(child, depth - 1, rows_left - arrived)
                assert child_move
                save_continuation(child, child_move, depth - 1, rows_left - arrived)

    status = "small_rows_safe"
    keys = None
    try:
        if incumbent.bank < view.bank:
            status = "incumbent_spends"
        elif not survives_move(policy.start, incumbent, H, 2):
            status = "no_guaranteed_keep"
            for move in policy.moves(policy.start):
                if move.bank >= view.bank and survives_move(policy.start, move, H, 8):
                    keys = move.keys
                    pad(keys)
                    if schedule is not None:
                        save_continuation(policy.start, move, H, 8)
                    policy.tick()
                    status = "substitution"
                    break
    except Expired:
        status, keys = "timeout", None
        if schedule is not None:
            schedule.clear()
    finally:
        survives_move.cache_clear()
        pick_survivor.cache_clear()
        policy.clear()
    return dict(
        status=status,
        keys=keys,
        visited_moves=visits,
        milliseconds=(perf_counter() - began) * 1000,
    )


def check(audit, view, incumbent, budget_ms, certificate):
    began = perf_counter()
    policy = Policy(audit, view, began + budget_ms / 1000)
    try:
        if incumbent.bank < view.bank:
            return dict(status="incumbent_spends"), policy, None
        start = policy.start
        original = policy.action_value(start, incumbent, H)
        if original == FULL:
            return dict(status="already_certain", original=FULL), policy, None
        keep, cash = (0, None), (0, None)
        seen = set()
        for action in policy.moves(start):
            identity = outcome_identity(action, view.pieces)
            if identity in seen:
                continue
            seen.add(identity)
            if action.bank < view.bank:
                if cash[0] != FULL and policy.action_value(start, action, H) == FULL:
                    cash = FULL, action
            else:
                value = policy.action_value(start, action, H)
                if value > keep[0]:
                    keep = value, action
                if keep[0] == FULL:
                    break
        if keep[0] == FULL:
            status, chosen = "preserving", keep[1]
        elif 10 * keep[0] < 9 * FULL and cash[0] == FULL:
            status, chosen = "cash", cash[1]
        else:
            status, chosen = "no_license", None
        row = dict(
            status=status,
            original=original,
            best_keep=keep[0],
            cash_guarantee_seen=cash[0] == FULL,
        )
        if chosen:
            pad(chosen.keys)
            row["keys"] = chosen.keys
        if certificate:
            for name, move in (
                ("original", incumbent),
                ("alternative", chosen or keep[1]),
            ):
                if move is not None:
                    mass = policy.arrival_masses(start, move, H)
                    assert sum(mass) == policy.action_value(start, move, H)
                    row[name + "_bands"] = groups(mass)
        policy.tick()
        return row, policy, chosen
    except Expired:
        return dict(status="timeout"), policy, None
    finally:
        policy.elapsed = (perf_counter() - began) * 1000


def matched(audit, truth, policy, incumbent, chosen, tails=range(TAILS + 1)):
    factual = audit.events
    horizon = min(CAP, len(factual) - truth.index)
    results = []
    policy.deadline = float("inf")
    try:
        for tail in tails:
            if tail:
                audit.events = future_events(factual, audit.seed, truth.index, tail)
            pair = dict(tail=tail, horizon=horizon)
            for name, move in (("original", incumbent), ("alternative", chosen)):
                state, node = truth, policy.start
                keys = []
                for d in range(H):
                    if move is None:
                        break
                    arrival = audit.events[state.index]
                    visible = audit.visible(state)
                    assert policy.pieces(node)[:2] == visible[:2]
                    keys.append(move.keys)
                    child, dead, _ = exact_move(state, move, visible, arrival)
                    if dead:
                        break
                    _, rest = project(move, node.packets)
                    node = policy.next(node, move, child.board, rest, arrival[0])
                    assert node.packets == tuple(n for n, _ in child.queue)
                    state = child
                    if d + 1 < H:
                        _, move = policy.optimum(node, H - d - 1)
                trail = audit.play(truth, keys, horizon, True, preserve_ties=True)
                steps = trail["steps"]
                assert len(steps) == horizon or steps[-1]["died"]
                pair[name] = dict(
                    locks=trail["survived_locks"],
                    generated=sum(r["attack"] for r in steps),
                    breaks=sum(r["break"] for r in steps),
                    ending_bank=steps[-1]["bank"],
                    died=steps[-1]["died"],
                    trace=steps,
                )
            results.append(pair)
    finally:
        audit.events = factual
    return results


def observe(audit, environment):
    env = environment(audit.seed, audit.events)
    state = env._reset()
    observer = PublicHistory(audit.rules)
    views = []
    for truth, action in audit.factual:
        visible = observer.observe(state.observation)
        assert (
            visible.board,
            visible.pieces,
            visible.bank,
            visible.combo,
            visible.packets,
        ) == (
            truth.board,
            audit.visible(truth),
            truth.bank,
            truth.combo,
            tuple(n for n, _ in truth.queue),
        )
        views.append(visible)
        observer.commit(action.keys)
        state = env._step(pad(action.keys))
    return views


def distance(a, b):
    return (
        sum(a.packets) != sum(b.packets),
        abs(height(a.board) - height(b.board)),
        (a.bank >= 4) != (b.bank >= 4),
        abs(fast_holes(a.board) - fast_holes(b.board)),
        abs(a.bank - b.bank),
    )


def run_case(audit, game, views, i, label, reference=None):
    truth, incumbent = audit.factual[i]
    view = views[i]
    receipt = dict(
        seed=game["seed"],
        lock=i + 1,
        kind=label,
        reference=reference,
        height=height(view.board),
        pending=view.packets,
        bank=view.bank,
        combo=view.combo,
        visible=view.pieces,
        old_keys=incumbent.keys,
        board=view.board,
        archived_ms=game["timings"][i],
    )
    audit.actions.cache_clear()
    allowance = min(12, max(0, 92 - game["timings"][i]))
    limited, policy, selected = check(audit, view, incumbent, allowance, False)
    limited["milliseconds"] = policy.elapsed
    policy.clear()
    audit.actions.cache_clear()
    row, policy, selected_offline = check(audit, view, incumbent, 8000, True)
    row["milliseconds"] = policy.elapsed
    receipt.update(probe=limited, exact=row)
    if limited["status"] != "timeout":
        assert all(row[k] == v for k, v in limited.items() if k != "milliseconds")
    if selected_offline:
        receipt["forks"] = matched(audit, truth, policy, incumbent, selected_offline)
    policy.clear()
    return receipt


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs=2)
    p.add_argument("--search-all-controls", action="store_true")
    operation = p.add_mutually_exclusive_group()
    operation.add_argument("--small-row-guard", action="store_true")
    operation.add_argument("--confirm-root", action="store_true")
    a = p.parse_args()
    rules, engine, environment = (
        shapes_and_kicks(),
        load_rollout(),
        pressure_environment(),
    )
    games, views, audits = {}, {}, {}
    hashes = {}
    for f in a.sources:
        b = f.read_bytes()
        hashes[f.name] = sha256(b).hexdigest()
        x = json.loads(b)
        assert (
            x["cap"] == 192
            and x["pressure"]["chance"] == 0.15
            and x["pressure"]["search_pending_packets"]
        )
        for game in x["episodes"]:
            seed = game["seed"]
            games[seed] = game
            audit = audits[seed] = Audit(
                engine, rules, environment, game, 192, 0.15, require_death=False
            )
            views[seed] = observe(audit, environment)
    losses = [(s, g) for s, g in games.items() if g["own_death"]]
    assert len(losses) == 5 and len(games) == 16
    if a.confirm_root:
        result = confirmation(audits, views, hashes)
        with a.out.open("x") as f:
            json.dump(result, f, separators=(",", ":"))
            f.write("\n")
        return
    if a.small_row_guard:
        result = guard_sweep(audits, games, views, hashes)
        with a.out.open("x") as f:
            json.dump(result, f, separators=(",", ":"))
            f.write("\n")
        return
    anchors, rows, irreversibility = [], [], []
    for seed, g in losses:
        audit = audits[seed]
        fatal = g["locks"]
        lost = []
        for i in range(fatal - 1 - TAKE, fatal - 1):
            truth, incumbent = audit.factual[i]
            fixed = audit.exact_search(truth, fatal, incumbent)
            open_ = audit.exact_search(truth, fatal)
            if fixed["status"] == "unreachable" and open_["status"] == "survives":
                lost.append(i)
                witness = audit.play(truth, open_["keys"], fatal - i)
                assert witness["survived_locks"] == fatal - i
            irreversibility.append(dict(seed=seed, lock=i + 1, fixed=fixed, open=open_))
            rows.append(run_case(audit, g, views[seed], i, "preterminal"))
        if lost:
            anchors.append((seed, min(lost)))
        print(
            "loss",
            seed,
            fatal,
            [(r["lock"], r["exact"]["status"]) for r in rows if r["seed"] == seed],
            flush=True,
        )
    for seed, g in games.items():
        if g["own_death"]:
            continue
        eligible = [
            i for i, row in enumerate(views[seed][:-2]) if height(row.board) >= 19
        ]
        if not eligible:
            continue
        ranked = sorted(
            (distance(views[seed][i], views[s][j]), i, s, j)
            for i in eligible
            for s, j in anchors
        )
        selection = ranked if a.search_all_controls else ranked[:1]
        processed = set()
        for diff, i, s, j in selection:
            if i in processed:
                continue
            processed.add(i)
            rows.append(
                run_case(
                    audits[seed],
                    g,
                    views[seed],
                    i,
                    "surviving_control",
                    dict(seed=s, lock=j + 1, distance=diff),
                )
            )
        print(
            "control",
            seed,
            len(eligible),
            [(r["lock"], r["exact"]["status"]) for r in rows if r["seed"] == seed],
            flush=True,
        )
    assert "tensorflow" not in sys.modules
    result = dict(
        sources=hashes,
        locks=sum(g["locks"] for g in games.values()),
        anchors=anchors,
        h=H,
        unit=FULL,
        bands=total_mass(),
        rows=rows,
        irreversibility=irreversibility,
        summary={
            label: Counter(r["exact"]["status"] for r in rows if r["kind"] == label)
            for label in ("preterminal", "surviving_control")
        },
    )
    with a.out.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


def guard_sweep(audits, games, views, hashes):
    records = []
    for seed, audit in audits.items():
        for i, view in enumerate(views[seed]):
            if height(view.board) < HEIGHT_GATE or i + H > len(audit.events):
                continue
            truth, incumbent = audit.factual[i]
            archived_ms = games[seed]["timings"][i]
            allowance = min(12, max(0, 92 - archived_ms))
            audit.actions.cache_clear()
            timed = bounded_keep(audit, view, incumbent, allowance, {})
            audit.actions.cache_clear()
            schedule = {}
            exhaustive = bounded_keep(audit, view, incumbent, 500, schedule)
            record = dict(
                seed=seed,
                lock=i + 1,
                height=height(view.board),
                bank=view.bank,
                packets=view.packets,
                archived_ms=archived_ms,
                limit=allowance,
                timed=timed,
                exploratory=exhaustive,
                factual_survived=not games[seed]["own_death"],
            )
            if exhaustive["keys"]:
                record["recorded_pressure_guard_replay"] = replay_schedule(
                    audit, truth, view, schedule
                )
                record["cold_timing_repeats"] = []
                for _ in range(25):
                    audit.actions.cache_clear()
                    record["cold_timing_repeats"].append(
                        bounded_keep(audit, view, incumbent, allowance, {})
                    )
            records.append(record)
    assert "tensorflow" not in sys.modules
    return dict(
        sources=hashes,
        gate=HEIGHT_GATE,
        records=records,
        summary={
            k: Counter(r[k]["status"] for r in records)
            for k in ("timed", "exploratory")
        },
    )


def confirmation(audits, views, hashes):
    seed, i = 1956974593, 151
    audit = audits[seed]
    truth, incumbent = audit.factual[i]
    result, policy, action = check(audit, views[seed][i], incumbent, 8000, True)
    assert result["status"] == "preserving" and action.keys == (7, 6, 8, 8, 5, 10)
    rows = matched(audit, truth, policy, incumbent, action, range(9, 41))
    stats = {}
    for h in (3, 8, 16):
        old, new = ([r[a]["locks"] for r in rows] for a in ("original", "alternative"))
        deltas = [min(h, y) - min(h, x) for x, y in zip(old, new, strict=True)]
        stats[h] = dict(
            locks_gained=sum(deltas),
            improved=sum(g > 0 for g in deltas),
            tied=sum(g == 0 for g in deltas),
            declined=sum(g < 0 for g in deltas),
            original_survivors=sum(g >= h for g in old),
            alternative_survivors=sum(g >= h for g in new),
        )
    assert "tensorflow" not in sys.modules
    return dict(
        sources=hashes, seed=seed, lock=i + 1, expected=result, stats=stats, pairs=rows
    )


def replay_schedule(audit, truth, view, schedule):
    state = truth
    keys = []
    licensed = []
    packets = view.packets
    for d in range(H):
        visible = audit.visible(state)
        tag = continuation_id(state.board, visible, state.bank, state.combo, packets)
        selected = schedule[d, tag]
        move = next(
            a
            for a in audit.actions(state.board, visible, state.bank, state.combo)
            if a.keys == selected
        )
        if move.bank < state.bank:
            keeps = [
                a
                for a in audit.actions(state.board, visible, state.bank, state.combo)
                if a.bank >= state.bank
            ]
            keep_bound = max(
                (
                    sum(ok for _, ok in project(a, packets)[0])
                    * 10
                    // len(project(a, packets)[0])
                    for a in keeps
                ),
                default=0,
            )
            assert keep_bound < 9
            licensed.append(dict(lock=state.index + 1, best_keep_units=keep_bound))
        keys.append(selected)
        state, died, _ = exact_move(state, move, visible, audit.events[state.index])
        assert not died
        packets = tuple(n for n, _ in state.queue)
    replay = audit.play(truth, keys, H)
    assert replay["survived_locks"] == H
    return replay | dict(cash_licenses=licensed, public_schedule_entries=len(schedule))


if __name__ == "__main__":
    main()
