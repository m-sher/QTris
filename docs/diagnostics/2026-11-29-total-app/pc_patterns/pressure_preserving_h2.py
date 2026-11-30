"""Measure preserving two-lock survival substitutions across public pressure roots."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles
import sys
from time import perf_counter

from chain_audit import shapes_and_kicks
from pressure_preterminal_audit import Audit, consume, fast_holes, height, pad, project
from pressure_preterminal_followup import outcome_identity, public_probability
from pressure_two_lock_guard import ARRIVAL_WEIGHTS, PROBABILITY_UNIT, PublicHistory
from public_pressure_verify import pressure_environment
from retro_reentry import load_rollout


HEIGHT_GATE = 19
FILTER_MS = 12
ABSOLUTE_MS = 92
FRESH_TAILS = 4
FROZEN = {(1961993348, 175), (404752516, 188)}


class Expired(Exception):
    pass


def choose(view, incumbent, actions, budget_ms):
    """Select a preserving, immediately safe move with strictly greater exact H2 survival."""
    began = perf_counter()
    deadline = began + budget_ms / 1000
    second_cache = {}
    first_actions = 0
    old_value = None

    def tick():
        if perf_counter() >= deadline:
            raise Expired

    def receipt(status, **fields):
        return dict(
            status=status,
            milliseconds=(perf_counter() - began) * 1000,
            original_units=old_value,
            first_actions=first_actions,
            second_states=len(second_cache),
            **fields,
        )

    def best_second(board, pieces, bank, combo, packets):
        tick()
        identity = board, pieces, bank, combo, packets
        if identity not in second_cache:
            best = 0
            for candidate in actions(board, pieces, bank, combo):
                tick()
                outcomes, _ = project(candidate, packets)
                safe = sum(ok for _, ok in outcomes)
                best = max(best, 10 * safe // len(outcomes))
                if best == 10:
                    break
            second_cache[identity] = best
        return second_cache[identity]

    def h2(first, outcomes, remaining):
        nonlocal first_actions
        first_actions += 1
        advancing, hold = consume(view.pieces, first.keys)
        raw = (view.pieces[0], *view.pieces[2:])[advancing:]
        pieces = (raw[0], hold, *raw[1:], *((1,) * (6 - len(raw))))
        total = 0
        for board, alive in outcomes:
            if alive:
                for arrived, weight in enumerate(ARRIVAL_WEIGHTS):
                    pending = remaining + ((arrived,) if arrived else ())
                    total += weight * best_second(
                        board, pieces, first.bank, first.combo, pending
                    )
        tick()
        return 10 * total // len(outcomes)

    if incumbent.bank < view.bank:
        return receipt("incumbent_spends")
    try:
        tick()
        initial, remaining = project(incumbent, view.packets)
        old_value = h2(incumbent, initial, remaining)
        if old_value == PROBABILITY_UNIT:
            return receipt("already_certain")
        outcome = outcome_identity(incumbent, view.pieces)
        moves = actions(view.board, view.pieces, view.bank, view.combo)
        seen = {outcome}
        best, chosen = old_value, None
        for candidate in moves:
            tick()
            if candidate.bank < view.bank:
                continue
            endpoint = outcome_identity(candidate, view.pieces)
            if endpoint in seen:
                continue
            seen.add(endpoint)
            outcomes, pending = project(candidate, view.packets)
            if not all(safe for _, safe in outcomes):
                continue
            value = h2(candidate, outcomes, pending)
            if value > best:
                best, chosen = value, candidate
                if value == PROBABILITY_UNIT:
                    break
        tick()
        if chosen is None:
            return receipt("no_better_preserving", candidate_units=best)
        pad(chosen.keys)
        tick()
        return receipt("substitute", keys=chosen.keys, candidate_units=best)
    except Expired:
        return receipt("timeout")


def future_events(events, seed, index, tail):
    rng = Random(f"qtris-h2-public-follow-v1/{seed}/{index + 1}/{tail}")
    future = []
    for _ in range(index, len(events)):
        rows = rng.randint(1, 4) if rng.random() < 0.15 else 0
        future.append((rows, rng.randrange(10)))
    return [*events[:index], *future]


def paired(
    audit, state, incumbent, candidate, cap, *, tails=FRESH_TAILS, preserve=False
):
    factual = audit.events
    length = min(32, cap - state.index)
    results = []
    try:
        for tail in range(tails + 1):
            if tail:
                audit.events = future_events(factual, audit.seed, state.index, tail)
            rows = {}
            for label, keys in (("original", incumbent), ("substitute", candidate)):
                path = audit.play(state, [keys], length, True, preserve_ties=preserve)
                steps = path["steps"]
                assert steps and (len(steps) == length or steps[-1]["died"])
                rows[label] = dict(
                    survived=path["survived_locks"],
                    generated=sum(move["attack"] for move in steps),
                    breaks=sum(move["break"] for move in steps),
                    ending_bank=steps[-1]["bank"],
                    terminal_died=steps[-1]["died"],
                    path_sha256=sha256(
                        json.dumps(steps, separators=(",", ":")).encode()
                    ).hexdigest(),
                )
            results.append(dict(tail=tail, length=length, **rows))
    finally:
        audit.events = factual
    return results


def scan(panel, engine, environment, rules, offline_ms):
    raw = panel.read_bytes()
    data = json.loads(raw)
    assert data["cap"] == 192 and data["pressure"]["chance"] == 0.15
    assert data["pressure"]["search_pending_packets"] and len(data["episodes"]) == 8
    roots, games = [], []
    for game in data["episodes"]:
        audit = Audit(
            engine, rules, environment, game, data["cap"], 0.15, require_death=False
        )
        env = environment(game["seed"], audit.events)
        state = env._reset()
        observer = PublicHistory(rules)
        eligible = 0
        for i, (truth, incumbent) in enumerate(audit.factual):
            view = observer.observe(state.observation)
            assert (view.board, view.pieces, view.bank, view.combo, view.packets) == (
                truth.board,
                audit.visible(truth),
                truth.bank,
                truth.combo,
                tuple(n for n, _ in truth.queue),
            )
            observer.commit(incumbent.keys)
            state = env._step(pad(incumbent.keys))
            high = height(view.board)
            if high < HEIGHT_GATE:
                continue
            if i + 1 >= data["cap"]:
                roots.append(
                    dict(
                        seed=audit.seed,
                        lock=i + 1,
                        height=high,
                        horizon_available=False,
                    )
                )
                continue
            eligible += 1
            allowance = max(0, min(FILTER_MS, ABSOLUTE_MS - game["timings"][i]))
            audit.actions.cache_clear()
            fast_holes.cache_clear()
            live = choose(view, incumbent, audit.actions, allowance)
            audit.actions.cache_clear()
            fast_holes.cache_clear()
            exact = choose(view, incumbent, audit.actions, offline_ms)
            if live.get("keys"):
                assert live["keys"] == exact.get("keys") or exact["status"] == "timeout"
            row = dict(
                seed=audit.seed,
                lock=i + 1,
                height=high,
                horizon_available=True,
                public_packets=view.packets,
                bank=view.bank,
                original_keys=incumbent.keys,
                original_reason=game["trajectory"][i]["decision_reason"],
                original_ms=game["timings"][i],
                allowance_ms=allowance,
                serial_ms=game["timings"][i] + live["milliseconds"],
                bounded=live,
                exact=exact,
            )
            if (audit.seed, i + 1) in FROZEN:
                reference = public_probability(audit, truth, incumbent, 2, 0.15)
                assert (
                    round(reference["original_probability"] * PROBABILITY_UNIT)
                    == exact["original_units"]
                )
                assert (
                    round(reference["best_preserving_probability"] * PROBABILITY_UNIT)
                    == exact["candidate_units"]
                )
                row["previous_probability_parity"] = reference
            if exact.get("keys"):
                row["paired_public"] = paired(
                    audit, truth, incumbent.keys, exact["keys"], data["cap"]
                )
            roots.append(row)
        games.append(
            dict(seed=audit.seed, locks=game["locks"], eligible_roots=eligible)
        )
        audit.actions.cache_clear()
        print(panel.stem, audit.seed, game["locks"], eligible, flush=True)
    return dict(
        source=str(panel),
        source_sha256=sha256(raw).hexdigest(),
        games=games,
        roots=roots,
    )


def spread(values):
    return dict(
        median_ms=median(values),
        p95_ms=quantiles(values, n=100, method="inclusive")[94],
        max_ms=max(values),
    )


def outcomes(changed):
    branches = {}
    for group in ("factual", "fresh", "additional_fresh"):
        selected = [
            (r["seed"], b)
            for r in changed
            for b in r["paired_public"]
            if (
                b["tail"] > FRESH_TAILS
                if group == "additional_fresh"
                else bool(b["tail"]) == (group == "fresh")
            )
        ]
        if not selected:
            continue
        result = {}
        for h in (8, 16, 32):
            pairs = [
                (
                    seed,
                    min(h, b["substitute"]["survived"])
                    - min(h, b["original"]["survived"]),
                )
                for seed, b in selected
            ]
            seed_means = {
                seed: mean(x for s, x in pairs if s == seed)
                for seed in sorted({s for s, _ in pairs})
            }
            result[h] = dict(
                average_from_seed_means=mean(seed_means.values()),
                seed_means=seed_means,
                better=sum(x > 0 for _, x in pairs),
                tied=sum(x == 0 for _, x in pairs),
                worse=sum(x < 0 for _, x in pairs),
            )
        branches[group] = result
    return branches


def summarize(panels):
    roots = [r for panel in panels for r in panel["roots"] if r["horizon_available"]]
    measured = dict(
        played=sum(g["locks"] for p in panels for g in p["games"]),
        eligible=len(roots),
        at_cap_no_second=sum(
            not r["horizon_available"] for p in panels for r in p["roots"]
        ),
        pending_roots=sum(bool(r["public_packets"]) for r in roots),
        bounded=dict(Counter(r["bounded"]["status"] for r in roots)),
        exact=dict(Counter(r["exact"]["status"] for r in roots)),
        bounded_latency=spread([r["bounded"]["milliseconds"] for r in roots]),
        max_override_serial_ms=max(
            (r["serial_ms"] for r in roots if r["bounded"].get("keys")), default=None
        ),
    )
    for label in ("bounded", "exact"):
        changed = [r for r in roots if r[label].get("keys")]
        counts = dict(
            changed_roots=len(changed),
            changed_seeds=len({r["seed"] for r in changed}),
            branches=outcomes(changed),
        )
        measured[label + "_substitutions"] = counts
    return measured


def sensitivity(census, panels, engine, environment, rules):
    prior = json.loads(census.read_bytes())
    reports = {"shape_first": [], "bank_first": []}
    for previous, path in zip(prior["panels"], panels, strict=True):
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == previous["source_sha256"]
        data = json.loads(raw)
        for buffer in reports.values():
            buffer.append(dict(source=str(path), roots=[]))
        for game in data["episodes"]:
            changed = [
                root
                for root in previous["roots"]
                if root["seed"] == game["seed"] and root.get("bounded", {}).get("keys")
            ]
            if not changed:
                continue
            audit = Audit(
                engine, rules, environment, game, data["cap"], 0.15, require_death=False
            )
            for root in changed:
                state, incumbent = audit.factual[root["lock"] - 1]
                assert list(incumbent.keys) == root["original_keys"]
                for label, buffer in reports.items():
                    pairs = paired(
                        audit,
                        state,
                        incumbent.keys,
                        root["bounded"]["keys"],
                        data["cap"],
                        tails=16,
                        preserve=(label == "bank_first"),
                    )
                    if label == "shape_first":
                        assert pairs[: FRESH_TAILS + 1] == root["paired_public"]
                    buffer[-1]["roots"].append(
                        dict(seed=audit.seed, lock=root["lock"], paired_public=pairs)
                    )
            audit.actions.cache_clear()
            print("sensitivity", audit.seed, len(changed), flush=True)
    return {
        label: dict(
            total=outcomes([root for p in panels for root in p["roots"]]),
            panels=[{**p, "summary": outcomes(p["roots"])} for p in panels],
        )
        for label, panels in reports.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("panels", type=Path, nargs="+")
    parser.add_argument("--offline-ms", type=float, default=300)
    parser.add_argument("--prior-census", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.offline_ms <= FILTER_MS:
        parser.error("Choose a fresh report and an offline diagnostic budget")
    engine = type(load_rollout())(max_holes=None)
    environment, rules = pressure_environment(), shapes_and_kicks()
    if args.prior_census:
        result = sensitivity(args.prior_census, args.panels, engine, environment, rules)
        args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        print({k: v["total"] for k, v in result.items()}, flush=True)
        assert "tensorflow" not in sys.modules
        return
    panels = [
        scan(path, engine, environment, rules, args.offline_ms) for path in args.panels
    ]
    assert len({g["seed"] for p in panels for g in p["games"]}) == 8 * len(panels)
    result = dict(
        settings=dict(
            height_gate=HEIGHT_GATE,
            pressure=0.15,
            filter_max_ms=FILTER_MS,
            absolute_serial_ms=ABSOLUTE_MS,
            exact_budget_ms=args.offline_ms,
            fresh_tails=FRESH_TAILS,
            probability_unit=PROBABILITY_UNIT,
        ),
        total=summarize(panels),
        panels=[{**p, "summary": summarize([p])} for p in panels],
    )
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(result["total"], flush=True)
    assert "tensorflow" not in sys.modules


if __name__ == "__main__":
    main()
