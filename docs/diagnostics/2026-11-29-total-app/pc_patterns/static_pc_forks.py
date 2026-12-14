"""Audit static PC complements on recorded public fallback afterstates."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np

from chain_audit import payable, shapes_and_kicks
from mcts_pc_options import public_roots
from public_static_pc import (
    LIMIT,
    NO,
    UNSUPPORTED,
    YES,
    covers_bounded,
    inventory,
    probe,
    rectangle,
)
from public_static_pc_native import StaticPCBatch, pack
from retro_tile_order import covers, placements


HERE = Path(__file__).resolve().parents[1]
PANELS = (
    "public_finish_salvage_long512_08.json",
    "public_finish_salvage_replication_08.json",
)
FOLLOW = (6, 12)
RETURN_HORIZONS = (6, 12, 24)
GAMMA = 0.97


def input_after(event):
    active, hold, *preview = event["pieces_before"]
    swap = event["keys"][0] == 1
    consumed = 1 + int(swap and not hold)
    return (
        tuple(event["board"]),
        (active, *preview)[consumed:],
        active if swap else hold,
    )


def stock(board):
    return sum(row.bit_count() for row in board)


@cache
def features(board, raw, hold):
    value, nodes, target = probe(board, raw, hold)
    geom, geom_nodes, _ = probe(board, raw, hold, free=True)
    filled = 0
    height = 0
    holes = 0
    for row in board:
        height = height + 1 if row or height else 0
        filled |= row
        holes += (filled & ~row).bit_count()
    assert not (value == YES and geom == NO)
    return {
        "stock": stock(board),
        "height": height,
        "holes": holes,
        "strict": value,
        "inventory_free": geom,
        "nodes": nodes,
        "free_nodes": geom_nodes,
        "target": target,
    }


def future_pc(trace, index, horizon):
    for event in trace[index + 1 : index + 1 + horizon]:
        if not any(event["board"]):
            return event["decision_reason"] if "decision_reason" in event else "mcts"
    return None


def returns(trace, index, starting_cells):
    bank = payoff = generated = rows = 0
    credit = {}
    previous = payable(trace[index]["effect"][0])
    for h, event in enumerate(trace[index + 1 : index + 25], 1):
        next_bank, _, lines, attack, died = event["effect"]
        assert not died
        current = payable(next_bank)
        factor = GAMMA ** (h - 1)
        generated += factor * attack
        bank += factor * (current - previous)
        payoff = generated + bank
        previous = current
        rows += lines
        if h in RETURN_HORIZONS:
            ending_cells = stock(event["board"])
            assert ending_cells - starting_cells == 4 * h - 10 * rows
            credit[h] = {
                "credit": payoff,
                "generated": generated,
                "bank": bank,
                "stock_adjusted": payoff
                + GAMMA**h * 0.3 * (ending_cells - starting_cells),
                "rows": rows,
            }
    return credit


def bootstrap(rows, seed_value=447):
    if not rows:
        return None
    rng = np.random.default_rng(seed_value)
    values = np.asarray(rows)
    sample = rng.choice(values, size=(2000, len(values)), replace=True)
    return {
        "point": float(values.mean()),
        "seed_95": np.quantile(sample.mean(axis=1), (0.025, 0.975)).tolist(),
    }


def matched(data, outcome, *, free_only=False, match_shape=False):
    groups = defaultdict(list)
    for row in data:
        f = row["features"]
        if f["strict"] not in (NO, YES) or free_only and f["inventory_free"] != YES:
            continue
        value = outcome(row)
        if value is None:
            continue
        key = (row["seed"], f["stock"], *f["target"])
        if match_shape:
            key += (f["height"], f["holes"])
        groups[key, f["strict"]].append(value)
    within_seed = defaultdict(list)
    positives = negatives = 0
    for key, which in groups:
        if which != YES or (key, NO) not in groups:
            continue
        pos, neg = groups[key, YES], groups[key, NO]
        w = len(pos) * len(neg) / (len(pos) + len(neg))
        within_seed[key[0]].append((w, float(np.mean(pos) - np.mean(neg))))
        positives += len(pos)
        negatives += len(neg)
    estimates = [
        sum(w * d for w, d in cases) / sum(w for w, _ in cases)
        for cases in within_seed.values()
    ]
    return {
        "overlap_strata": sum(map(len, within_seed.values())),
        "seeds": len(within_seed),
        "positives": positives,
        "negatives": negatives,
        "difference": bootstrap(estimates),
    }


def summarize_windows(data):
    result = {}
    for horizon in FOLLOW:
        label = f"pc{horizon}"
        control = defaultdict(Counter)
        regimes = defaultdict(Counter)
        for row in data:
            f, outcome = row["features"], row[label]
            asst = "mcts" if outcome in ("anytime_mcts", "mcts") else outcome
            status = (f["strict"], f["inventory_free"])
            regime = (f["stock"], *(f["target"] or (-1, -1)))
            control[status].update(total=1, pc=bool(outcome))
            if f["strict"] in (NO, YES):
                regimes[regime, f["strict"]].update(total=1, pc=bool(outcome))
            if asst:
                control[status][asst] += 1

        def result_pc(row):
            return bool(row[label])

        result[horizon] = {
            "counts": {str(k): dict(v) for k, v in sorted(control.items())},
            "material": {str(k): dict(v) for k, v in sorted(regimes.items())},
            "within_seed_material": matched(data, result_pc),
            "inventory_free_control": matched(data, result_pc, free_only=True),
            "shape_control": matched(data, result_pc, match_shape=True),
        }
    return result


def summarize_returns(data):
    return {
        h: {
            outcome: matched(
                data,
                lambda row: row["returns"].get(h, {}).get(outcome),
            )
            for outcome in ("generated", "bank", "credit", "stock_adjusted", "rows")
        }
        for h in RETURN_HORIZONS
    }


def paired_rank(data, horizon, feature, adjusted):
    eligible = defaultdict(list)
    for row in data:
        first, second = row["features"]
        if adjusted == "pc":
            if row[f"pc{horizon}"][0] == row[f"pc{horizon}"][1]:
                continue
            y = bool(row[f"pc{horizon}"][0]) - bool(row[f"pc{horizon}"][1])
        else:
            y = row["return"] - adjusted * row["rows"]
        statuses = (first[feature], second[feature])
        if not y or sorted(statuses) != [NO, YES]:
            continue
        x = statuses[0] - statuses[1]
        eligible[row["seed"]].append((row["mass"], float(x * y > 0)))
    acc = [
        sum(w * hit for w, hit in rows) / sum(w for w, _ in rows)
        for rows in eligible.values()
    ]
    return {
        "seeds": len(eligible),
        "path_pairs": sum(map(len, eligible.values())),
        "accuracy": bootstrap(acc),
    }


def forks(corpus, sources):
    result = {}
    for horizon, pane in corpus["horizons"].items():
        horizon = int(horizon)
        packed = []
        for row in pane["timely"]["pairs"]:
            index = row["lock"] - 1
            traces = [sources[name, arm, row["seed"]] for name, arm in row["sources"]]
            current = [trace[index] for trace in traces]
            assert tuple(current[0]["pieces_before"]) == tuple(
                current[1]["pieces_before"]
            )
            assert all(
                tuple(event["keys"][: event["keys"].index(10) + 1]) == tuple(keys)
                for event, keys in zip(current, row["keys"], strict=True)
            )
            inputs = [input_after(event) for event in current]
            probes = [features(*x) for x in inputs]
            packed.append(
                {
                    "seed": row["seed"],
                    "lock": row["lock"],
                    "mass": row["mass"],
                    "features": probes,
                    "return": row["reward"],
                    "rows": row["rows"],
                    "same_first_rows": row["same_first_rows"],
                    **{
                        f"pc{h}": [future_pc(trace, index, h) for trace in traces]
                        for h in FOLLOW
                        if h < horizon
                    },
                }
            )
        results = {}
        for subset, included in (
            ("all", packed),
            ("equal_stock", [r for r in packed if r["same_first_rows"]]),
        ):
            results[subset] = {}
            for feat in ("strict", "inventory_free"):
                results[subset][feat] = {
                    "different_known_feature_roots": len(
                        {
                            (r["seed"], r["lock"])
                            for r in included
                            if sorted(f[feat] for f in r["features"]) == [NO, YES]
                        }
                    ),
                    "different_with_unsupported_roots": len(
                        {
                            (r["seed"], r["lock"])
                            for r in included
                            if any(f[feat] == YES for f in r["features"])
                            and all(f[feat] != LIMIT for f in r["features"])
                            and not all(f[feat] == YES for f in r["features"])
                        }
                    ),
                    **{
                        f"credit_row_rate_{rate}": paired_rank(
                            included, horizon, feat, rate
                        )
                        for rate in (0, 2, 3)
                    },
                    **{
                        f"following_pc_{h}": paired_rank(included, h, feat, "pc")
                        for h in FOLLOW
                        if h < horizon
                    },
                }
        result[horizon] = {"pairs": packed, "results": results}
    return result


def chronology(content, exclude_seeds, rules):
    selected = []
    inputs = []
    for game in content["episodes"]:
        seed = game["seed"]
        if seed in exclude_seeds:
            continue
        assert not game["breaks"] and not game["censored"] and not game["own_death"]
        assert game["misses"] == 0 and content["enforce_deadline"]
        trajectory = game["trajectory"]
        for i, board, bank, _, _, _ in public_roots(game, rules):
            event = trajectory[i]
            if (
                i + max(FOLLOW) >= len(trajectory)
                or event["decision_reason"] != "anytime_mcts"
                or bank < 4
                or not any(board)
                or not any(event["board"])
            ):
                continue
            sample = input_after(event)
            inputs.append(sample)
            selected.append(
                {
                    "seed": seed,
                    "lock": i + 1,
                    "features": features(*sample),
                    "returns": returns(trajectory, i, stock(sample[0])),
                    **{f"pc{h}": future_pc(trajectory, i, h) for h in FOLLOW},
                }
            )
    return selected, inputs


def benchmark(inputs, native=None):
    rng = Random(4839)
    output = {}
    for label, data in (
        ("all", inputs),
        ("eligible", [p for p in inputs if rectangle(p[0], len(p[1]))]),
    ):
        output[label] = {}
        for batch in (1, 16, 128):
            selections = [rng.choices(data, k=batch) for _ in range(300)]
            timings = []
            packed_timings = []
            checksum = 0
            for positions in selections:
                if native is None:
                    started = perf_counter_ns()
                    statuses = [probe(*p)[0] for p in positions]
                    timings.append((perf_counter_ns() - started) / 1000)
                else:
                    started = perf_counter_ns()
                    packed = pack(positions)
                    packed_at = perf_counter_ns()
                    statuses, _ = native.probe(packed)
                    ended = perf_counter_ns()
                    timings.append((ended - packed_at) / 1000)
                    packed_timings.append((ended - started) / 1000)
                checksum += sum(map(int, statuses))
            output[label][batch] = describe(timings) | {"checksum": checksum}
            if packed_timings:
                output[label][batch]["including_pack"] = describe(packed_timings)
    return output


def describe(timings):
    return {
        "median_us": median(timings),
        "p95_us": quantiles(timings, n=100, method="inclusive")[94],
    }


def legal_inventories(raw, hold, locks):
    if not locks:
        return {0}
    if not raw:
        return set()
    active, *tail = raw
    choices = [(active, tuple(tail), hold)]
    if hold and active != hold:
        choices.append((hold, tuple(tail), active))
    if not hold and tail:
        choices.append((tail[0], tuple(tail[1:]), active))
    return {
        (1 << (4 * (piece - 1))) + rest
        for piece, later, hand in choices
        for rest in legal_inventories(later, hand, locks - 1)
    }


def verify(inputs, native):
    board = (0,) * 39 + (1008,)
    assert probe(board, (1,), 0)[0] == YES
    assert probe(board, (2,), 0)[0] == NO
    assert probe(board, (2, 1), 0)[0] == YES
    assert probe(board, (2,), 1)[0] == YES
    assert probe((0,) * 38 + (32, 992), (1,), 0)[0] == UNSUPPORTED
    assert probe(board, (1,), 0, budget=0)[0] == LIMIT
    inventory_checks = 0
    for length in range(1, 6):
        for visible in product((1, 2, 6), repeat=length):
            for hand in (0, 1, 2, 6):
                for n in range(1, length + 1):
                    counted = inventory(visible, hand, n)
                    inventories = (
                        {
                            counted - (1 << (4 * (piece - 1)))
                            for piece in (1, 2, 6)
                            if counted & (15 << (4 * (piece - 1)))
                        }
                        if hand or n < length
                        else {counted}
                    )
                    assert inventories == legal_inventories(visible, hand, n)
                    inventory_checks += 1
    checked = Counter()
    unique = sorted(set(inputs))
    for b, raw, hold in unique:
        picked = rectangle(b, len(raw))
        if not picked:
            continue
        rows, locks, gaps = picked
        pool = inventory(raw, hold, locks)
        result, _ = covers_bounded(gaps, pool, rows)
        if result == LIMIT:
            continue
        assert (result == YES) == covers(gaps, pool, rows)
        checked[result] += 1
    packed = pack(unique)
    fixtures = defaultdict(list)
    for free in (False, True):
        status, nodes = native.probe(packed, free=free)
        for i, entry in enumerate(unique):
            expected, expected_nodes, _ = probe(*entry, free=free)
            assert status[i] == expected and nodes[i] == expected_nodes
            if len(fixtures[free, expected]) < 3:
                fixtures[free, expected].append(
                    {
                        "input": entry,
                        "status": expected,
                        "nodes": expected_nodes,
                        "free": free,
                    }
                )
    return {
        "prior_recurrence": dict(checked),
        "hold_inventory_cases": inventory_checks,
        "native_mode_position_pairs": 2 * len(unique),
        "fixtures": [f for cases in fixtures.values() for f in cases],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fork_corpus", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for rows in range(1, 7):
        placements(rows)
    fork_bytes = args.fork_corpus.read_bytes()
    corpus = json.loads(fork_bytes)
    sources = {}
    for file, receipt in corpus["sources"].items():
        data = (HERE / file).read_bytes()
        if sha256(data).hexdigest() != receipt["sha256"]:
            parser.error(f"Fork source changed: {file}")
        report = json.loads(data)
        for arm in ("episodes", "control_episodes"):
            for g in report.get(arm, []):
                if g.get("trajectory"):
                    sources[file, arm, g["seed"]] = g["trajectory"]
    exclude = {
        row["seed"]
        for pane in corpus["horizons"].values()
        for name in ("timely", "non_deadline_control")
        for row in pane[name]["pairs"]
    }
    chron = {}
    merged = []
    inputs = []
    rules = shapes_and_kicks()
    native = StaticPCBatch(args.library)
    for file in PANELS:
        report = (HERE / file).read_bytes()
        picked, sample = chronology(json.loads(report), exclude, rules)
        chron[file] = {
            "sha256": sha256(report).hexdigest(),
            "summary": summarize_windows(picked),
            "returns": summarize_returns(picked),
            "rows": picked,
        }
        merged.extend(picked)
        inputs.extend(sample)
    result = {
        "fork_sha256": sha256(fork_bytes).hexdigest(),
        "forks": forks(corpus, sources),
        "chronology": chron,
        "combined": summarize_windows(merged),
        "returns": summarize_returns(merged),
        "gamma": GAMMA,
        "timing": {"python": benchmark(inputs), "native": benchmark(inputs, native)},
        "verification": verify(inputs, native),
        "native_sha256": sha256(args.library.read_bytes()).hexdigest(),
    }
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
