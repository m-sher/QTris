"""Measure actual staggered difficult-clear ten-lock returns against existing books."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from burst_depth4_public import graph_edges, host_prefix
from burst_public_value import overlay
from chain_audit import PIECES, payable, score, seed_draws, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from single_burst_public import single_edges
from terminal_tsd_pc2_public import P, atlas_book, board_key, closed2649, records, rows
from visible_survival_audit import core, real_replay


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def staggered(lines):
    clear = [i for i, n in enumerate(lines) if n]
    return bool(clear and clear[-1] - clear[0] + 1 != len(clear))


def patterns(n):
    if not n:
        yield ()
    for i in range(1, n + 1):
        for rest in patterns(n - i):
            yield (i, *rest)


def bounds():
    estimates = {}
    for order in patterns(4):
        gapped = len(order) > 1
        if not gapped:
            continue
        floor, maximum = [], []
        slots = range(1, 10)
        for timing in combinations(slots, len(order) - 1):
            ns = dict(zip((*timing, 10), order, strict=True))
            stock = 0
            for i in range(1, 10):
                stock += 4 - 10 * ns.get(i, 0)
                if stock <= 0:
                    break
            if stock <= 0:
                continue
            track = []
            for full in (False, True):
                bank, combo = 4, -1
                income = 0
                for i in range(1, 11):
                    n = ns.get(i, 0)
                    (bank, combo, attack), _, _ = score(
                        n, 2 if full else 3 if n else 0, i == 10, bank, combo
                    )
                    income += attack
                track.append(income + payable(bank) - 4)
            if staggered(tuple(ns.get(i, 0) for i in range(1, 11))):
                floor.append(track[0])
                maximum.append(track[1])
        estimates["+".join(map(str, order))] = dict(
            timings=len(floor),
            floor=min(floor),
            ceiling=max(maximum),
            all_minis_guaranteed_12=sum(v >= 12 for v in floor),
            optimistic_12=sum(v >= 12 for v in maximum),
        )
    return estimates


def facts(game, rules):
    trace = game["trajectory"]
    raw = tuple(PIECES.index(x) for x in seed_draws(game["seed"], len(trace) + 10))
    cursor = 0
    result = []
    seams = 0
    for i, event in enumerate(trace):
        original_hand = event["pieces_before"][1]
        hand = original_hand
        if (
            i
            and i + 10 <= len(trace)
            and hand
            and trace[i - 1]["effect"][0] >= 4
            and not any(trace[i - 1]["board"])
        ):
            seams += 1
            window = trace[i : i + 10]
            if any(window[-1]["board"]) or any(
                not any(x["board"]) for x in window[:-1]
            ):
                cursor += 1
                continue
            start, combo = trace[i - 1]["effect"][:2]
            bank = start
            grew = 0
            generated = 0
            state = [0] * 40
            edges, spins, lines = [], [], []
            for j, item in enumerate(window):
                active = raw[cursor + j]
                assert item["pieces_before"] == [
                    active,
                    hand,
                    *raw[cursor + j + 1 : cursor + j + 6],
                ]
                keys = lock_keys(item["keys"])
                used = keys[0] == 1
                placed = hand if used else active
                after, n, spin, _ = move_board(state, active, hand, keys, rules)
                (b, c, attack), base, hard = score(
                    n, spin, bool(n and not any(after)), bank, combo
                )
                assert after == item["board"] and item["effect"] == [b, c, n, attack, 0]
                assert b >= bank and (not n or hard)
                edges.append(
                    (
                        (j, board_key(state)),
                        (j + 1, board_key(after)),
                        placed,
                        n,
                        base,
                        used,
                    )
                )
                if used:
                    hand = active
                bank, combo, state = b, c, after
                assert item["pieces_after"][1] == hand
                grew = max(
                    grew, 40 - next((row for row, bits in enumerate(state) if bits), 40)
                )
                generated += attack
                spins.append(spin)
                lines.append(n)
            assert sum(lines) == 4
            result.append(
                dict(
                    lock=i + 1,
                    lines=lines,
                    spins=spins,
                    credit=generated + payable(bank) - payable(start),
                    generated=generated,
                    net_bank=payable(bank) - payable(start),
                    height=grew,
                    staggered=staggered(lines),
                    effects=edges,
                )
            )
        cursor += 1 + int(not original_hand and event["keys"][0] == 1)
    return seams, result


def closures(needed):
    native, proof = closed2649()
    ninth = read(P / "terminal_tsd_pc2_prefix_atlas01.json.gz")
    burst = read(P / "burst_discovery_overlay01.json.gz")
    wildcard = read(P / "burst_depth4_catalog197_01.json.gz")
    common = [*records(native), *atlas_book(ninth), *overlay(burst)]
    nodes = {board for r in common for depth, board in r[:2] if depth == 4}
    missing = set(wildcard["discovery"]["anchors"])
    missing = {mask for mask in missing if board_key(rows(mask)) not in nodes}
    common.extend(graph_edges(host_prefix(wildcard["prefix_records"], missing)))
    common.extend(graph_edges(wildcard["suffix_records"]))
    scores = set()
    for src, dst, p, n, base, keys in common:
        x = src, dst, p, n, base, keys[0] == 1
        if x in needed:
            scores.add(x)
    more = scores.copy()
    mixed = P / "global_burst_prefix01.json.gz"
    singles = P / "single_burst_full01.npz"
    for src, dst, p, n, base, keys in overlay(read(mixed)):
        x = src, dst, p, n, base, keys[0] == 1
        if x in needed:
            more.add(x)
    for src, dst, p, n, base, keys in single_edges(singles):
        x = src, dst, p, n, base, keys[0] == 1
        if x in needed:
            more.add(x)
    proof.update(
        {
            name: sha256((P / name).read_bytes()).hexdigest()
            for name in (
                "terminal_tsd_pc2_prefix_atlas01.json.gz",
                "burst_discovery_overlay01.json.gz",
                "burst_depth4_catalog197_01.json.gz",
                mixed.name,
                singles.name,
            )
        }
    )
    return scores, more, proof


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("confirmation", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("discovery", type=Path, nargs="+")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    sources = {}
    selected = defaultdict(list)
    for source in [*sorted(args.discovery), args.confirmation]:
        raw = source.read_bytes()
        sources[source.name] = sha256(raw).hexdigest()
        doc = json.loads(raw)
        if source == args.confirmation:
            for arm in ("selected", "paired_fit"):
                selected[arm].extend(doc[arm])
        else:
            selected["discovery"].extend(doc["episodes"])
    train = {g["seed"] for g in selected["discovery"]}
    validation = {g["seed"] for a in ("selected", "paired_fit") for g in selected[a]}
    assert len(train) == 24 and len(validation) == 16 and train.isdisjoint(validation)
    rules, env = shapes_and_kicks(), core()
    factual = {}
    needed = set()
    for arm, games in selected.items():
        factual[arm] = []
        for g in games:
            count, lines = facts(g, rules)
            for r in lines:
                needed.update(r["effects"])
            factual[arm].append((g, count, lines))
    wildcard, full, proof = closures(needed)
    report = dict(sources=sources, graphs=proof, analytic=bounds(), arms={})
    for arm, games in factual.items():
        stats = Counter()
        timeline = Counter()
        audited = set()
        entries = []
        for game, n, lines in games:
            stats["mature_seams"] += n
            for r in lines:
                pattern = "".join(str(n) for n in r["lines"])
                r["missing_wildcard"] = [
                    i + 1 for i, x in enumerate(r["effects"]) if x not in wildcard
                ]
                r["missing_full"] = [
                    i + 1 for i, x in enumerate(r.pop("effects")) if x not in full
                ]
                stats["ten_returns"] += 1
                stats["target12"] += r["credit"] >= 12
                stats["target13"] += r["credit"] >= 13
                if r["credit"] >= 12:
                    timeline[pattern] += 1
                    if r["staggered"]:
                        stats["staggered12"] += 1
                        stats["staggered13"] += r["credit"] >= 13
                        stats["staggered12_bottom4"] += r["height"] <= 4
                        stats["staggered12_only_singles"] += (
                            sum(n > 0 for n in r["lines"]) == 4
                        )
                        stats["staggered12_missing_wildcard"] += bool(
                            r["missing_wildcard"]
                        )
                        stats["staggered12_missing_full"] += bool(r["missing_full"])
                        if pattern not in audited:
                            i = r["lock"] - 1
                            keys = [q["keys"] for q in game["trajectory"][i : i + 10]]
                            checks = real_replay(game, i, keys, rules, env)
                            assert [x["effect"] for x in checks] == [
                                x["effect"] for x in game["trajectory"][i : i + 10]
                            ]
                            stats["core_keys"] += i + 10
                            audited.add(pattern)
            entries.append(dict(seed=game["seed"], rows=lines))
        report["arms"][arm] = dict(stats=stats, patterns=timeline, games=entries)
        print(arm, stats, timeline, flush=True)
    with args.output.open("x") as dest:
        json.dump(report, dest, separators=(",", ":"))
        dest.write("\n")


if __name__ == "__main__":
    main()
