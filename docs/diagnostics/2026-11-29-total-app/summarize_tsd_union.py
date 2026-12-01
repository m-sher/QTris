"""Check terminal ledgers and attribute added live graph edges to their sources."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from live_tsd_union import ARMS, PaidOverlay, physical_effect
from chain_audit import shapes_and_kicks
from full_leaf_live_verify import verify_keys
from visible_survival_audit import core


def timing(values):
    if not values:
        return None
    ranks = sorted(values)
    n = len(ranks)
    return dict(
        n=n, median=median(ranks), p95=ranks[(95 * n - 1) // 100], max=ranks[-1]
    )


def signature(edge):
    a, b = ((n, tuple(board)) for n, board in (edge["before"], edge["after"]))
    return a, b, edge["piece"], edge["swap"], edge["lines"], edge["base"]


def paid_families(verified):
    edges = [e for g in verified["games"]["union"] for e in g["novel"]]
    sought = {signature(edge) for edge in edges}
    reaches = defaultdict(set)
    for family, (a, b, piece, n, base, keys) in PaidOverlay().records():
        sig = a, b, piece, keys[0] == 1, n, base
        if sig in sought:
            reaches[sig].add(family)
    assert reaches.keys() == sought
    return {
        "distinct": Counter("+".join(sorted(s)) for s in reaches.values()),
        "played": Counter("+".join(sorted(reaches[signature(e)])) for e in edges),
    }


def summarize(games, verified, rules, env):
    for game in games:
        assert verify_keys(game, env, rules) == game["locks"]
    book, locked, searches, starts, finishes = Counter(), Counter(), [], [], []
    caps, populated, routes = Counter(), Counter(), defaultdict(Counter)
    episodes = []
    for game, proved in zip(games, verified, strict=True):
        assert game["seed"] == proved["seed"]
        locked.update(proved["counts"])
        book.update(proved["completed_routes"])
        caps.update(proved["warm_root_caps"])
        trace = game["trajectory"]
        novel = {edge["lock"] for edge in proved["novel"]}
        for attempt in game["book"]["attempts"]:
            if not attempt["completed"]:
                continue
            begin = attempt["start_lock"]
            locks = range(begin, begin + attempt["locks"])
            kind = "expanded" if novel.intersection(locks) else "original"
            route = tuple(
                physical_effect(trace, i - 1, i - begin, rules) for i in locks
            )
            routes[kind][route] += 1
            if attempt["mature"]:
                populated[kind] += 1
        warm = [q for q in game["book"]["queries"] if q["mature"] and q["entering"]]
        for row in warm:
            searches.append(row["milliseconds"])
            if row.get("keys"):
                starts.append(row["milliseconds"])
        finishes.extend(game["book"]["fallback_finishes"])
        episodes.append(
            dict(
                seed=game["seed"],
                realized=game["realized_attack"],
                bank=game["terminal_bank"],
                payable=game["cashable_terminal_surge_potential"],
                novel_locks=len(proved["novel"]),
                completed_routes=proved["completed_routes"],
                warm_root_caps=proved["warm_root_caps"],
            )
        )
    return dict(
        timing_ms=timing([t for game in games for t in game["timings"]]),
        warm_root_ms=timing(searches),
        warm_selected_ms=timing(starts),
        book_starts=sum(len(g["book"]["attempts"]) for g in games),
        book_route_completions=book,
        warm_completions=populated,
        unique_completed_routes={k: len(v) for k, v in routes.items()},
        highest_route_repetitions={k: max(v.values()) for k, v in routes.items()},
        warm_root_caps=caps,
        locks_by_reason=locked,
        fallback_finish_events=len(finishes),
        episodes=episodes,
    )


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ("raw", "verified", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    blob = args.raw.read_bytes()
    if args.raw.suffix == ".gz":
        blob = decompress(blob)
    raw, verified = json.loads(blob), json.loads(args.verified.read_bytes())
    assert sha256(blob).hexdigest() == verified["source_sha256"]
    assert verified["plan_sha256"] == raw["plan_sha256"]
    divergences = []
    for pair, a, b in zip(verified["pairs"], raw["closed"], raw["union"], strict=True):
        assert pair["seed"] == a["seed"] == b["seed"]
        diff = pair["first_difference"]
        reasons = (
            [g["trajectory"][diff - 1]["decision_reason"] for g in (a, b)]
            if diff
            else None
        )
        divergences.append(dict(**pair, reasons=reasons))
    rules, env = shapes_and_kicks(), core()
    receipt = dict(
        source_sha256=verified["source_sha256"],
        families=paid_families(verified),
        arms={a: summarize(raw[a], verified["games"][a], rules, env) for a in ARMS},
        divergences=divergences,
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
