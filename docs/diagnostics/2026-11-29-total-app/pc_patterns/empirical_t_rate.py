"""Certify the T-rate-constrained mean of the fresh selected placement graph."""

from argparse import ArgumentParser
from collections import deque
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from chain_audit import PIECES, shapes_and_kicks
from empirical_cycle_certificate import (
    adjacency,
    components,
    graph,
    inputs,
    karp,
    potential,
    tight_cycle,
    transitions,
    verify as verify_geometry,
)
from known_book_keycheck import core

PRICE = 3
WEIGHTED_RATE = Fraction(7, 10)
T_RATE = Fraction(1, 7)
MODE = "geometry"


def played_piece(row):
    active, hold, preview, *_ = row.pieces_before
    return (hold or preview) if row.keys[0] == 1 else active


def reweight(edges, ts, price):
    return [
        (u, v, price.denominator * w - price.numerator * t)
        for (u, v, w), t in zip(edges, ts, strict=True)
    ]


def maximize(n, edges, groups, labels):
    internal = {}
    for u, v, w in edges:
        if labels[u] == labels[v]:
            internal.setdefault(labels[u], []).append((u, v, w))
    score_width = max(abs(w) for _, _, w in edges) * n
    if score_width >= 2**31:
        raise ValueError("Karp paths would exceed the exact accumulator")
    best = max(karp(groups[label], e) for label, e in internal.items())
    p = potential(n, edges, best)
    return tight_cycle(n, edges, best, p)


def join(edges, start, end, out):
    predecessor = {start: None}
    queue = deque([start])
    while end not in predecessor and queue:
        for i in out[queue.popleft()]:
            _, v, _ = edges[i]
            if v not in predecessor:
                predecessor[v] = i
                queue.append(v)
    trail = []
    while end != start:
        edge = predecessor[end]
        trail.append(edge)
        end = edges[edge][0]
    return trail[::-1]


def cycle_ledger(edges, ts, cycle):
    return dict(
        locks=len(cycle),
        credit=sum(edges[i][2] for i in cycle),
        ts=sum(ts[i] for i in cycle),
    )


def certify(n, edges, ts):
    out, rev = adjacency(n, edges, range(len(edges)))
    groups, labels = components(out, rev)
    high, low = (
        maximize(n, reweight(edges, ts, price), groups, labels)
        for price in (Fraction(2), Fraction(7, 2))
    )
    u, v = edges[high[0]][0], edges[low[0]][0]
    if labels[u] != labels[v]:
        raise ValueError("The primal witnesses occupy different components")
    outgoing = [[] for _ in range(n)]
    for i, (start, _, _) in enumerate(edges):
        outgoing[start].append(i)
    return dict(
        price=PRICE,
        priced_rate=(WEIGHTED_RATE.numerator, WEIGHTED_RATE.denominator),
        optimal_rate=(
            (WEIGHTED_RATE + PRICE * T_RATE).numerator,
            (WEIGHTED_RATE + PRICE * T_RATE).denominator,
        ),
        node_potential=potential(
            n, reweight(edges, ts, Fraction(PRICE)), WEIGHTED_RATE
        ),
        high=dict(edges=high, repetitions=13, **cycle_ledger(edges, ts, high)),
        low=dict(edges=low, repetitions=1, **cycle_ledger(edges, ts, low)),
        high_to_low=join(edges, u, v, outgoing),
        low_to_high=join(edges, v, u, outgoing),
        component_nodes=len(groups[labels[u]]),
    )


def arrive(edges, path, start):
    for i in path:
        u, v, _ = edges[i]
        if u != start:
            raise ValueError("Disconnected certificate path")
        start = v
    return start


def verify(n, edges, ts, proof):
    price = proof["price"]
    rate = Fraction(*proof["priced_rate"])
    optimal = Fraction(*proof["optimal_rate"])
    if not (price > 0 and rate + price * T_RATE == optimal < Fraction(6, 5)):
        raise ValueError("Invalid strict upper bound")
    p = proof["node_potential"]
    if len(p) != n or any(type(x) is not int for x in p):
        raise ValueError("Invalid potential")
    priced_edges = reweight(edges, ts, Fraction(price))
    if any(
        p[v] - p[u] < rate.denominator * w - rate.numerator for u, v, w in priced_edges
    ):
        raise ValueError("A priced edge violates the potential certificate")
    mixture = {key: 0 for key in ("locks", "ts", "credit")}
    for arm in ("high", "low"):
        witness = proof[arm]
        path = witness["edges"]
        start = edges[path[0]][0]
        if arrive(edges, path, start) != start:
            raise ValueError("A primal witness does not close")
        values = cycle_ledger(edges, ts, path)
        if any(values[k] != witness[k] for k in values):
            raise ValueError("A primal cycle ledger does not match its edges")
        if Fraction(values["credit"] - price * values["ts"], values["locks"]) != rate:
            raise ValueError("A primal cycle does not attain the priced bound")
        if witness["repetitions"] <= 0:
            raise ValueError("Invalid cycle repetition count")
        for k, value in values.items():
            mixture[k] += witness["repetitions"] * value
    if (
        Fraction(mixture["ts"], mixture["locks"]) != T_RATE
        or Fraction(mixture["credit"], mixture["locks"]) != optimal
    ):
        raise ValueError("The mixed cycles do not attain the T-rate-constrained bound")
    high, low = (edges[proof[arm]["edges"][0]][0] for arm in ("high", "low"))
    if (
        arrive(edges, proof["high_to_low"], high) != low
        or arrive(edges, proof["low_to_high"], low) != high
    ):
        raise ValueError("The primal cycles cannot be traversed in a common component")
    out, rev = adjacency(n, edges, range(len(edges)))
    groups, labels = components(out, rev)
    if len(groups[labels[high]]) != proof["component_nodes"]:
        raise ValueError("Primal component size differs")
    return mixture


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("fresh", "geometry_proof", "receipt"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    recorded = args.geometry_proof.read_bytes()
    geometry_proof = json.loads(gzip.decompress(recorded))
    source = geometry_proof["cohorts"][-1]
    if source["arm"] != "selected":
        raise ValueError("Expected the fresh selected-parent augmentation")
    rows, cohorts = transitions(
        [*inputs(), (args.fresh, "selected", source["sha256"])],
        core(),
        shapes_and_kicks(),
    )
    if cohorts != geometry_proof["cohorts"]:
        raise ValueError("The selected graph input does not match the pinned receipt")
    original = geometry_proof["proofs"][MODE]
    verify_geometry(rows, MODE, original)
    n, edges = graph(rows, MODE)
    ts = [int(played_piece(row) == PIECES.index("T")) for row in rows]
    manifest = dict(
        geometry_sha256=sha256(recorded).hexdigest(),
        nodes=n,
        edges=len(edges),
        original_maximum=cycle_ledger(edges, ts, original["cycle"]),
    )
    if args.verify:
        saved = json.loads(gzip.decompress(args.receipt.read_bytes()))
        if saved["manifest"] != manifest:
            raise ValueError("Receipt addresses a different selected graph")
        proof = saved["proof"]
    else:
        proof = certify(n, edges, ts)
    mixing = verify(n, edges, ts, proof)
    invariant_pieces = {
        name: sum(
            proof[arm]["repetitions"]
            for arm in ("high", "low")
            for i in proof[arm]["edges"]
            if PIECES[played_piece(rows[i])] == name
        )
        for name in ("I", "O", "T")
    }
    if args.verify:
        if saved["mixture"] != mixing or saved["invariant_pieces"] != invariant_pieces:
            raise ValueError("Mixed cycle ledger differs")
    else:
        with args.receipt.open("xb") as receipt:
            receipt.write(
                gzip.compress(
                    json.dumps(
                        dict(
                            manifest=manifest,
                            proof=proof,
                            mixture=mixing,
                            invariant_pieces=invariant_pieces,
                        ),
                        separators=(",", ":"),
                    ).encode(),
                    mtime=0,
                )
            )
    print("Rate", Fraction(*proof["optimal_rate"]), "mixture", mixing)
    if "tensorflow" in sys.modules:
        raise ValueError("CPU audit imported TensorFlow")


if __name__ == "__main__":
    main()
