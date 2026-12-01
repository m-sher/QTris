"""Certify a minimum perfect-clear frequency on mature recorded transitions."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import gzip
import json
from math import lcm
from pathlib import Path
import sys

from chain_audit import PIECES
from empirical_cycle_certificate import (
    adjacency,
    certify,
    components,
    core,
    graph,
    inputs,
    load_rollout,
    replay,
    route,
    shapes_and_kicks,
    transitions,
    verify,
)


TARGET = Fraction(6, 5)
STATE_MODE = "geometry_combo_hold"
PENALTIES = {STATE_MODE: Fraction(16, 3), "geometry": Fraction(20, 3)}


def rational(number):
    return [number.numerator, number.denominator]


def cycle_totals(rows, indices):
    return dict(
        locks=len(indices),
        credit=sum(rows[i].credit for i in indices),
        perfect_clears=sum(rows[i].perfect_clear for i in indices),
    )


def repetition_phases(active):
    period = lcm(len(active), 7)
    return [
        phase
        for phase in range(7)
        if all(
            len({active[(i + j) % len(active)] for j in range(7)}) == 7
            for i in range(phase, phase + period, 7)
        )
    ]


def physical_period(rows, indices, engine, environment, rules):
    witness = route(rows, indices, engine, environment, rules, match_state=True)
    doubled = not witness["exact_orientation_return"]
    if doubled:
        witness = route(rows, indices * 2, engine, environment, rules, match_state=True)
    moves = witness["moves"]
    assert witness["exact_orientation_return"]
    assert all(
        move["keys"]
        and move["hold_match_next"]
        and move["combo_match_next"]
        and move["pieces_before"][1]
        for move in moves
    )
    active = tuple(move["pieces_before"][0] for move in moves)
    played = tuple(move["pieces_before"][move["keys"][0] == 1] for move in moves)
    supply = Counter(active)
    assert supply == Counter(played)
    raw = tuple(active[i % len(active)] for i in range(len(active) + 6))
    initial = moves[0]
    bank = 4
    steps = []
    for move in moves:
        bank += move["net_bank"]
        steps.append(
            dict(
                keys=move["keys"],
                board=move["board_after"],
                hold=move["pieces_after"][1],
                effect=[bank, move["next_combo"], move["rows"], move["realized"], 0],
            )
        )
    assert replay(
        environment,
        initial["seed"],
        (raw[:6], 0, initial["pieces_before"][1], 4, initial["combo"]),
        raw,
        steps,
        initial["board_before"],
        rules,
    ) == len(moves)
    return dict(
        orientation_doubled=doubled,
        physical_locks=len(moves),
        reflected_locks=sum(m["reflected"] for m in moves),
        active_word="".join(PIECES[p] for p in active),
        played_word="".join(PIECES[p] for p in played),
        played_counts={PIECES[p]: supply[p] for p in range(1, 8)},
        legal_repeating_bag_phases=repetition_phases(active),
        edges=[[m["seed"], m["lock"], m["reflected"]] for m in moves],
    )


def proof_values(rows, mode, penalty, proof):
    verify(rows, mode, proof, penalty)
    upper = Fraction(*proof["rate"]) / penalty.denominator
    need = (TARGET - upper) / penalty
    return dict(
        penalty=rational(penalty),
        upper=rational(upper),
        minimum_pc_fraction=rational(need),
        tight_cycle=cycle_totals(rows, proof["cycle"]),
        certificate=proof,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    environment, rules = core(), shapes_and_kicks()
    rows, records = transitions(inputs(), environment, rules, include_empty=True)
    data = dict(
        cohorts=records,
        target=rational(TARGET),
        perfect_clear_edges=sum(r.perfect_clear for r in rows),
        empty_departures=sum(not any(r.before) for r in rows),
        models={},
    )
    saved = json.loads(gzip.decompress(args.out.read_bytes())) if args.verify else None
    for mode, penalty in PENALTIES.items():
        certificate = (
            saved["models"][mode]["certificate"]
            if saved
            else certify(rows, mode, penalty)
        )
        data["models"][mode] = proof_values(rows, mode, penalty, certificate)
    exact = data["models"][STATE_MODE]
    upper = Fraction(*exact["upper"])
    other = (
        saved["lower_rate_support"] if saved else certify(rows, STATE_MODE, 6)["cycle"]
    )
    support = exact["certificate"]["cycle"], other
    n, edges = graph(rows, STATE_MODE)
    _, component = components(*adjacency(n, edges, range(len(edges))))
    assert len({component[edges[i][0]] for cycle in support for i in cycle}) == 1
    engine = load_rollout()
    data["lower_rate_support"] = other
    data["exact_support"] = []
    for cycle in support:
        assert all(
            edges[a][1] == edges[b][0]
            for a, b in zip(cycle, cycle[1:] + cycle[:1], strict=True)
        )
        totals = cycle_totals(rows, cycle)
        net = totals["credit"] - PENALTIES[STATE_MODE] * totals["perfect_clears"]
        assert net / totals["locks"] == upper
        data["exact_support"].append(
            {**totals, **physical_period(rows, cycle, engine, environment, rules)}
        )
    attained = [Fraction(c["credit"], c["locks"]) for c in data["exact_support"]]
    assert min(attained) < TARGET < max(attained)
    if saved:
        if data != saved:
            raise ValueError("The rebuilt certificate or witness differs")
    else:
        with args.out.open("xb") as handle:
            handle.write(
                gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
            )
    if "tensorflow" in sys.modules:
        raise ValueError("CPU audit imported TensorFlow")
    for mode, model in data["models"].items():
        print(mode, {k: v for k, v in model.items() if k != "certificate"})
    for model in data["exact_support"]:
        print({k: v for k, v in model.items() if k != "edges"})


if __name__ == "__main__":
    main()
