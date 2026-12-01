"""Audit occupied-hold supply for the observed two-T-spin surface return."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, landing, payable, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import lock_keys
from pc10_early_pc5 import draw_positions, output, public, read, replay


def schedule(raw, hold, groups):
    states = {(hold, ())}
    for i, draw in enumerate(raw):
        expanded = set()
        for held, word in states:
            for piece, next_hold in {(draw, held), (held, draw)}:
                if (piece == "T") != (i % 5 == 4):
                    continue
                if Counter(word[5 * (i // 5) :] + (piece,)) <= groups[i // 5]:
                    expanded.add((next_hold, word + (piece,)))
        states = expanded
    return [
        {"end_hold": hand, "played": "".join(word)} for hand, word in sorted(states)
    ]


def sample(game, i, roots, raw, starts, groups):
    visible, remainder, hold, bank, combo = public(roots[i])
    tape = raw[starts[i] : starts[i] + 10]
    word = "".join(PIECES[p] for p in tape)
    trace = game["trajectory"][i : i + 10]
    after = trace[-1]
    cells = sum(row.bit_count() for row in after["board"])
    stock = sum(row.bit_count() for row in roots[i][1])
    typed = groups[0] + groups[1]
    return dict(
        start=i + 1,
        active_word=word,
        start_hold=PIECES[hold],
        end_hold=PIECES[after["pieces_after"][1]],
        start_bank=bank,
        start_combo=combo,
        end_combo=after["effect"][1],
        active_bag_index=starts[i] % 7,
        visible="".join(PIECES[p] for p in visible),
        remainder="".join(PIECES[p] for p in range(1, 8) if remainder & (1 << (p - 1))),
        missing_inventory=dict(typed - Counter(PIECES[hold] + word)),
        feasible_setup_orders={h: schedule(word, h, groups) for h in PIECES[1:]},
        generated=sum(e["effect"][3] for e in trace),
        net_payable=payable(after["effect"][0]) - payable(bank),
        clears=[e["effect"][2] for e in trace],
        start_cells=stock,
        end_cells=cells,
        perfect_clears=sum(e["effect"][2] > 0 and not any(e["board"]) for e in trace),
    )


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("certificate", "fresh", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    compressed = a.certificate.read_bytes()
    certificate = json.loads(gzip.decompress(compressed))
    fresh = read(a.fresh)
    identity = sha256(a.fresh.read_bytes()).hexdigest()
    assert certificate["cohorts"][-1]["sha256"] == identity
    assert certificate["cohorts"][-1]["arm"] == "selected"
    route = certificate["proofs"]["geometry_combo"]["route"]["moves"]
    seed, start = route[0]["seed"], route[0]["lock"]
    assert len(route) == 10 and [
        (r["seed"], r["lock"], r["reflected"]) for r in route
    ] == [(seed, start + i, False) for i in range(10)]
    game = next(g for g in fresh["selected"] if g["seed"] == seed)
    rules = shapes_and_kicks()
    roots, raw, starts = draw_positions(game, rules)
    begin = start - 1
    typed, spin_types = [], []
    for r in route:
        keys = lock_keys(r["keys"])
        use_hold = keys[0] == 1
        kind = r["pieces_before"][int(use_hold)]
        typed.append(PIECES[kind])
        pose, _ = landing(r["board_before"], kind, keys[int(use_hold) :], rules)
        spin_types.append(pose[-1])
    groups = (Counter(typed[:5]), Counter(typed[5:]))
    assert [r["rows"] for r in route] == [0, 0, 0, 0, 2] * 2
    assert [typed[4], typed[9]] == ["T", "T"] and spin_types[4] == spin_types[9] == 2
    assert route[-1]["board_after"] == route[0]["board_before"]
    assert route[-1]["next_combo"] == route[0]["combo"]
    first, second = (
        sample(game, i, roots, raw, starts, groups) for i in (begin, begin + 10)
    )
    played = "".join(typed)
    assert first["feasible_setup_orders"][first["start_hold"]] == [
        {"end_hold": first["end_hold"], "played": played}
    ]
    count = replay(
        core(),
        seed,
        public(roots[begin]),
        raw[starts[begin] :],
        game["trajectory"][begin : begin + 20],
        roots[begin][1],
        rules,
    )
    output(
        a.out,
        dict(
            source_sha256=identity,
            certificate_sha256=sha256(compressed).hexdigest(),
            seed=seed,
            played=played,
            spin_types=spin_types,
            verified_locks=count,
            starting_board=roots[begin][1],
            first=first,
            second=second,
        ),
    )


if __name__ == "__main__":
    main()
