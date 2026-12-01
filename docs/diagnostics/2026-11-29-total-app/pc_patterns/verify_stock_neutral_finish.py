"""Check the suffix bound against a separate scorer and recover factual controls."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from hashlib import sha256
from pathlib import Path

from chain_audit import PIECES, score, shapes_and_kicks
from combo_refill_play import fixture
from known_book_keycheck import core
from pc10_early_pc5 import draw_positions, output, read, replay
from retro_retile_closure import digest
from stock_neutral_finish import bind, step


@cache
def upper(raw, hold, wanted, left, combo):
    if not raw:
        return 0 if not left and wanted in (0, hold) else -1000
    best = -1000
    for piece, after_hold in {(raw[0], hold), (hold, raw[0])}:
        name = PIECES[piece]
        size = {"O": 0, "I": 4}.get(name, 3)
        for rows in range(min(left, size) + 1):
            (bank, c, generated), _, _ = score(
                rows, 2 if name == "T" else 3, False, 4, combo
            )
            later = upper(raw[1:], after_hold, wanted, left - rows, c)
            if later >= 0:
                best = max(best, generated + bank - 4 + later)
    return best


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("broad", type=Path)
    p.add_argument("targeted", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    broad, targeted = read(a.broad), read(a.targeted)
    assert (
        broad["inputs"] == targeted["inputs"]
        and digest(a.library) == broad["library_sha256"]
    )
    fn, env, rules = bind(a.library), core(), shapes_and_kicks()
    games = {}
    for name, h in broad["inputs"].items():
        s = a.broad.parent.parent / name
        assert digest(s) == h
        for g in read(s)["episodes"]:
            games[g["seed"]] = g, draw_positions(g, rules)

    def rngorder(r):
        return sha256(str((r["seed"], r["start"])).encode()).digest()

    optimistic = sorted(broad["results"], key=rngorder)[:100]
    optimistic += [
        r
        for r in broad["results"]
        if any(v["status"] != -2 for v in r["arms"].values())
    ]
    checked = 0
    for r in optimistic:
        g, (roots, raw, cursors) = games[r["seed"]]
        i = r["start"] - 1
        f = i + 29
        for arm, h in [("same_hold", roots[i][4][1]), ("any_hold", 0)]:
            if arm not in r["arms"]:
                continue
            calc = upper(
                tuple(raw[cursors[f] : cursors[f] + 6]),
                roots[f][4][1],
                h,
                r["rows"],
                roots[f][3],
            )
            assert calc == r["arms"][arm]["relaxed"]
            checked += 1
    outcomes = Counter()
    positive = []
    for r in sorted(targeted["results"], key=rngorder)[:20]:
        g, (roots, raw, cursors) = games[r["seed"]]
        i = r["start"] - 1
        f = i + 29
        tr = g["trajectory"]
        need = r["need"] + r["original"] - 42
        st, stats, seq = step(
            fn,
            roots[f],
            raw[cursors[f] :],
            r["rows"],
            need,
            tr[f + 5]["pieces_after"][1],
            500000,
        )
        assert st in (1, 2)
        outcomes[st] += 1
        if seq:
            assert (
                replay(
                    env,
                    g["seed"],
                    fixture(raw, 0, -1, -1),
                    raw,
                    [*tr[:f], *seq],
                    [0] * 40,
                    rules,
                )
                == f + 6
            )
            positive.append(
                dict(seed=r["seed"], start=r["start"], checked=f + 6, nodes=stats[0])
            )
    assert positive
    output(
        a.out,
        dict(
            broad_sha256=digest(a.broad),
            targeted_sha256=digest(a.targeted),
            upper_checks=checked,
            control_status=dict(outcomes),
            positive=positive,
        ),
    )


if __name__ == "__main__":
    main()
