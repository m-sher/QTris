"""Find visible full-double and PC-double finishes from actually played boards."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chain_audit import score, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from terminal_tsd_pc2 import pack
from tsd_pc2_flexible_tapes import Flexible


def replay(solution, raw, hold, board, bank, combo, d, rules):
    generated = 0
    for i, keys in enumerate(solution["keys"]):
        p = hold if keys[0] == 1 else raw[i]
        if keys[0] == 1:
            hold = raw[i]
        board, lines, spin, _ = move_board(board, raw[i], p, keys, rules)
        at_t = i == len(raw) - 2 - d
        last = i == len(raw) - 1
        assert lines == (2 if at_t or last else 0)
        if at_t:
            assert spin == 2 and any(board)
        if last:
            assert not any(board)
        (bank, combo, attack), _, _ = score(lines, spin, last, bank, combo)
        generated += attack
    assert hold == solution["end_hold"]
    return dict(
        hold=hold,
        bank=bank,
        combo=combo,
        generated=generated,
        after_t_builds=d,
        keys=solution["keys"],
    )


def scan(game, family, rules):
    counts = Counter()
    offers = []
    t = game["trajectory"]
    for i in range(1, len(t)):
        before, e = t[i - 1], t[i]
        bank, combo = before["effect"][:2]
        active, hold, *preview = e["pieces_before"]
        if bank < 4 or not hold or not any(before["board"]):
            continue
        counts["mature_occupied"] += 1
        if any(before["board"][:-4]):
            continue
        m = pack(before["board"])
        cells = m.bit_count()
        if cells not in (16, 20, 24, 28, 32):
            continue
        n = 10 - cells // 4
        if i + n > len(t):
            continue
        counts["size_height_horizon"] += 1
        raw = tuple((active, *preview)[:n])
        factual = t[i : i + n]
        last = factual[-1]
        end = last["pieces_after"][1]
        actual = dict(
            generated=sum(e["effect"][3] for e in factual),
            bank=last["effect"][0],
            combo=last["effect"][1],
            hold=end,
            cells=sum(r.bit_count() for r in last["board"]),
            first_keys=lock_keys(e["keys"]),
        )
        paths = []
        start = perf_counter()
        for d in range(min(3, n - 2) + 1):
            first = family.solve(d, raw, hold, m)
            if first is None:
                continue
            paths.append(
                replay(first, raw, hold, before["board"], bank, combo, d, rules)
            )
            if not actual["cells"] and first["end_hold"] != end:
                match = family.solve(d, raw, hold, m, desired_hold=end)
                if match:
                    paths.append(
                        replay(match, raw, hold, before["board"], bank, combo, d, rules)
                    )
        if paths:
            counts["certified"] += 1
            offers.append(
                dict(
                    lock=i + 1,
                    n=n,
                    origin_bank=bank,
                    reason=e["decision_reason"],
                    factual=actual,
                    paths=paths,
                )
            )
        counts["search_us"] += round(1_000_000 * (perf_counter() - start))
    return dict(seed=game["seed"], locks=len(t), counts=counts, offers=offers)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose fresh output")
    rules = shapes_and_kicks()
    family = Flexible(json.loads(gzip.decompress(args.atlas.read_bytes())), rules)
    out = dict(atlas_sha256=sha256(args.atlas.read_bytes()).hexdigest(), sources={})
    for p in args.sources:
        source = json.loads(p.read_bytes())
        dest = dict(sha256=sha256(p.read_bytes()).hexdigest(), arms={})
        out["sources"][p.name] = dest
        for arm in (
            ("episodes",) if "episodes" in source else ("selected", "paired_fit")
        ):
            games = dest["arms"][arm] = []
            for g in source[arm]:
                row = scan(g, family, rules)
                games.append(row)
                print(arm, g["seed"], row["counts"], flush=True)
                tmp = args.output.with_suffix(".partial")
                tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
                tmp.replace(args.output)


if __name__ == "__main__":
    main()
