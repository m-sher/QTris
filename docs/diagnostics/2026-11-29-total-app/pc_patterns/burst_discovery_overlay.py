"""Compile public consecutive-clear geometry discovered on separate ten-piece tapes."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import score, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import rows
from terminal_tsd_pc2_atlas import stock
from tsd_discovery_overlay import build_prefixes, reflect
from tsd_pc2_flexible_tapes import Flexible


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("atlas", "witnesses", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("panels", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    atlas = json.loads(gzip.decompress(args.atlas.read_bytes()))
    source = json.loads(args.witnesses.read_bytes())
    assert source["atlas_sha256"] == sha256(args.atlas.read_bytes()).hexdigest()
    raws = {
        (g["seed"], r["lock"]): (r["raw"], r["hold"])
        for file in args.panels
        for g in json.loads(file.read_bytes())["arms"]["episodes"]
        for r in g["entries"]
    }
    selected = set()
    mirror = (0, 1, 3, 2, 4, 7, 6, 5)
    used = set()
    for game in source["arms"]["episodes"]:
        for entry in game["entries"]:
            site = game["seed"], entry["lock"]
            assert site not in used
            used.add(site)
            raw, hand = raws[site]
            witness = entry["witness"]
            if not witness:
                continue
            seq = tuple(witness["lines"])
            bits = witness["target"]
            pieces = []
            for piece, keys in zip(raw, witness["keys"][: 10 - len(seq)]):
                if keys[0] == 1:
                    piece, hand = hand, piece
                pieces.append(piece)
            selected.add((seq, bits, stock(pieces)))
            selected.add((seq, reflect(bits), stock(mirror[p] for p in pieces)))
    assert used == set(raws)
    rules = shapes_and_kicks()
    family = Flexible(dict(pc=[], tsd=[], builds=[]), rules)
    pools, add, physical = build_prefixes(selected, family)
    candidates = defaultdict(set)
    for seq, bits, _ in physical:
        candidates[seq].add(bits)
    for graph in sorted(atlas["arcs"], key=lambda g: -len(g["lines"])):
        seq = tuple(graph["lines"])
        allowed = candidates[seq]
        for before, p, after, spin, keys in graph["actions"]:
            if before not in allowed:
                continue
            lines = seq[0]
            pc = not after
            _, base, difficult = score(lines, spin, pc, 4, -1)
            assert difficult and pc == (len(seq) == 1)
            add(10 - len(seq), before, after, p, lines, base, keys)
            candidates[seq[1:]].add(after)
    records = []
    for depth, layer in sorted(pools.items()):
        for (b, a, p, lines, base), keys in sorted(layer.items()):
            board, n, spin, swap = move_board(rows(b), p, p, keys, rules)
            assert board == rows(a) and n == lines and not swap
            assert score(n, spin, not a, 4, -1)[1] == base
            records.append((depth, b, a, p, lines, base, keys))
    result = dict(
        atlas=source["atlas_sha256"],
        witnesses=sha256(args.witnesses.read_bytes()).hexdigest(),
        panels={p.name: sha256(p.read_bytes()).hexdigest() for p in args.panels},
        seeds=sorted({seed for seed, _ in used}),
        classes=len(selected),
        physical=len(physical),
        records=records,
    )
    with args.output.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(result, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )
    print(len(selected), len(physical), len(records), flush=True)


if __name__ == "__main__":
    main()
