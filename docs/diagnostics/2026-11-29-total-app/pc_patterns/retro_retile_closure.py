"""Close all one-lock transitions between independently compiled PC10 layouts."""

from argparse import ArgumentParser
from gzip import compress, decompress
from hashlib import sha256
import json
from pathlib import Path

from retro_close import audit_edges, load_overlay, scan
from retro_merge import MergedBook
from retro_reentry import load_rollout
from retro_transforms import load_transforms


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(book, closure, overlay):
    state = MergedBook(json.loads(book.read_bytes()))
    load_overlay(state, closure, digest(book))
    load_transforms(state, overlay, digest(book), digest(closure))
    return state


def write(state, base, additions, rows, out):
    artifact = json.loads(decompress(base.read_bytes()))
    artifact["preclosure_sha256"] = digest(base)
    artifact["closure_scan"] = rows
    artifact["additional_closure_edges"] = len(additions)
    artifact["edges"].extend(additions)
    with out.open("xb") as f:
        f.write(compress(json.dumps(artifact, separators=(",", ":")).encode(), mtime=0))
    print(out, len(state.nodes), len(additions), digest(out), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("book", "closure", "full", "prefix", "full_output", "prefix_output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.full_output.exists() or args.prefix_output.exists():
        p.error("Choose fresh outputs.")
    full = load(args.book, args.closure, args.full)
    added, rows = scan(full, load_rollout(), 0, 51491, 8)
    if audit_edges(full, added, 51491, len(added)) != len(added):
        raise ValueError("Incomplete independent edge audit")
    write(full, args.full, added, rows, args.full_output)
    prefix = load(args.book, args.closure, args.prefix)
    ids = {node: i for i, node in enumerate(prefix.nodes)}
    mapping = [ids.get(n) for n in full.nodes]
    new = {}
    for (src, piece, hold), outcomes in full.edges.items():
        s = mapping[src]
        if s is None:
            continue
        old = dict(prefix.edges.get((s, piece, hold), ()))
        for (dst, lines, base), keys in outcomes:
            d = mapping[dst]
            if d is not None and (d, lines, base) not in old:
                new[s, piece, hold, d, lines, base] = keys
    for src, piece, hold, dst, lines, base, keys in added:
        s, d = mapping[src], mapping[dst]
        if s is not None and d is not None:
            new[s, piece, hold, d, lines, base] = keys
    subset = [(*key, keys) for key, keys in sorted(new.items())]
    if audit_edges(prefix, subset, 51492, len(subset)) != len(subset):
        raise ValueError("Subset audit failed")
    write(
        prefix,
        args.prefix,
        subset,
        dict(induced_from=digest(args.full_output)),
        args.prefix_output,
    )
    for overlay in (args.full_output, args.prefix_output):
        checked = load(args.book, args.closure, overlay)
        print(
            "roundtrip",
            overlay.name,
            len(checked.nodes),
            sum(map(len, checked.edges.values())),
            flush=True,
        )


if __name__ == "__main__":
    main()
