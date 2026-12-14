"""Test a fifteen-lock empty return at the moment a mature ten-lock attempt releases."""

import argparse
import json
from pathlib import Path

from failed_seam_h20_pilot import (
    ColumnPC,
    Root,
    comparison,
    digest,
    frontier_module,
    ledger,
    public_roots,
    search,
    shapes_and_kicks,
    verify,
    verify_production,
)


def positions(game, rules):
    trace = game["trajectory"]
    releases = {}
    for attempt in game["book"]["attempts"]:
        if (
            not attempt["mature"]
            or attempt["completed"]
            or not 0 < attempt["locks"] < 10
        ):
            continue
        start = attempt["start_lock"] - 1
        if start + 15 <= len(trace):
            releases[start + attempt["locks"]] = start, attempt
    for offset, board, bank, combo, pieces, mask in public_roots(game, rules):
        if offset not in releases:
            continue
        start, attempt = releases[offset]
        horizon = start + 15 - offset
        original = trace[offset : start + 15]
        raw = tuple(s["pieces_before"][0] for s in original)
        assert (
            any(board) and pieces[1] and raw[:6] == (pieces[0], *pieces[2:])[: len(raw)]
        )
        prefix = ledger(trace[start:offset], attempt["start_bank"])
        assert prefix["credit"] == attempt["net_credit"]
        yield Root(
            game["seed"],
            start,
            offset,
            board,
            bank,
            combo,
            pieces,
            mask,
            prefix,
            original,
            raw,
            horizon,
            18,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rules = shapes_and_kicks()
    roots = [
        r
        for g in json.loads(args.source.read_bytes())["episodes"]
        for r in positions(g, rules)
    ]
    engine = frontier_module.native_modules()[0]()
    finisher = ColumnPC(args.library)
    report = dict(
        source_sha256=digest(args.source),
        library_sha256=digest(args.library),
        eligible=len(roots),
        pilot=[],
    )
    if args.output.exists():
        p.error("Choose a fresh output")
    for i, r in enumerate(roots):
        actual = (
            verify(r, r.original, rules) if not any(r.original[-1]["board"]) else None
        )
        lanes = {}
        for name in ("free", "forced") if i % 2 == 0 else ("forced", "free"):
            lanes[name] = search(r, name == "forced", actual, engine, finisher, rules)
        report["pilot"].append(
            dict(
                **r.metadata(),
                horizon=r.horizon,
                **comparison(r, actual, **lanes),
                **lanes,
            )
        )
        print(
            i + 1,
            len(roots),
            r.seed,
            r.offset,
            [
                v["witness"]["whole_credit"] if v["witness"] else None
                for v in lanes.values()
            ],
            flush=True,
        )
    report["verified"] = verify_production(report, args.source)
    with args.output.open("x") as f:
        json.dump(report, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
