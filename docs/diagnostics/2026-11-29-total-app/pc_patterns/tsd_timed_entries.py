"""Grade a budgeted target-12 first move on public empty entries against exact continuations."""

from argparse import ArgumentParser
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from terminal_tsd_pc2_public import (
    Book,
    NativePublic,
    P,
    PackedBook,
    ROOT,
    atlas_book,
    board_key,
    closed2649,
)
from terminal_tsd_pc2_public import (
    load_library,
    masks,
    native_library,
    offers,
    records,
    revealed,
    rows,
    variants,
)


def judge(planner, game, i, rem):
    source = game["trajectory"]
    shown = tuple([source[i]["pieces_before"][0], *source[i]["pieces_before"][2:]])
    hand = source[i]["pieces_before"][1]
    bank, combo = source[i - 1]["effect"][:2]
    t0 = perf_counter()
    act, outcome = planner.decide(
        planner.book.roots,
        shown,
        rem,
        hand,
        bank,
        combo,
        12,
        nodes=750000,
        deadline=t0 + 0.082,
    )
    ms = (perf_counter() - t0) * 1000
    mass = wins = 0
    exact = True
    if act is not None:
        assert not act.lines and act.consumed == 1
        for p in offers(rem):
            _, branch = planner.decide(
                act.states,
                (*shown[1:], p),
                revealed(rem, [p]),
                act.held,
                bank,
                -1,
                12,
                nodes=8000000,
                deadline=perf_counter() + 3,
            )
            if branch["stopped"] is not None:
                exact = False
                break
            wins += branch["target_suffixes"]
            mass += branch["total_future_suffixes"]
    return dict(
        ms=ms,
        stop=outcome["stopped"],
        keys=act.keys if act else None,
        board=act.board if act else None,
        hold=act.held if act else None,
        exact=exact if act else None,
        win=wins if exact and act else None,
        total=mass if exact and act else None,
        eligible=bool(outcome.get("target_suffixes", 0)),
        estimated=outcome.get("target_probability"),
    )


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("prefix", "overlay", "source", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose fresh output")
    origin, proof = closed2649()
    ninth = json.loads(gzip.decompress(args.prefix.read_bytes()))
    overlay = json.loads(gzip.decompress(args.overlay.read_bytes()))
    data = json.loads(args.source.read_bytes())
    assert not set(overlay["seeds"]) & set(data["seeds"])
    added = [*atlas_book(ninth)]
    for d, b, a, p, lines, base, keys in overlay["records"]:
        added.extend(
            variants(
                (d, board_key(rows(b))),
                (d + 1, board_key(rows(a))),
                p,
                lines,
                base,
                tuple(keys),
            )
        )
    union = Book([*records(origin), *added])
    native = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    lib = load_library(native)
    report = dict(
        hashes={
            k: sha256(getattr(args, k).read_bytes()).hexdigest()
            for k in ("prefix", "overlay", "source")
        },
        closed=proof,
        native=sha256(native.read_bytes()).hexdigest(),
        rows=[],
    )
    with ExitStack() as stack:
        planners = {
            k: stack.enter_context(NativePublic(lib, PackedBook(b)))
            for k, b in (("closed", origin), ("expanded", union))
        }
        for j, g in enumerate(data["selected"]):
            trace = g["trajectory"]
            for i, (event, rem) in enumerate(zip(trace, masks(trace), strict=True)):
                if not i or not event["pieces_before"][1] or i + 10 > len(trace):
                    continue
                prev = trace[i - 1]
                if prev["effect"][0] < 4 or any(prev["board"]):
                    continue
                order = ("closed", "expanded") if j % 2 == 0 else ("expanded", "closed")
                out = {name: judge(planners[name], g, i, rem) for name in order}
                report["rows"].append(
                    dict(seed=g["seed"], lock=i + 1, order=order, results=out)
                )
                print(
                    g["seed"],
                    i + 1,
                    [(a, v["stop"], v["win"], v["total"]) for a, v in out.items()],
                    flush=True,
                )
                break
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
