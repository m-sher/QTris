"""Measure full-size small-burst potential on the same recorded tapes offline."""

from argparse import ArgumentParser
from gzip import compress
from hashlib import sha256
import json
from pathlib import Path
import sys

from chain_audit import payable, shapes_and_kicks
from burst_depth4_public import known_routes
from small_burst_overlay import ATLAS, GOAL, load
from terminal_burst_tapes import build_index, checked, needed_suffix_words, solve
from terminal_tsd_pc2_public import closed2649
from tsd_pc2_flexible_tapes import Flexible
from visible_survival_audit import core, real_replay

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from small_burst_public import BurstDepth4Overlay, SOURCES, cases, cohort


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    source, seeds = cohort()
    trials = list(cases(source))
    rules, env = shapes_and_kicks(), core()
    helper = Flexible({"pc": [], "tsd": [], "builds": []}, rules)
    original = load(ATLAS)
    atlas = dict(
        targets=[GOAL],
        arcs=[
            r
            for r in original["arcs"]
            if tuple(r["lines"]) in (GOAL, GOAL[1:], GOAL[2:])
        ],
    )
    del original
    wanted = needed_suffix_words(
        {len(GOAL)}, ((raw[:10], ctx[2]) for _, _, raw, ctx, _ in trials)
    )
    index, counts = build_index(atlas, wanted, minimum_credit=12)
    base, inputs = closed2649()
    BurstDepth4Overlay().apply(base)
    graph_idx = {node: i for i, node in enumerate(base.nodes)}
    report = dict(
        inputs={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (ATLAS, *SOURCES.values())
        },
        seeds=sorted(seeds),
        wildcard_base=inputs,
        wildcard_nodes=len(base.nodes),
        counts=counts,
        samples=[],
    )
    for game, i, raw, ctx, scope in trials:
        witness = solve(index, helper, raw[:10], ctx[2], minimum_credit=12)
        graph = known_routes(base, graph_idx, 0, raw[:10], ctx[2], ctx[4])
        row = dict(seed=game["seed"], lock=i + 1, scope=scope, witness=witness)
        row["wildcard_known"] = graph[0] if graph else None
        if graph:
            played = real_replay(game, i, graph[1], rules, env)
            assert len(played) == 10 and not any(played[-1]["board"])
            assert not any(e["break_bank"] for e in played)
            assert graph[0] == sum(e["effect"][3] for e in played) + payable(
                played[-1]["effect"][0]
            ) - payable(ctx[3])
        if witness:
            generated, bank = checked(witness, raw[:10], ctx[2], rules)
            branch = real_replay(game, i, witness["keys"], rules, env)
            assert len(branch) == 10 and not any(branch[-1]["board"])
            assert not any(r["break_bank"] for r in branch)
            assert sum(r["effect"][3] for r in branch) == generated
            assert payable(branch[-1]["effect"][0]) - payable(ctx[3]) == bank
            assert branch[-1]["hold"] == witness["end_hold"]
        report["samples"].append(row)
        print(
            row["seed"],
            row["lock"],
            scope,
            witness["value"] if witness else 0,
            flush=True,
        )
    assert "tensorflow" not in sys.modules
    with args.output.open("xb") as f:
        f.write(
            compress(
                json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )


if __name__ == "__main__":
    main()
