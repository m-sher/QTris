"""Record public perfect-clear opportunities and execute their full key plans."""

import argparse
from collections import Counter
import json
from pathlib import Path

from branches import Rollouts, reset
from TetrisEnv.CPublicPC import CPublicPC


def run(player, seeds, steps, limit, intervene):
    worlds = [reset(s, steps) for s in seeds]
    solver = CPublicPC()
    remaining = [[] for _ in worlds]
    counts = Counter()
    opportunities = []
    labels = []
    for lock in range(steps):
        live = [i for i, w in enumerate(worlds) if not w.died]
        if not live:
            break
        acts = []
        for i in live:
            w = worlds[i]
            if remaining[i]:
                acts.append(remaining[i].pop(0))
                continue
            res = solver.solve(w.board, w.pieces, w.bank, w.combo, max_nodes=limit)
            counts["queries"] += 1
            counts["nodes"] += res.nodes
            counts["incomplete"] += not res.complete
            if not res.found:
                acts.append(None)
                continue
            counts["witnesses"] += 1
            moves = res.moves.tolist()
            records = dict(
                seed=seeds[i],
                lock=lock,
                bank=w.bank,
                combo=w.combo,
                cells=sum(int(v).bit_count() for v in w.board),
                board=w.board.tolist(),
                pieces=w.pieces.tolist(),
                path=moves,
                effects=res.effects.tolist(),
            )
            opportunities.append(records)
            if intervene:
                remaining[i] = moves[1:]
                acts.append(moves[0])
            else:
                acts.append(None)
        current = [worlds[i] for i in live]
        batch, selected = player.decide(current, acts)
        for i, w, move, a in zip(live, current, acts, selected):
            if move is not None:
                labels.append(
                    dict(
                        seed=seeds[i],
                        lock=lock,
                        board=w.board.tolist(),
                        pieces=w.pieces.tolist(),
                        bank=w.bank,
                        combo=w.combo,
                        move=move,
                    )
                )
            w.play(batch, a)
            if move is not None and not remaining[i]:
                if w.board.any() or w.died:
                    raise RuntimeError("Exact PC failed in rollout")
                counts["completed_plans"] += 1
    return dict(
        counts=dict(counts),
        episodes=[w.summary() for w in worlds],
        opportunities=opportunities,
        supervision=labels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", default="checkpoints/1v1_placement_az/ckpt-1325")
    p.add_argument("--seed", type=int, default=32000)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--max-nodes", type=int, default=8000)
    args = p.parse_args()
    model = Rollouts(args.checkpoint)
    seeds = list(range(args.seed, args.seed + args.games))
    results = {}
    for name, use in [("ordinary", False), ("pc", True)]:
        results[name] = run(model, seeds, args.steps, args.max_nodes, use)
        args.output.write_text(json.dumps(results))
        print(name, results[name]["counts"], results[name]["episodes"], flush=True)
