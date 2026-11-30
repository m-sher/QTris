import argparse
from pathlib import Path
import json
from qtris.survival.preview import PreviewController
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.experiment import run_episode

p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("--seed", type=int, default=32000)
p.add_argument("--count", type=int, default=4)
p.add_argument("--locks", type=int, default=192)
p.add_argument("--depth", type=int, default=5)
p.add_argument("--width", type=int, default=16)
args = p.parse_args()
model = PreviewController(depth=args.depth, width=args.width)
rows = []
for seed in range(args.seed, args.seed + args.count):
    row = run_episode(model, MatchedEnv(seed, PressureLaw(), args.locks), args.locks)
    latency = row.pop("timings")
    row.update(seed=seed, max_ms=max(latency), misses=sum(t > 100 for t in latency))
    rows.append(row)
    print(
        seed,
        row["locks"],
        row["realized_plus_cashable_app"],
        row["own_death"],
        row["reasons"],
        row["combo_uplift"],
        row["max_ms"],
        flush=True,
    )
args.out.write_text(json.dumps(rows, indent=2))
