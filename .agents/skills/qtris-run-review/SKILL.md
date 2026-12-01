---
name: qtris-run-review
description: Review QTris training status, identify which versions performed best on APP and B2B, and diagnose a claimed plateau using W&B, checkpoint provenance and comparable gameplay measurements.
---

Start from the QTris checkout. Read docs/GOTCHAS.md for scoring, docs/diagnostics/ for fixed evaluations and the dated lab notebook for corrected historical comparisons. The local checkpoint repo, training source repo and remote W&B generation each have independent identities.

- Check the branch, working diff, W&B run ID, state, heartbeat and recorded source SHA. Resolve the local TensorFlow checkpoint prefix, checkpoint Git SHA and objective sidecar. For older snapshots inspect the pointer with git -C checkpoints show and verify that its LFS data object is available. A checkpoint suffix counts saves. The remote trainer may be ahead of the sync.
- Source .env quietly when credentials are needed. From the repo root run the following read-only comparison. Default scope is the placement-era runs since May 2026. The output records actual bounds, reported metric keys and sample counts. Retain the JSON with a dated review.

```bash
set -a
source .env
set +a
uv run --no-sync python .agents/skills/qtris-run-review/scripts/compare.py --window 100
```

- Compare final complete windows for sustained performance. Use per-metric best rolling windows for peak questions and report the other metric in that same window. Identify changes in logger semantics, garbage, opponent pool, move cap, search profile, deaths and evaluation budget. Older combined-player APP and modern learner-only APP require separate labels. Distinguish average bank, maximum bank and consecutive B2B-building clears.
- For current runs report total, productive and surge APP, chain length and learner deaths. Compute reference wins over fresh evaluation generations with their decisive-game denominator. Inspect run.history or scan_history by generation because metrics can be logged on separate W&B rows. A missing field stays unavailable.
- For a hard-trace demo use the exact matched-seed evaluation, separate seeds after reset, and report sample size. For a learning claim use autonomous continuations and pressure survival. Report the historical version pairs and a measured remaining failure in gameplay. Read the September 21 return-horizon report for an example of separating an unvisited setup from a low-return setup.
- After gameplay evaluation, publish the checkpoint Michael selects for the local MCTS demo with `python3 checkpoints/publish_latest.py <checkpoint-directory-or-prefix>` from the QTris checkout. This copies the index, all shards and any objective profile into an immutable snapshot and switches `checkpoints/latest` atomically. Smoke-test the production demo with `--checkpoint checkpoints/latest`. New files and experimental runs do not select a demo checkpoint. Commit the new `latest/` snapshot and manifest in the checkpoint repository when authorized.
