# Matched public fallback forks

Archived public keyplay did not produce a reliable fallback move ranker.
Independent scalar replay verified 68,608 locks in 344 episodes from 44
reports, including 258 episodes with an enforced 100 ms cutoff and timely
serialized keys. At most 159 timely nonempty fallback roots exposed two
distinct physical first outcomes. Every such fork compared different
recorded controller variants. There was no same-variant intervention.

## Results

Accuracy is the seed-balanced share of decisive pairs ordered correctly.
A tied prediction receives half credit. The primary target is generated
attack plus the payable bank change, less three credits per cleared row,
over the indicated number of locks including the fork action.

| Horizon | Timely fork roots | Seeds | Distinct path pairs | Edge features | Edge and board | Variant identity | Variant, edge and board | Edge and board, unseen variants |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 159 | 30 | 243 | 51.2% | 43.7% | 40.4% | 40.5% | 50.0% |
| 16 | 158 | 30 | 302 | 45.3% | 46.8% | 61.2% | 61.5% | 46.7% |
| 32 | 154 | 29 | 373 | 51.1% | 41.7% | 46.7% | 49.2% | 44.0% |

The 16-lock variant-only interval is 51.0–71.4%. Among 124 roots where
the first actions clear equal rows and both paths use fallback throughout
the horizon, variant-only accuracy is 64.9% and adding geometry and edge
features reaches 65.0%. On raw credit, variant identity alone reaches
64.5% at 32 locks, while the edge-and-board model reaches 45.1%.
At a two-credit row charge the edge-and-board model scores 45.7%,
46.0% and 43.0%. These results tie much of the apparent label signal to
the path's controller, including where later book actions are absent.

Fewer holes scores 56.7% at eight locks, with a 46.3–67.6% seed
bootstrap interval. It then scores 45.4% and 41.6%. At eight locks the
same rule scores 48.4% in timely MCTS-only comparisons and 39.4% in
comparisons without an enforced cutoff. T-slot readiness scores
49.5–50.7% and differs on only 20–22 timely roots per horizon.
One-lock geometric PC availability distinguishes one root. First-lock
stock differs on only 22–23 roots. Board models trained on hybrid forks
score 41.6%, 55.5% and 50.5% on seed-disjoint MCTS-only forks.
Training on MCTS-only forks and testing on hybrid forks gives 53.1%,
50.2% and 48.1%. Only one path pair at 32 locks has a nonzero credit
difference before first rejoining the exact public state. There are none
at eight or 16 locks.

## Methods

Every comparison fixes the reset seed, raw draw cursor, board, hold,
B2B, combo and known public supply. Both first actions are real
fallback placements. Two key sequences with identical physical first
outcomes do not form a fork. Deduplication collapses identical outcome
paths at each horizon, sharing their controller provenance. The pooled
weight gives each seed equal weight, each root within a seed equal
weight and each physical action pairing within a root equal weight.
A horizon uses only observed locks from uncensored B2B-preserving
survivors. The row charge accounts for ending material. When both
branches start at the same board and make the same number of locks,
one extra row cleared leaves ten fewer occupied cells.

The edge model uses immediate generated-plus-payable credit, cleared
rows, payable change, combo and T in hold. Board features add stack
height, holes and cover, bumpiness, columns, wells, row density, T-slot
geometry and short PC geometry. Stock is a separate rule because it
duplicates immediate rows within a root. T-slot and PC features are
geometric proxies. They use the remaining pieces already revealed
before the fork action and do not inspect newly revealed pieces.
Five seed-disjoint folds fit weighted ridge on pair differences. The
unseen-variant model further excludes training pairs sharing any
recorded variant with each evaluated pair. Family transfer trains only
on the opposite family, with the evaluated seed excluded. The JSON
contains physical-path references, fold assignments, per-model results,
source hashes, cohort and subgroup checks, and seed bootstrap intervals.

```sh
D=docs/diagnostics/2026-11-29-total-app
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  "$D/matched_fallback_forks.py" /tmp/qtris-forks-reproduced.json \
  --manifest "$D/matched_fallback_forks01.json"
cmp "$D/matched_fallback_forks01.json" /tmp/qtris-forks-reproduced.json
```

[Survey code](matched_fallback_forks.py) · [Evidence and input manifest](matched_fallback_forks01.json)

The strict static PC complement separates three timely forks. An
independent chronological panel measures how often this feature
precedes a live finisher and how much continuation credit it predicts
at equal starting stock. [Static PC afterstate audit](pc_patterns/static-pc-afterstate.md)
