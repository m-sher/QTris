# Repeated decisions under the selected checkpoint

The same selected checkpoint made different placements at 35 of 857
shared mature fallback observations on 16 reset seeds. The comparisons
use the original closed2649 records and the default arms of the
discount, first-play urgency and PUCT studies. Their respective default
parameters are 0.97, 0.4 and 1.5. Independent key replay verified 12,246
locks across all 64 games. Three arms completed all 16 games. The PUCT
default arm died at lock 150 on seed 1975973.
[Source receipt](repeated_parent_moves01.json)

A match requires the same seed and lock, all 40 board rows, the same
mature B2B bank and combo, and the same active piece, hold and five
previews. Each compared action was ordinary MCTS with positive completed
work. Of the 857 observed states, 384 were shared by two runs, 348 by
three runs, and 125 by four. There are 72 unequal-work action pairs
at 34 roots on 15 seeds. Four other action pairs placed differently
with equal reported work.

## Subsequent credit

Credit over the next 32 locks includes generated attack and net payable
B2B. The material-adjusted comparison gives 0.3 credits per net occupied
cell. Positive differences favor the run that completed more simulations
at the matched root. Intervals use 50,000 fixed-seed bootstrap samples
of the reset seeds. The seed-weighted row first averages comparisons
within roots and then roots within each seed.

| Weight per observation | Raw credit difference and 95% interval | Material-adjusted difference and 95% interval |
| --- | ---: | ---: |
| Pair | −0.458 [−3.111, +1.699] | +0.250 [−1.413, +1.691] |
| Root | −0.382 [−2.191, +1.259] | −0.082 [−1.289, +0.895] |
| Seed | −0.731 [−3.322, +1.604] | −0.631 [−2.119, +0.637] |

Higher-work runs had more raw credit in 26 comparisons, less in 30,
and the same credit in 16. All 72 had surviving trajectories over the
comparison window. Twenty-four pairs later matched board, post-lock
pieces and combo while alive with a payable bank. Thirteen rejoined
within 32 locks. The check permits different bank levels.

Two roots reproduced both alternatives in two runs each. At seed
465936900, lock 120, the 160- and 176-simulation choices each earned
34 credits with 14 cells left. The 192- and 208-simulation choices
each earned 18 with 84 cells left. The material adjustment changes
the difference from −16 to +5. At seed 1988729525, lock 37, the
176- and 224-simulation routes each earned 30 credits and left
22 cells. [Per-seed effects](repeated_parent_moves_stats01.json)

The comparison conditions on shared origins and different executed
moves. The controller's completed work depends on the timed rounds
and the search path. The original planner capture and later default
runs were timed in different sessions. Their archived root state does
not pin worker timing, the full recent history, or future decisions.
Of the 72 unequal-work comparisons, 58 had identical archived physical
prefixes and 71 matched reconstructed recent bag-draw and score
features. The H32 scores reflect each observed continuation after its
first action. These records do not identify the effect of granting a
different simulation budget or forcing a different first action.

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$D/repeated_parent_moves.py" \
  "$B/repeated_parent_moves_rerun.json" \
  --statistics "$B/repeated_parent_moves_stats_rerun.json"
```
