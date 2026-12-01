# First PUCT divergence under one continuation

Changing only the first move from the PUCT 1.5 choice to the 3.0
choice earned two additional raw credits across 11 matched
32-lock forks. It cleared four more rows and used 40 more board
cells. With stock valued at 0.3 credit per cell, the change lost
ten credits. All 22 forks survived and preserved B2B.

## Matched roots

The runner takes each seed's first physically different lock
from the matched 192-lock PUCT experiment. It requires two ordinary
MCTS choices, a nonempty board, occupied hold, a bank of at least
four, and at least 32 recorded locks left on each source arm.
Eleven seeds qualified. The other five had two empty book
roots, two immature banks, and one divergence on prior and exact
fallback actions. The runner keeps every eligibility decision in
the receipt. [Original PUCT experiment](search-prior-weight.md)

Both arms restore the same public prefix and follow the same
lawful remainder of the original seed stream. The first placement
uses the existing public admission wrapper. All 22 returned key
sequences matched their archived keys exactly. Both arms then use
the selected closed2649 live player with PUCT 1.5 and the same
attention checkpoint, survival guard, 256 simulations,
16 leaves per round, and 100 ms serialized limit. The simulation
retains the original 192-lock controller cap and records a
32-lock endpoint. Planner caches reset for each branch. Arm order
alternates by eligible seed.

## Paired credit and material

The table reports pooled differences from using the PUCT 3.0
first placement. Payable growth is the terminal payable bank
minus the common starting bank. Stock adjustment credits
0.3 per additional ending cell, or three credits per retained
row of material at equal horizon.

| Locks | Generated attack | Payable growth | Total credit | Cleared rows | Ending cells | Stock-adjusted credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | −6 | −4 | −10 | −4 | +40 | +2 |
| 16 | −8 | −5 | −13 | −2 | +20 | −7 |
| 32 | +6 | −4 | +2 | +4 | −40 | −10 |

At 32 locks, the default first moves earned 270 generated plus
96 payable growth. The 3.0 first moves earned 276 plus 92.
The per-root difference was +0.18 raw credits with a
95% paired seed-bootstrap interval of [−4.00, +4.00].
The stock-adjusted difference was −0.91 per root with interval
[−4.09, +1.91]. The 3.0 choice won on five seeds, tied on two and
lost on four. There was one common draw stream per selected root.
The intervals describe these selected divergences and this
timed continuation. No models were fitted to the study seeds.

The independent scalar rules and game core replayed 1,784 locks,
including both copies of each restored prefix and all 704 fork
locks. Peak serialized decision time was 85.02 ms. There were
zero deadline misses, deaths or breaks in either arm. The
seed 1975973 fork begins at lock 29 and ends at lock 60 in both
arms. Its +3 raw-credit result leaves the lock-150 forced loss
outside this intervention's horizon.

[Runner](paired_puct_first_move.py) · [Receipt and key traces](paired_puct_first_move01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research/puct-first-pinned-guard
mkdir -p "$B"
git archive a98db4d "$P/visible_survival.c" \
  tetrisenv/TetrisEnv/{b2b_search.c,pathfinder.c,lock_paths.h,residuals.h} | tar -x -C "$B"
gcc -std=c99 -O3 -shared -fPIC -fopenmp "$B/$P/visible_survival.c" \
  "$B/tetrisenv/TetrisEnv/pathfinder.c" -lm -o "$B/visible_survival.so"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  taskset -c 0-7 uv run --no-sync python "$D/paired_puct_first_move.py" \
  "$D/paired_search_puct16.json" /tmp/qtris-puct-first-move.json \
  --guard-library "$B/visible_survival.so" \
  --guard-sha256 1fe4847b5d08e3779dfd5715289382cbee905cd4069ad6164b5f4332b56f10e6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$D/paired_puct_first_move.py" \
  "$D/paired_search_puct16.json" "$D/paired_puct_first_move01.json" --verify
```
