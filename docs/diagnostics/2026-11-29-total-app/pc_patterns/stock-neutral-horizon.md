# Extending the scored suffix of a non-PC 35-lock window

An exact native search and a beam pass found no 42-credit equal-stock
continuation after fixing the first 21–28 observed moves. The proofs
cover the material and supply exclusions and the native searches that
exhausted their placement trees. The native budget left 1,106 unresolved
window starts at a 14-lock suffix. Longer searches used the factual draw
order as an offline advantage. [Census](stock_neutral_horizon01.json),
[beam receipt](bounded_stock_beam01.json).

On the two frozen 192-lock cohorts and the 512-lock cohort, start at
mature B2B with a nonempty board and occupied hold. Keep the recorded
first `35 − h` locks of each eligible window, with no perfect clear in
that prefix. Search the final `h` locks for a preserving route with no
perfect clear, credit of at least 42 across the full window, unchanged
cell count, and free ending hold. Credit includes generated attack and
the change in payable bank. Equal stock permits exactly 14 cleared rows
in 35 placements. The relaxed bound grants physically arbitrary
geometry at each step, including an eligible spin for every scoring T,
and checks both hold choices. A failed bound certifies an inventory
and scoring limit even on the actual tape. [Previous six-lock study](stock-neutral-finish.md).

| Suffix locks | Eligible windows | Rows overspent | Supply or score bound | Native exhausted | Native capped | Witnesses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 2,801 | 3 | 2,774 | 12 | 12 | 0 |
| 8 | 2,840 | 1 | 2,789 | 11 | 39 | 0 |
| 10 | 2,918 | 0 | 2,724 | 37 | 157 | 0 |
| 12 | 3,001 | 0 | 2,434 | 65 | 502 | 0 |
| 14 | 3,091 | 0 | 1,913 | 72 | 1,106 | 0 |

The native allocation is 25,000 path visits per query. The counts are
for overlapping windows, and each horizon changes the fixed-prefix
length and eligible set. An earlier choice outside the fixed prefix,
a perfect clear, or different terminal stock can change these results.

## Public seven-lock subset

Occupied hold consumes one raw piece per lock. The decision sees the
first six raw pieces and determines a seventh when the public bag
remainder after those six is a singleton. Independent reconstruction
checked the missing member against the seventh factual piece at every
qualifying root. Of the 399 windows with a public seventh, one had
already overspent the 14-row budget and 397 failed the relaxed bound.
The one native-admitted case, seed 470066858 with a window starting at
lock 168 and branching at 196, needed 12 more credits and four more
rows. It exhausted after 17 visits. This proves the last seven could
not repair any of those particular histories with a publicly inferable
seventh. The other seven-lock roots and all larger queries use some
hidden actual order. [Public remainder reconstruction](mcts_pc_options.py),
[scored runner](stock_neutral_horizon.py).

## Beam pass on capped roots

For suffixes of 8, 10, 12 and 14 locks, take up to two capped windows per
seed and horizon, ranked by greatest relaxed score headroom with a
stable hash tie-break. The resulting 149 window-horizon cases cover 115
distinct branch decisions. At each depth the search keeps at most 48
physical states, scoring early credit, combo and near-full rows, and
reserving some slots for score, material and hold diversity. It
finishes no witness among the 19, 38, 45 and 47 cases at the four
horizons. Width, restricted sampling and factual-order lookahead limit
this result to the tested beam and roots. The censored native cases
remain unresolved. [Beam runner](bounded_stock_beam.py).

## Independent checks

The rebuilt extended binary matches the census fingerprint. Regenerating
both experiment receipts reproduced the saved files byte for byte. The
six-lock ABI matches the original on all 5,880 saved arm queries,
including status, allowed score and visit count. All 20 lower-threshold
controls matched the legacy binding, including seven verified witnesses
and 13 capped cases. Guarded native outputs at 1, 6, 7, 8, 10, 12 and
14 locks kept sentinels intact in 84 witness, capped and supply-rejected
calls. Independent scalar geometry, scoring, flood-fill survival and
actual gameplay confirmed 232 locks from the positive buffer fixtures.
[Six-lock verifier](verify_stock_neutral_finish.py).

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
gcc -O3 -std=c99 -fPIC -shared -fopenmp "$P/stock_neutral_finish.c" \
  tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/stock_neutral_extended_recheck.so"
uv run --no-sync python "$P/stock_neutral_horizon.py" \
  "$B/stock_neutral_extended_recheck.so" "$B/stock_horizon_recheck.json" \
  "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json
uv run --no-sync python "$P/bounded_stock_beam.py" \
  "$P/stock_neutral_horizon01.json" "$B/stock_beam_recheck.json"
cmp "$P/stock_neutral_horizon01.json" "$B/stock_horizon_recheck.json"
cmp "$P/bounded_stock_beam01.json" "$B/stock_beam_recheck.json"
```
