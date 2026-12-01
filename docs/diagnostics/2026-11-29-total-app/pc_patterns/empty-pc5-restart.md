# A five-lock restart at a mature empty board

An eight-millisecond probe of the live short finisher found a preserving
five-lock perfect clear at 10 of 250 mature empty entries. A rule that
compares attempted surplus chose four of 136 entries in the independent
512-lock panel. On shared public continuations those four switches gained
2.31 raw credits and 1.66 stock-adjusted credits over 40 locks on average.
At the observed trigger frequency, the raw gain is about 0.0023 APP if
the isolated effects transfer to continuous play.

## What the probe adds

The live [short finisher](../fallback_finish.py) skips empty boards.
Empty boards can return to empty first at five locks because each piece
adds four cells and each row removes ten. Occupied hold remains occupied,
so every five-lock certificate uses only the six displayed pieces and
the held piece. The existing [entry PC5 gate](../certified_pc5.py)
requires a certified PC5 to beat expected total attempted PC10 credit.
The [interior PC5 study](pc10-early-pc5.md) tested a later switch inside
successful ten-lock attempts. It found zero opportunities that were
unavailable at entry.

This census included every factual empty entry with five locks remaining,
including failed PC10s and fallback starts. It used the original ColumnPC
library with the live finisher's two-credits-per-row minimum, an 8 ms
native deadline, and the same default node cap. An exhaustive search
independently measured the best five-lock credit at every entry.
The development cohorts were the two independently checked 192-lock
panels. The separate 512-lock panel used eight disjoint seeds.

Only mature roots with occupied hold could trigger the new rule. The
five-lock plan had to beat a baseline of one credit per lock and the
expected PC10 surplus over that same baseline. For PC10 the rule
subtracts attempted locks from attempted credit, then divides by the
number of compatible future tapes. Failed branches count for both terms.
The rule values a PC10 that the incumbent would decline at zero surplus.
Selection uses a complete public graph result, the bounded native PC5
certificate, and the current public state.

| Cohort | Eligible empty entries | Mature | Exact PC5, all / mature | Timed PC5, mature | Selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development 8 × 192 | 81 | 62 | 3 / 2 | 2 | 1 |
| Replication 8 × 192 | 67 | 52 | 3 / 2 | 2 | 1 |
| Independent 8 × 512 | 153 | 136 | 6 / 6 | 6 | 4 |

All selected routes earned seven credits and returned empty. At one
selected root the exhaustive search found a nine-credit route.
The original total-credit gate would decline all ten mature
opportunities even with the best exact PC5 credit.
Every mature PC5 candidate had positive exact PC10 target probability
and a recorded PC10 start. None of the six empty MCTS starts supported
a short certificate. Those starts had seven locks left in the
original game, after the ten-lock entry cutoff. One selected PC10 on
the long cohort earned four credits and held 20 cells at lock ten.
The other three returned empty with 10, 12, and 13 credits.

The mature probe timed out three times on the two 192-lock panels and
once on the 512-lock panel in the archived run. Exhaustive search found
no path at those roots. Native certificates at selected roots took under
1 ms. This is isolated solver timing. The live controller still needs its
usual exact admission and serialization budget.

## Paired continuations

Each of the six selected roots used eight new lawful tapes, shared
between arms and conditional on its visible six and current bag mask.
The PC5 arm committed once. The comparison started with the exact
closed2649 target-12 planner. It reproduced the recorded first keys
and physical outcome at every selected root. Thereafter both arms
used the same public PC10 planner, six-lock repair, bounded
nonempty finisher, and scalar preserving fallback. The rollouts use
offline complete PC10 queries, a scalar substitute for neural MCTS,
and omit book salvage. One selected snapshot was taken with 37 locks
left in the original cap. Its synthetic continuations still ran to 40.

All arms reached every endpoint with an unbroken bank. Independent
geometry, scoring and game-core playback agreed on 120 locks of
original certificate replay and all 3,840 fork locks. Stock-adjusted
credit adds 0.3 credit per cell at the endpoint. Every column shows
the paired difference from committing to PC5 at the initial root.

| Locks | 192-lock roots, raw | 192-lock roots, stock-adjusted | 512-lock roots, raw | 512-lock roots, stock-adjusted |
| --- | ---: | ---: | ---: | ---: |
| 5 | +7.00 | +1.00 | +7.00 | +1.00 |
| 10 | −1.44 | +0.44 | −2.97 | +0.50 |
| 20 | +5.06 | +1.88 | +0.41 | +1.44 |
| 40 | +15.94 | +2.81 | +2.31 | +1.66 |

At 40 locks on the independent panel, generated attack rose by 2.88
and payable-bank growth fell by 0.56. The raw-credit percentile interval
is [−1.38, +8.13] and the stock-adjusted interval is [+1.38, +2.00],
resampling only three source seeds. The arms returned empty 0.72 more
times per trial on average. Four triggers in 4,096 factual locks leave
little leverage against the panel's 497-credit gap to 1.2 APP.

## Reproduction

[Runner](empty_pc5_restart.py) · [Results and real keys](empty_pc5_restart01.json) · [Verified 192-lock sources](../public_finish_retile_closed2649_pooled16_verified.json) · [Verified 512-lock source](../public_finish_retile_closed2649_long512_08_verified.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
R=build/pc10/8e0234a8ed2213c6a361e603e3bbf6d1a843466565a1a99165f862dddb278158
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/empty_pc5_restart.py" \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_retile_closed2649_long512_08.json" \
  "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
  "$P/retro_retile_closed2649_01.json.gz" \
  build/pc10-research/retro_bellman_indexed.so "$R/column_pc_repair.so" \
  /tmp/qtris-empty-pc5-restart.json
```
