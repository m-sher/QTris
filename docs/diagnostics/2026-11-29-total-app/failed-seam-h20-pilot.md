# Failed-seam H20 teacher pilot

## Protocol pinned before search

- Source is the eight complete 512-lock games in `public_finish_salvage_long512_08.json`.
  Every empty board with bank at least four starts a prospective seam. Emit its root
  exactly ten locks later when all ten boards were nonempty. Record all triggers,
  including roots with insufficient follow-up. A root is eligible when twenty locks
  are available before the original 512-lock endpoint.
- Queue up to two roots per seed by ascending SHA-256 of `H20-v1:{seed}:{root_lock}`.
  Record every eligible root and the pilot selection, regardless of witnessed score
  or whether the original interval ever clears.
- Both lanes use the same factual recorded draw order as an offline teacher input.
  The free lane allows every legal first lock. The forced lane runs the original
  first keys and from then on may choose any legal continuation. Both lanes forbid
  death and B2B breaks. The starting state includes board, occupied hold, bank and
  combo. Teachers and their future draws stay outside live play.
- Evaluate an empty board exactly twenty locks after the root, allowing any earlier
  empty boards. The thirty-lock credit is the factual ten-lock prefix credit plus
  twenty-lock generated attack and change in payable bank. Both lanes use equal
  endpoint stock, zero. The prospective target is thirty-lock credit of at least 36.
- Run one CPU process. Each lane gets a 700 ms cooperative wall cap and a width-72
  beam. Keep a credit-ranked and a material-ranked share. The beam can hand up to 24
  depth-14 states to the existing six-lock exact PC finisher, with at most 7 ms and
  50,000 nodes per call. Run the beam through lock twenty when no tail witness is
  found and time remains. The factual thirty-lock empty witness, when present, is
  also a common incumbent. Alternate lane order across the fixed pilot panel.
- Independently replay the keys and effects for every released witness. Record
  generated attack, ending bank, net bank, first outcome, and a safe analytical
  score ceiling. Report width pruning and time limits. A bounded failure is
  unresolved when beam state was discarded or exact-tail work remained.

## Result

The census found 49 triggers. One had fewer than twenty locks left. The 48 eligible
roots started with 10, 20, and 30 cells in 18, 20, and 10 cases respectively. One seed
had a single eligible root, so the fixed pilot covered 15 roots. The other 33 eligible
roots appear in the census and have no teacher result.

The factual trajectory ended empty at the exact thirty-lock endpoint on five of the
48 roots. Those whole-window scores were 29, 30, 33, 37, and 39. The fixed pilot sampled
the 30 and 39 outcomes. The 39-credit route was the only target-grade witness in
either teacher lane.

| Lane | Empty witnesses | New empty witnesses | At least 36 credits | Median lane ms | Maximum lane ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free first lock | 6/15 | 4 | 1, factual | 229.3 | 321.4 |
| Forced original first lock | 6/15 | 4 | 1, factual | 220.0 | 313.3 |

Seven roots had at least one empty witness and five had one in both lanes. Four of
the paired differences were zero. The free lane found one extra credit on seed
701979977 at lock 135, moving the thirty-lock score from 28 to 29. The free lane
changed the first physical outcome in three of its six witnesses. Their whole-window
scores were 28, 29, and 29. The four distinct novel empty witnesses in each lane are
counted by root. Across both lanes the five novel roots yielded whole-window
scores between 26 and 29.

All 30 lanes ran twenty beam depths. No lane spent the 700 ms cap. The six-lock
finisher hit its 7 ms limit on 76 free and 96 forced subproblems out of 360 each.
Exact searches established no completion on 275 and 255 subproblems, respectively,
and proved three free and two forced subproblems below their local thresholds.
Those conclusions apply to the particular depth-14 states queried. Width pruning
left every root unresolved as an optimum. No root was proved unable to end empty
or unable to reach 36 credits.

Conservation requires nine to eleven rows from these roots. A mature preserving
clear can add one bank credit and use at most seven base attack before combo
scaling. Allowing one maximum-base clear per required row, all in a contiguous
combo continuing the input counter, gives safe tail-credit ceilings from 118
to 163. These bounds are too loose to distinguish the target. The best witnessed
scores are lower bounds. Free minus forced is a difference between equally
budgeted searches. It does not bound the value of changing the first lock.

Each of the twelve lane witnesses passed the independent landing, scoring,
death, and hold checks. A second replay applied real keys in
`PyTetrisEnv` from the factual seed through the teacher suffix and reproduced
every board and effect. The CPU worker did not load TensorFlow or invoke MCTS.

There is no novel target-grade witness from this search. The two seed-470066858
roots where only one lane found an empty endpoint illustrate how often the beam
outcome depends on first-layer allocation. The pilot supplies no training label
for a first-lock change that achieves the target and leaves the attainable ceiling
open.

## Reproduction

```bash
P=docs/diagnostics/2026-11-29-total-app
taskset -c 2 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python "$P/pc_patterns/failed_seam_h20_pilot.py" \
  "$P/public_finish_salvage_long512_08.json" \
  build/pc10-research/column_pc_wild.so "$P/failed_seam_h20_pilot01.json"
```

The result file contains source and library hashes, the full root census, both
lanes, lane and tail limit counts, and all independently checked keys.
`--census-only` skips search and `--verify-report` reruns the production key checks
on an existing report. Timing is exploratory because another task occupied the
GPU and used CPU time during this pilot.
