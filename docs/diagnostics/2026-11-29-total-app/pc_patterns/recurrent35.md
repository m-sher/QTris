# Five-bag recurrence on nonempty surfaces

Across four frozen, reset-reachable geometries, 25 of 32 independent
bag orders supported a 35-lock route back to the same stock, hold and
combo under an offline teacher. None returned to the same board or
reached 42 credits. The best scored 35. The shortage was already
present without demanding the exact board return. Only five of the
25 witnesses earned any combo uplift, and each earned one.

## Required payoff

A stock-neutral 35-lock run removes 14 rows. Closing the held piece
and drawing five complete bags forces five of each piece to be placed.
With a mature unbroken bank, a non-PC clear contributes at most two
credits per row before combo scaling. A full T-spin adds two to that
allowance. The optimistic base is therefore `14 × 2 + 5 × 2 = 38`.
A 1.2 APP cycle earns 42 credits, requiring at least four additional
credits from actual combo scaling. Multiline non-T clears or Ts that
miss a full spin increase the deficit. The same board, hold, bag
phase and combo give a repeatable physical seam if a path exists.
The mature bank may grow without changing the recurrent base rules.

The earlier [five-lock study](retro-surface-returns.md) found 26
identity or reflection returns in 2,584 tested fallback roots. It
measured a smaller material window and did not close the bag phase.
The [edge-well audit](side-well-retrospective.md) gives the same
steady-state credit bound from the realized clear mix.

## Discovery and independent test

The [cohort](recurrent35_cohort01.json) pins eight original surfaces
from verified [closed2649 development](../public_finish_retile_closed2649_dev08.json),
one per game. The initial state has at least 20 cells, payable bank,
occupied hold, combo −1, and no raw pieces consumed from the next
bag. Each is an ordinary MCTS decision. Within each source, the
largest eligible board wins, breaking ties by a fixed hash. This
selection uses no following score or piece order.

Discovery searches each source's actual order and two new legal
orders, with two 128-wide scalar beams. One favors stock-adjusted
credit and one increases the value of combo and late board proximity.
Search keeps exact legal preserving moves and forbids empty boards.
The final wide state must recover stock, hold and combo. The relaxed
endpoint permits a different shape with bounded height and holes.
At depth 30, the native endpoint solver attempts exact returns from
up to 16 compatible beam prefixes. A target with at least 20 cells
cannot be rebuilt in the last five decisions after a PC during that
suffix. The narrower search imposes the exact starting board, hold
and combo.

A second discovery pass reserves feasible late material and closing
hold and weights explicitly paid combo during beam ranking. It is
reported alongside the first. Using only these discovery paths, the
freeze picks the best natural origin and up to three high-credit
derived endpoints from different source-game origins. Each derived
surface charges its full 35-lock setup, with no credit for unpaid
material additions. The held-out test generates eight new full-bag
orders per frozen surface after that selection.

| Measured arm | Motif and tape trials | Same-stock, held-piece and combo returns | Exact same-board returns | Best relaxed credit | Native last-five calls exhausted / deadline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original discovery | 24 | 14 | 0 | 35 | 1,861 / 0 |
| Closing-aware discovery, same tapes | 24 | 15 | 0 | 35 | 1,660 / 0 |
| Independent frozen test | 32 | 25 | 0 | 35 | 2,983 / 3 |

The searches enumerated roughly 30.4 million native action effects.
The calls that exhausted prove the result for their individual
five-lock prefix and counter conditions. The 35-lock beam prunes
other prefixes, and the final test excludes positive-combo seams and
other undiscovered geometries. These are witnessed lower bounds and
limited negative search results, not an upper bound on the game.

## Reachability and refill

The original surfaces have recorded from-reset controller keys.
Every derived surface reached its frozen boundary using the real
prefix followed by the full discovery setup. Every route reported
as reachable was replayed through the game core from empty reset,
with independent key, hold, board, scorer and preview checks.
For new orders, the verifier splices lawful whole bags at the
bag boundary while retaining the executed prefix. This establishes
physical reachability on the staged legal stream. The setup and
cycle search knew its supplied order. It establishes no public
policy able to choose those branches from five previews.

| Frozen surface | Cells | Arming from reset, locks | Generated + payable at armed seam | Included derived setup | Independent relaxed returns | Best relaxed credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1928213415 at lock 105, original | 26 | 104 | 99 + 27 | 0 locks | 7 / 8 | 35 |
| 1928213415 at lock 105, derived | 26 | 139 | 124 + 37 | 35 locks, 35 credits | 6 / 8 | 34 |
| 404752516 at lock 63, derived | 28 | 97 | 68 + 20 | 35 locks, 35 credits | 5 / 8 | 33 |
| 465936900 at lock 77, derived | 24 | 111 | 87 + 28 | 35 locks, 34 credits | 7 / 8 | 31 |

The 25 successful relaxed branches finish with exactly the material
they started with after all costs. No branch can claim a rate above
1.0 by temporarily spending starting stock. Across the two discovery
passes and held-out test, reset-and-witness playback checked 7,387
locks. Four separate held-out arming checks covered another 451 locks.

In the corresponding archived controllers, 517 ordinary-fallback
windows begin on a full bag boundary and have 35 played locks available.
334 stay nonempty throughout. Seven recover equal stock, hold and combo,
including one whose initial combo is nonnegative. None returns to the
same board or earns 42 credits. The highest relaxed credit is 37.
This archival count includes development, replication and the separate
closed2649 long512 panel. It does not select or modify any frozen
motif. [Archival census](recurrent35_archived01.json)

## Geometry that could close the missing payoff

An explicit target for a different generator is three difficult
singles, then a full T-spin single and double in consecutive locks.
With a mature bank the five clears pay 20 credits on six rows.
The last single and double contribute one and three combo credits.
The burst needs at least 40 cells before the first lock and has to
consume two distinct Ts. A 35-lock cycle must pay for the remaining
eight rows and recover the surface after spending that stock. At the
optimistic base rate, those rows need 22 credits, using the three
remaining full T-spins and avoiding the multiline non-T deficits.
This is a scored material specification. The current runs supply no
physical witness for that burst or the required recurring surface.

## Reproduction

[Runner](recurrent35.py) · [Natural cohort](recurrent35_cohort01.json) ·
[Original discovery](recurrent35_discovery01.json) ·
[Closing-aware discovery](recurrent35_discovery_closing01.json) ·
[Frozen surfaces](recurrent35_frozen01.json) · [Independent results](recurrent35_test01.json)

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
S="$D/public_finish_retile_closed2649_dev08.json"
B=build/pc10-research/surface_endpoint.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gcc -O3 -std=c99 -fPIC -shared -fopenmp "$P/surface_return_five.c" \
  tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B"
uv run --no-sync python "$P/recurrent35.py" pin "$S" \
  "$D/public_finish_retile_closed2649_pooled16_verified.json" /tmp/surface-cohort.json
uv run --no-sync python "$P/recurrent35.py" mine "$S" /tmp/surface-cohort.json \
  "$B" /tmp/surface-mine.json
uv run --no-sync python "$P/recurrent35.py" mine "$S" /tmp/surface-cohort.json \
  "$B" /tmp/surface-closing.json --closing
uv run --no-sync python "$P/recurrent35.py" freeze /tmp/surface-mine.json \
  /tmp/surface-frozen.json --also /tmp/surface-closing.json
uv run --no-sync python "$P/recurrent35.py" test "$S" /tmp/surface-frozen.json \
  "$B" /tmp/surface-test.json --closing
uv run --no-sync python "$P/recurrent35.py" archive "$S" /tmp/surface-archived.json \
  --also "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_retile_closed2649_long512_08.json"
```
