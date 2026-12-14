# Static perfect-clear complements after public fallback moves

A static cover identified near-term returns to an empty board in an
independent hybrid trace cohort. It differentiated too few matched
forks to establish a move-ranking gain. The probe is standalone and
the live controller is unchanged.

## Feature

The input is the afterstate board, its held piece, and the remaining raw
pieces revealed before the move. The probe consumes the active piece
and accounts for a second raw draw when the move uses empty hold. Later
reveals are excluded. It finds the next horizon of up to five known
locks such that the initial cells plus four per lock fill a bottom
rectangle of up to six rows. The current board must fit in that
rectangle. A memoized exact-cover search fills its complement with legal
hold inventories. Each branch covers the first uncovered bit with a
translated rotation, and at most 512 search nodes are visited.
An already empty board is outside the probe's support.

With occupied hold, the first N known raw pieces and hold make a pool
from which any one piece may remain held. With empty hold and a known
spare raw draw, any one member of the first N+1 may remain unplayed.
Without that spare, the pool is the first N draws. This is an inventory
check. The cover ignores the order in which tiles are placed, physical
reachability, scoring and intermediate clears. A positive means the
static complement tiles under those assumptions. A negative rules out
that rectangle with that inventory. A live PC can still clear rows
during the build or use future supply.

## Results

Among the timed matched forks, a known positive and a known negative
opposed each other at three roots. Only one of these roots had equal
first-lock row spend. The inventory-free control separated nine roots
overall and seven with equal stock. At three credits per differential
row, its seed-balanced pair ranking ranged from 50% to 57.5% over the
three horizons before restricting to equal stock. This support is too
small to calibrate a root preference. [Matched fork source](../matched-fallback-forks.md)

The chronological cohort contains 2,918 nonempty afterstates of mature
B2B fallback moves from 10 seeds without a matched fork in the
preceding study. Eight played 512 locks and two played 192. Both
horizons below start on the lock following the afterstate.

| Static result | Afterstates | PC by 6 locks | PC by 12 locks |
| --- | ---: | ---: | ---: |
| Known inventory fits | 79 | 16 (20.3%) | 21 (26.6%) |
| Known inventory fails, unrestricted inventory fits | 461 | 6 (1.3%) | 54 (11.7%) |
| Both inventories fail | 491 | 2 (0.4%) | 49 (10.0%) |
| Known inventory fails, unrestricted search reached its node cap | 5 | 0 | 1 (20.0%) |
| Board or material outside scope | 1,882 | 48 (2.6%) | 216 (11.5%) |

Matching strict-positive to strict-negative states within seed, exact
initial stock, rectangle height and planned locks gave a lift of 18.4
percentage points at six locks (95% seed bootstrap interval 9.4 to 28.1)
and 12.4 at 12 locks (3.8 to 21.2). The lift was 17.7 and 10.0 points
when both boards tiled under unrestricted inventory, and 18.3 and 10.3
when also matching stack height and holes in a separate comparison.
All first observed PCs in these windows came from the existing short
finisher. The longer panel provided 78 of the 79 strict positives.

### Continuation credit

For the next H locks, the raw return discounts each generated attack
plus payable-bank increment by .97 to the power of its zero-based lock
offset. The stock-adjusted return adds the terminal value of 0.3 per
ending cell relative to starting cells, discounted by .97 to the power
H. With equal starting stock and horizon, this adjustment charges
three credits per additional row cleared before terminal discount.
The seed means compare only exact seed, starting stock, rectangle and
horizon strata with both feature outcomes. Each seed has equal weight.

| Following locks | Matched positive / negative | Raw discounted excess (95% interval) | Stock-adjusted excess (95% interval) |
| --- | ---: | ---: | ---: |
| 6 | 79 / 520 | +1.311 (0.652 to 2.067) | +0.200 (−0.204 to 0.605) |
| 12 | 79 / 520 | +0.119 (−0.092 to 0.336) | +0.375 (0.145 to 0.616) |
| 24 | 75 / 503 | +0.715 (−0.039 to 1.515) | +0.670 (0.238 to 1.156) |

Nine seeds contribute 38 overlapping strata at each horizon. At six
locks, positive states clear 0.445 more rows on average within matched
strata. These observational magnitudes map to about +0.00225 and
+0.00402 normalized value for the H12 and H24 stock-adjusted point
estimates at `w_attack=0.006` and `return_scale=1`. They measure
continuation under the hybrid policy. Branching with the probe in the
tree could change that continuation.

## Native batch

`StaticPCBatch(library).probe((boards, draws, known, hold), budget=512)`
returns `(status, nodes)`. Boards are contiguous `uint16[n,40]` row
masks in top-to-bottom order, with column zero in the least
significant bit. Draws are left-aligned `uint8[n,5]` with lengths
`uint8[n]`. Hold is `uint8[n]` with zero for empty. Piece IDs use
QTris's I, J, L, O, S, T, Z order starting at one. Status values
are `1` for a cover, `0` for a negative, `-1` at the node cap
and `-2` outside the board and material support. The optional
`free=True` mode removes inventory constraints. The saved evidence
contains concrete boards and expected statuses and node counts.
For a tree leaf, set the length from the unconsumed root-public
prefix. A sampled hidden draw carries no public support for this probe.

The C and Python implementations agreed on status and node count for
5,836 combinations of positions and inventory modes. The closed-form
inventory matched explicit legal hold transitions on 6,564 small input
cases. The existing cover recurrence agreed on all 1,036 material-compatible
chronological inputs in strict mode.

| Batch size | Python median / p95 | Native prepacked median / p95 | Native prepacked, eligible only |
| --- | ---: | ---: | ---: |
| 1 | 2.1 / 33.3 µs | 10.9 / 15.7 µs | 16.0 / 24.2 µs |
| 16 | 93.3 / 297.4 µs | 15.0 / 27.8 µs | 21.2 / 34.3 µs |
| 128 | 926.0 / 1,238.0 µs | 48.5 / 89.0 µs | 100.3 / 150.4 µs |

Batch-16 median is 0.94 µs per leaf prepacked or 1.83 µs including
packing Python tuples. Batch 128 is 0.38 µs or 1.19 µs per leaf.
The timing includes ctypes and returned array allocation. The
placement table was warm and the per-leaf failure memo was fresh.
No MCTS process or GPU was used for this audit.

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research/public_static_pc.so
cc -std=c99 -O3 -Wall -Wextra -Werror -shared -fPIC \
  "$D/pc_patterns/public_static_pc.c" -o "$B"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  "$D/pc_patterns/static_pc_forks.py" "$D/matched_fallback_forks01.json" \
  "$B" /tmp/qtris-static-pc-forks.json
```

[Evidence and benchmark](static_pc_forks01.json) · [Audit script](static_pc_forks.py) · [Batch binding](public_static_pc_native.py) · [C implementation](public_static_pc.c)
