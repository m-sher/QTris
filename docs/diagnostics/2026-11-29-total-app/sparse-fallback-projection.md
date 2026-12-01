# Sparse policy projection on ordinary fallback calls

The alternate projection gained 57 credits across eight matched 192-lock
games, from 1.02669 to 1.06380 total APP. It won six of eight pairs. The
paired seed interval for the gain is [−0.00456, +0.08073] APP.
The independent 512-lock replication gained 13 credits, from 1.08081 to
1.08398 APP, with four wins and four losses. The interval was
[−0.01978, +0.02686] APP. The 192-lock increase did not replicate at
comparable magnitude.

## Choosing the event

The [96-lock rerun](hybrid-recovery-forks-h96.md) sampled four lawful
piece streams at each of six first physical disagreements. Both initial
actions in every fork preserved B2B and made a nonclear, with equal
immediate attack, bank and material. The original projections were
already known to disagree at those six roots. Their observed return gains
measure a conditional effect and give no estimate of how often a new
ordinary decision will benefit before either projection is tried.
The stock adjustment values ending material at three credits per row.
The earlier [whole-game projection panel](fork_projection_fresh512_08_verified.json)
lost 39 credits across eight 512-lock games when every search job used
the alternate weights.

| Seed, lock | Previous decision | Height | Occupied cells | Bank | Raw gain over four tails | Stock-adjusted gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1551507708, 25 | Warm book | 3 | 16 | 4 | +42 | +27 |
| 40627515, 29 | Book salvage | 2 | 12 | 5 | −4 | −1 |
| 684084007, 79 | Ordinary MCTS | 2 | 12 | 21 | +29 | +17 |
| 1912957612, 60 | Ordinary MCTS | 3 | 16 | 14 | −2 | +10 |
| 2079749076, 32 | Ordinary MCTS | 2 | 4 | 5 | −1 | +5 |
| 892722732, 96 | Book salvage | 2 | 10 | 27 | +2 | +5 |

The three post-book origins gained +31 stock-adjusted credits across 12
tails. The three ordinary origins gained +32 across 12. The six boards
had at most one column hole. The projection's initial placement raised
maximum height compared with the selected move at four roots, lowered
it at one and tied at one. Neither previous planner source nor a
simple low-height criterion separates the gains in this sample.

The live test freezes a rule before gameplay. A fallback call becomes
eligible when the book and its repair or salvage, the finisher, and
visible rescue have abstained, the public bottom 24 rows contain a
block, hold is occupied, the bank is at least four, and pending garbage
is zero. Eligible calls numbered 1, 9,
17 and so on receive a slot. A scheduled call keeps its place when
production readiness or worker admission prevents search. This schedules
one call in each block of eight eligible calls, including a final
partial block. The seed and future tape play no part in the schedule.

On a submitted slot, the sparse arm uses the alternate score projection
for the whole search job. The sham arm writes the selected weights on
the same kind of transition. The worker binds the schedule to that job
and does the assignment serially. Production legal admission, B2B
protection and serialization retain their original deadlines. The arms
rerun the same seeded games from reset, alternate execution order and
keep the same closed2649 planner and original opening table. The new
seeds are disjoint from the projection training and validation seeds.

## 192-lock panel

| Outcome across eight games | Selected sham | Sparse projection |
| --- | ---: | ---: |
| Completed and surviving | 8 | 8 |
| Generated attack | 1,190 | 1,230 |
| Payable terminal bank | 387 | 404 |
| Total APP | 1.02669 | 1.06380 |
| Physical perfect clears | 51 | 68 |
| Completed ten-lock book cycles | 39 | 51 |
| Eligible fallback calls | 951 | 779 |
| Scheduled and submitted slots | 122 | 100 |
| Slots returning a played prior or MCTS move | 120 | 99 |
| Overall p95 through serialization | 82.61 ms | 82.53 ms |
| Worst decision through serialization | 98.02 ms | 94.23 ms |

All games had zero deaths, B2B breaks and deadline misses. Across the
eight seed pairs, credit deltas in run order were +11, +2, +5, +12, −2,
+12, +30 and −13. Every pair first diverged at a scheduled slot with the
same pre-move board, hold, raw cursor, bank and combo, and both arms
returned an MCTS choice before the deadline. Both choices were nonclears
with the same immediate attack and bank in all eight pairs. Six pairs
completed the same number of simulations at their first divergence. Two
later returns to the same before-state also diverged at slots. Fewer ordinary
fallback calls in the sparse arm arose after the trajectories diverged.
The paired effect uses all assigned games and all their locks.

## Disjoint 512-lock panel

| Outcome across eight games | Selected sham | Sparse projection |
| --- | ---: | ---: |
| Completed and surviving | 8 | 8 |
| Generated attack | 3,346 | 3,344 |
| Payable terminal bank | 1,081 | 1,096 |
| Total APP | 1.08081 | 1.08398 |
| Physical perfect clears | 143 | 144 |
| Completed ten-lock book cycles | 106 | 106 |
| Eligible fallback calls | 2,555 | 2,543 |
| Scheduled and submitted slots | 324 | 321 |
| Slots returning a played prior or MCTS move | 323 | 320 |
| Overall p95 through serialization | 82.57 ms | 82.59 ms |
| Worst decision through serialization | 94.21 ms | 94.25 ms |

All games had zero deaths, B2B breaks and deadline misses. Credit deltas
in seed order were +6, −24, −9, +31, +19, −8, −14 and +12. The net gain
came from payable terminal bank, with generated attack down by two.
Two first physical disagreements occurred where both arms returned an
on-time move on the same scheduled slot, and one more occurred at a
later rejoin. Six pairs first diverged outside a common scheduled call.
One divergence preceded the first scheduled call,
and four of the five later ones had different completed simulation
counts. The other reached different repair and fallback decisions at
the same before-state. The six pairs leave less evidence for attributing
individual first moves to the projection than the 192-lock panel.

## Reproduction

[Runner](sparse_projection_games.py) · [Slot verifier](verify_sparse_projection.py)

- [192-lock games](sparse_projection_192_08.json) · [Slot audit](sparse_projection_192_08_slots01.json) · [Independent key and score audit](sparse_projection_192_08_verified.json)
- [512-lock games](sparse_projection_512_08.json) · [Slot audit](sparse_projection_512_08_slots01.json) · [Independent key and score audit](sparse_projection_512_08_verified.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/sparse_projection_games.py" \
  /tmp/qtris-sparse-192.json
taskset -c 0-7 uv run --no-sync python "$D/sparse_projection_games.py" \
  /tmp/qtris-sparse-512.json --offset 8 --cap 512
uv run --no-sync python "$D/verify_sparse_projection.py" \
  "$D/sparse_projection_192_08.json" /tmp/qtris-sparse-192-slots.json
uv run --no-sync python "$D/verify_sparse_projection.py" \
  "$D/sparse_projection_512_08.json" /tmp/qtris-sparse-512-slots.json \
  --offset 8 --reference "$D/sparse_projection_192_08.json"
```

To replay the executed keys with the game and independent board rules,
run the same key verifier used for the other live panels.

```sh
PYTHONPATH="$D/pc_patterns" CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python - \
  "$D/sparse_projection_192_08.json" "$D/sparse_projection_512_08.json" <<'PY'
import json
from pathlib import Path
import sys

from chain_audit import shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core

environment, rules = core(), shapes_and_kicks()
for source in sys.argv[1:]:
    panel = json.loads(Path(source).read_bytes())
    print(source, sum(
        verify_keys(game, environment, rules)
        for arm in ("selected", "sparse") for game in panel[arm]
    ))
PY
```
