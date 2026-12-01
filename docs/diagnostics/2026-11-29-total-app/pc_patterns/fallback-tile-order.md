# Reorder six fallback placements with the same ending board

Across 24 frozen games, reordering the six recorded tetromino
footprints added **14 credits** in stitched gameplay. Allowing a new
partition of the same occupied cells added **20 credits**. The latter
raises pooled APP from 1.08231 to 1.08510 over 7,168 locks. Both
methods used archived endpoints to select their routes. Repartition
closes 20 of the 844 credits needed to reach 1.2 on this cohort.
[Order-only search](fallback_tile_order01.json),
[repartition search](fallback_tile_repartition01.json).

## What the search holds fixed

The two eight-seed 192-lock panels and the eight-seed 512-lock panel
contain 4,043 eligible overlapping windows at stride one. The first
lock of each six-lock window is ordinary MCTS on a nonempty board
with mature B2B and occupied hold. The solver skips 114 windows with
zero cleared rows. Six placements with the same terminal stock must
clear the same number of rows, so these windows have no possible
score improvement under the stated endpoint. Later locks may include
book or finisher moves.

Row identities track the 24 newly occupied cells across line deletes.
Order-only search preserves the six typed footprints in those row
coordinates. Repartition searches all native placement sequences
within the same 24-cell union. Both use the six public raw pieces,
preserve B2B, and require the same final board and held piece. Terminal
bank and combo must be at least as high as recorded. Repartition is
restricted to the observed occupancy union and cannot measure the
headroom of unrestricted search over all routes to the endpoint.
The six-piece supply is public. The choice of endpoint depends on the
archived actions over the next six locks and gives an offline result.
[Runner](fallback_tile_order.py).

## Verified full-game effects

| Cohort | Locks | Factual generated + bank | Order-only generated + bank | Repartition generated + bank |
| --- | ---: | ---: | ---: | ---: |
| Development 8 | 1,536 | 1,297 + 396 | 1,299 + 397 (+3) | 1,299 + 397 (+3) |
| Replication 8 | 1,536 | 1,242 + 404 | 1,246 + 404 (+4) | 1,246 + 404 (+4) |
| Long 8 | 4,096 | 3,355 + 1,064 | 3,360 + 1,066 (+7) | 3,364 + 1,068 (+13) |
| Pooled 24 | 7,168 | 5,894 + 1,864 | 5,905 + 1,867 (+14) | 5,909 + 1,869 (+20) |

Order-only found 32 positive windows and 14 disjoint replacements.
Repartition retained the 32 gains and added two windows, yielding
34 positive windows and 16 disjoint replacements. The weighted
schedule sums local gains of 14 and 19. Stitched replay starts from
reset, executes each selected replacement and retains the other real
keys. It reproduces the physical board and public queue after each
replacement and on every subsequent factual lock. It independently
checked all 14,336 played locks across the two treatments. Every game
survived its scheduled horizon with zero B2B breaks.
[Order-only replay](fallback_tile_order01_verified.json),
[repartition replay](fallback_tile_repartition01_verified.json).

On seed 937950368 at lock 175, repartition replaces a three-row clear
with a one-row clear and a two-row clear, earning four more credits at
the same endpoint. On seed 1992980595 at lock 104, the two factual
rows become consecutive singles. They add one bank credit and carry
combo 1 into the same subsequent two-row clear at lock 110, where the
unchanged factual keys earn one additional realized attack. This
accounts for the stitched gain of 20 versus the 19 local credits.
Both new search witnesses reproduced with the same keys and scores.
The order-only search and both replay receipts reproduced byte for byte.
Repartition visited 2,684,761 search states versus 61,793 for order-only.

The strongest stitched game reached 1.203125 APP. The existing
offline individual record is 1.46, so the study was kept in diagnostics.
[Existing offline result](../../../../SURVIVAL_FIRST.md#learning-perfect-clear-setups).

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/fallback_tile_order.py" "$B/tile-order-recheck.json" \
  "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json
uv run --no-sync python "$P/fallback_tile_order.py" "$B/tile-repartition-recheck.json" \
  "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json --repartition
uv run --no-sync python "$P/verify_tile_order.py" "$D" \
  "$P/fallback_tile_order01.json" "$B/tile-order-verify-recheck.json"
uv run --no-sync python "$P/verify_tile_order.py" "$D" \
  "$P/fallback_tile_repartition01.json" "$B/tile-repartition-verify-recheck.json"
```
