# One preserving clear before the six-lock burst

Adding a final preserving single to the setup opened 99 static
classes in the transformed development catalog. All 99 exhausted
under native movement with the original six held fixed. The equal-stock
full-double setup passed the inventory bound on 25,798 classes.
A bounded native search of 2,500 classes found zero routes and
left 388 cases at the node cap.

## Material and score

The test inserts the row or rows deleted by the last setup lock
into the target. Every earlier setup lock must add only occupied
cells inside that lifted geometry. Tiling the gap with the exact
lawful inventory is a necessary condition for this timing of the
clear. A full double also reserves a T footprint touching both
deleted rows with three required occupied corners after placement.
Native search supplies the exact rotation, kick, line count, bank
transition and settled target.

The native search also recovered two known positive controls from
seed 1975973. After two protected no-clear locks it reproduced a
difficult single at lock 27 and a full double at lock 35. Independent
scalar and game-core replay checked 62 locks of those reset prefixes
and three-lock transitions.

For the single we allowed up to 14 setup locks. The rooted board
must have a different cell-count residue modulo four from the
arm board because one row removes ten cells. For the full double
we constrained the mature root and the final burst exit to the
same four- or twelve-cell stock. The setup therefore takes
19 locks. Each test uses the original displayed six, exact bag
inventory classes for any subsequent draws, and the outgoing
hold and bag phase necessary to feed the burst.

Starting at a mature bank and combo −1, the independent scorer
pays 5, 1, 1, 1, 1, 2, 15 generated attack for the consecutive
full T-spin double and six-lock burst. The seven difficult
clears also add seven payable units. A reachable equal-stock
route would therefore earn `33 / 25 = 1.32` credits per lock,
including every setup lock. That figure is conditional on
the full physical route.

## Development census

The source was the verified eight-game, 192-lock closed2649
development panel. A geometry class fixes the starting public
snapshot, the lifted board, setup inventory, ending hold and bag
phase. A root and target can support several such classes.

| Last setup clear | Eligible roots | Roots with static support | Static root–target pairs | Typed classes | Exhausted | Capped | Unqueried |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Preserving single | 386 | 23 | 36 | 99 | 99 | 0 | 0 |
| Full double, equal stock | 196 | 118 | 4,151 | 25,798 | 2,112 | 388 | 23,298 |

The hash-ordered double pilot checked 1,458 distinct root–target
pairs across 89 source roots. It retained all 25,798 inventory
classes in the receipt and spent 236,012 native states with a
320-node limit per class. The single spent 495 native states.
There were zero new rooted key witnesses. The double still has
unresolved physical coverage. The capped and unqueried classes
remain possible under this experiment.

## Reproduction

The exact cover kernel uses the same 12-row tile masks as the
Python checker and searches the cell with the fewest remaining
placements. It agreed with the Python checker on 8,800 generated
checks, including changed-inventory controls and boards spanning
both machine words. An independent bag enumeration matched the
compressed inventory classes for all 2,667 starting-mask and
draw-count pairs through 20 draws.

[Final-clear census and positive controls](single_t_triple_last_clear01.json.gz) ·
[Clear-free arming](single-t-triple-arming.md)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
gcc -O3 -std=c99 -fPIC -shared -Wall -Wextra "$P/single_t_arming_cover.c" \
  -o "$B/single_t_arming_cover.so"
uv run --no-sync python "$P/single_t_triple_final_clear.py" \
  "$B/single_t_transformed01.json" /tmp/t-last-single.json \
  "$D/public_finish_retile_closed2649_dev08.json" --rows 1 --node-cap 320 \
  --cover-library "$B/single_t_arming_cover.so"
uv run --no-sync python "$P/single_t_triple_final_clear.py" \
  "$B/single_t_transformed01.json" /tmp/t-last-double.json \
  "$D/public_finish_retile_closed2649_dev08.json" --rows 2 --node-cap 320 \
  --native-class-cap 2500 --cover-library "$B/single_t_arming_cover.so"
uv run --no-sync python "$P/single_t_reset_joint_order.py" \
  "$B/single_t_guided_variance01.json" /tmp/t-arming-guided.json \
  "$B/single_t_arming_cover.so" /tmp/t-reset-all-orders.json
```
