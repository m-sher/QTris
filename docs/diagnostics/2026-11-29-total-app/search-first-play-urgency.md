# First-play urgency in public MCTS

The live closed2649 controller completed all 16 matched 192-lock games
at each first-play urgency penalty. Setting it to zero reduced total
APP by 0.04264, with a paired seed-bootstrap 95% interval of −0.08268
to +0.00814. The zero-penalty arm preserved B2B in every game. The
0.4 arm made one visible survival rescue that broke B2B.
[Paired trajectories](paired_search_fpu16.json),
[independent verification](paired_search_fpu16_verified.json).

| FPU penalty | Survived | Breaks | Generated attack | Payable bank | Total APP | Perfect clears | Peak serialized time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.4 | 16/16 | 1 | 2,528 | 754 | 1.06836 | 148 | 94.22 ms |
| 0.0 | 16/16 | 0 | 2,393 | 758 | 1.02572 | 120 | 94.24 ms |

Zero earned 131 fewer combined credits across 3,072 locks. It won two
seed pairs, tied two and lost 12. The 0.4 arm's rescue occurred at
lock 187 on seed 465936900. Both arms met the 100 ms deadline on every
decision. Independent scalar and QTris engine replay checked all 6,144
locks and reproduced the complete verification receipt byte for byte.

The paired runner alternates arm order and uses the same zero-garbage
seed, checkpoint and live closed2649 profile within each pair. The
review checked all checkpoint and seed-panel hashes. The setting passes
through the per-search native constructor. The C selector gives an
unvisited edge the parent value minus this penalty, with the usual floor
under normalization. Setting the penalty to zero lets an unvisited edge
start at the parent value and keeps the same risk admission rule. A
separate `w_holes=0.096` attempt hit the existing zero-shaping risk gate
and produced no evaluation data. The trial leaves the selected profile
and risk contract unchanged. [Runner](paired_search_discount.py),
[native selection](../../../tetrisenv/TetrisEnv/b2b_search.c),
[native binding](../../../src/qtris/search/cmcts.py).

```sh
D=docs/diagnostics/2026-11-29-total-app
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$D/verify_search_discount.py" \
    "$D/paired_search_fpu16.json" /tmp/qtris-fpu16-verified.json
cmp /tmp/qtris-fpu16-verified.json "$D/paired_search_fpu16_verified.json"
```
