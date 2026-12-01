# Weight of the attention prior in MCTS

The selected QTris checkpoint played the same sixteen zero-garbage seeds twice with the live closed2649 player. One search used its saved PUCT constant 1.5 and the other used 3.0. This changes the coefficient on the prior-weighted exploration term at each tree visit. The run alternated which arm went first. Both kept the same public board, hold and queue rules, search limits, time allowance, bank accounting, and checkpoint weights.

| PUCT | Survived 192 | Generated attack | Payable bank | Locks played | Total APP per played lock | Credit per 3,072 scheduled locks |
|---|---:|---:|---:|---:|---:|---:|
| 1.5 | 15/16 | 2,476 | 697 | 3,030 | 1.04719 | 1.03288 |
| 3.0 | 16/16 | 2,515 | 787 | 3,072 | 1.07487 | 1.07487 |

The paired difference was +0.04199 credits per scheduled lock, with a seed-bootstrap 95% interval of −0.03711 to +0.14518. Seed 1975973 accounted for 128 of the 129 net credits. In the 1.5 run this seed reached a `forced_loss` decision at lock 150 and died, forfeiting its 26 bank. A different 1.5 game, seed 465936900, used the visible rescue and finished after a B2B break. The 3.0 arm had zero breaks. No decision in either arm missed 100 ms. Independent scalar and environment replay checked all 6,102 placements. The 3.0 panel scored below the pinned 1.08691 total APP, and it has yet to establish a repeatable survival advantage.

```bash
D=docs/diagnostics/2026-11-29-total-app
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/paired_search_discount.py" /tmp/qtris-puct16.json "$D/public_finish_retile_closed2649_dev08.json" "$D/public_finish_retile_closed2649_rep08.json" --parameter c_puct
uv run --no-sync python "$D/verify_search_discount.py" /tmp/qtris-puct16.json /tmp/qtris-puct16-verified.json
```
