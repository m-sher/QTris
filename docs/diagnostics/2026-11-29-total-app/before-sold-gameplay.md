# Gameplay before Sold Slear distillation

The earlier QTris checkpoint `survival_pairs_02` scored 1.07389 total APP in the public closed2649 player. Each of the sixteen zero-garbage games survived 192 locks with an unbroken B2B chain. The independent audit replayed the keys and verified the score, bag and timing records. The longest observed decision took 88.98 ms.

| Checkpoint and recording | Generated attack | Payable terminal bank | Locks | Total APP |
|---|---:|---:|---:|---:|
| Before distillation, development | 1,278 | 387 | 1,536 | 1.08398 |
| Before distillation, replication | 1,237 | 397 | 1,536 | 1.06380 |
| Before distillation, pooled | 2,515 | 784 | 3,072 | 1.07389 |
| Selected checkpoint, frozen panel | 2,539 | 800 | 3,072 | 1.08691 |
| Selected checkpoint, visible-survival rerun | 2,434 | 787 | 3,072 | 1.04850 |

The recordings use the same seeds and piece streams. The frozen panel predates the visible-survival guard. The newer selected-checkpoint recording includes that guard, as does the pre-distillation run. The search makes choices under a wall-clock budget. These three separately timed recordings do not isolate a causal effect of distillation. The pre-distillation checkpoint did not beat the frozen panel, and the demo selection stays on `survival_sold_pc18_distill_01`.

The candidate fingerprint, book fingerprints and per-lock keys/timings are in `closed2649_before_sold_dev08.json` and `closed2649_before_sold_rep08.json`. To regenerate the verification receipt run

```bash
D=docs/diagnostics/2026-11-29-total-app
uv run --no-sync python "$D/verify_coupled_bags.py" /tmp/before-sold-verified.json "$D/closed2649_before_sold_dev08.json" "$D/closed2649_before_sold_rep08.json"
```
