# Paired-return policy projection

The fit uses 32-lock returns after two different first placements from the same public state. Each pair uses the same lawful piece tail, and the continuation policy is fixed. All roots have occupied hold, so both arms consume one raw draw per lock. The target adds generated attack, payable bank growth and 0.3 credits per net occupied cell gained. The independent check recovered all 123 physical action pairs from 83 roots. The two source reports contain 536 root and tail cases, of which 440 are distinct. The check replayed the first keys to recover each action class and verified the source, checkpoint and dataset hashes.

The fit ran 96 Adam updates of 16 pairs on GPU. The `score_top/kernel` tensor differs in 55 of its 64 float32 entries. The other 302 model tensors and the objective file match the selected checkpoint byte for byte. Six seeds supplied 94 training pairs. Two different seeds supplied 29 validation pairs. Validation cross-entropy fell from 0.74581 to 0.71427, while the selected side's average credit above the right-hand option fell from 0.30172 to 0.16810. The trained projection flipped its preferred side in two validation pairs.

The exact candidate is stored in `checkpoints/survival_fork_projection_01` with the fit and independent audit receipts. The checkpoint repository records it at `90e98e6`. The live demo points to the selected Sold Slear distillation checkpoint.

## Previous 192-lock cohorts

The candidate survived all 16 games with no B2B breaks or 100 ms deadline misses. Independent replay checked 3,072 keys, with longest serialized decision 92.68 ms. These seeds are disjoint from fit and validation. Each parent recording was timed separately.

| Checkpoint and recording | Generated attack | Payable terminal bank | Locks | Total APP |
|---|---:|---:|---:|---:|
| Paired-return projection, development | 1,260 | 398 | 1,536 | 1.07943 |
| Paired-return projection, replication | 1,236 | 402 | 1,536 | 1.06641 |
| Paired-return projection, pooled | 2,496 | 800 | 3,072 | 1.07292 |
| Selected checkpoint, visible-guard rerun | 2,434 | 787 | 3,072 | 1.04850 |
| Selected checkpoint, older frozen recording | 2,539 | 800 | 3,072 | 1.08691 |

The visible-guard parent rerun matches the candidate's recorded profile fields apart from the checkpoint. The older frozen reference used the same seed panel and predates the visible-survival guard.

## Fresh matched 512-lock games

The fresh test alternates arm order across eight deterministic seeds outside both fit splits and the earlier game panels. Both arms use the closed2649 live player at 256 simulations and 16 leaves per round. They share model and planner initialization and swap only the verified policy kernel between episodes after the search worker has stopped. Each arm resets the real environment on the same seed and runs to 512 locks, death, or the serialized 100 ms cutoff.

| Checkpoint | Generated attack | Payable terminal bank | Locks | Total APP | Perfect clears |
|---|---:|---:|---:|---:|---:|
| Selected | 3,349 | 1,067 | 4,096 | 1.07813 | 153 |
| Paired-return projection | 3,289 | 1,088 | 4,096 | 1.06860 | 138 |

All 16 games survived with an unbroken B2B chain and no deadline miss. Independent replay checked all 8,192 keys. The longest serialized decision took 94.28 ms with the selected checkpoint and 87.40 ms with the projection. The projection lost 39 credits across the eight pairs, a difference of −0.00952 APP with a paired 95% seed interval of [−0.02588, +0.00854]. The fresh comparison leaves the selected checkpoint in the demo.

The highest game in the fresh cohort used the selected checkpoint on seed 1160623388. It earned 436 generated plus 138 payable in 512 locks, or 1.12109 APP. The gallery recording matches all 512 key sequences, visible boards and score events. [Gallery replay](../../../src/qtris/demo/best_replays/543600b9e9e8e7dec555f3a1.json.gz)

## Reproduction

The label dataset and manifest pin the fit inputs. The pair labels, fit receipt and gameplay ledgers preserve their fingerprints.

```bash
D=docs/diagnostics/2026-11-29-total-app
C=checkpoints/survival_fork_projection_01
B=build/pc10-research
uv run --no-sync python "$D/fork_action_labels.py" "$D/hybrid_policy_labels16_01.npz" \
  "$B/fork_action_labels_repeat.json" "$D/fallback_search_forks_long640_01.json" \
  "$D/fallback_eight_world_forks_h96_01.json"
uv run --no-sync python "$D/fit_fork_projection.py" "$B/fork_action_labels_repeat.json" \
  "$D/hybrid_policy_labels16_01.npz" checkpoints/survival_sold_pc18_distill_01 \
  "$B/fork_projection_repeat" > "$B/fork_projection_repeat.log" 2>&1
uv run --no-sync python "$D/verify_fork_projection.py" \
  checkpoints/survival_sold_pc18_distill_01/ckpt-1 "$B/fork_projection_repeat/ckpt-1" \
  "$B/fork_action_labels_repeat.json" "$D/hybrid_policy_labels16_01.npz" \
  "$B/fork_projection_repeat/paired_fit.json" "$B/fork_projection_repeat.log" \
  "$B/fork_projection_independent_repeat.json" "$D/fallback_search_forks_long640_01.json" \
  "$D/fallback_eight_world_forks_h96_01.json"
uv run --no-sync python "$D/verify_coupled_bags.py" "$B/fork_projection_verify192_repeat.json" \
  "$D/fork_projection_dev08.json" "$D/fork_projection_rep08.json"
uv run --no-sync python "$D/fresh_fork_projection.py" "$C" "$B/fork_projection_fresh_repeat.json"
uv run --no-sync python "$D/verify_search_discount.py" "$B/fork_projection_fresh_repeat.json" \
  "$B/fork_projection_fresh_verified_repeat.json"
```
