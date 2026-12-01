# Can one T sustain a high-scoring combo?

Starting with mature B2B and a fresh combo, five difficult non-T singles followed by a full T-spin triple generated 19 attack and increased the payable bank by 6. The six locks add 24 cells and clear 80. Fourteen further nonclearing locks restore the 56-cell difference. That yields 25 credits per 20 locks, or 1.25 total APP, **if the next setup can be played**.

The reverse search began at 64 low-stock boards found in actual development games. It kept 640 verified six-lock paths ending on two of those boards. Its last layer inspected 30,000 of 533,705 proposals. Shifting and reflecting the boards, then replaying each candidate move with the required board and score, expanded the catalog to 3,724 paths on 3,722 starting boards and 24 distinct exits.

We sampled up to six starting paths per exit independently of future draws. Of 142 sampled paths, 95 received a playable initial preview and hold within the sampling budget. All eight lawful tails per qualifying setup restored the original cell count after the combo, yielding 15,200 locks independently replayed in 760 staged trials. Across those trials there were 27 board/inventory matches for a second charged board. None supported the next six placements with the hold left by the refill. Empty-reset entry and sustained play require separate evidence.

| First and next burst | Staged trials | Board/inventory matches | Second burst reached |
|---|---:|---:|---:|
| One T, one T | 760 | 27 | 0 |
| One T, two Ts | 760 | 229 | 0 |
| Two Ts, one T | 936 | 131 | 0 |

The two-T sequence pays 20 credits and needs ten nonclearing locks to restore stock. Alternating the two sequences could earn 45 credits in 35 locks, exactly five bags. Relaxing the older two-T search to allow any of its 640 starting boards also yielded zero transfers across the original 72 staged trials.

A separate check enumerated **all** lawful 14-draw inventories and compatible ending holds for each of the 94 distinct exit, hold and bag states observed in the one-T staged panel. All 130 candidate links to the transformed catalog failed this necessary condition. Against the two balanced guided targets all 17 links also failed it. Against the 17 variance-guided routes, 231 of 234 failed on inventory. The remaining three exhausted the legal placement search after 51, 241 and 288 nodes, below the 5,000-node limit. These bounds apply to the sampled exit states and these catalogs.

The guided search screened all 533,705 last-layer proposals before the native search cap and final ranking. It required a typed 14-piece cover from a transformed exit, a refill inventory consistent with a legal occupied-hold seven-bag state, and an ending hold and phase that could supply the next six-piece word. Exactly two of each piece left 14 proposals and two verified bursts. Also allowing one type at one copy and a second at three copies left 185 proposals and 17 verified bursts. All finish on the same four-cell board. On the 760 staged trials the merged variance catalog increased the number of trials with a typed cover from 26 to 93. The actual next six raw pieces and outgoing hold still prevented every second burst.

For the 17 guided routes, we also tried all 164 distinct source exit, occupied hold, bag remainder and destination word combinations supported by the typed covers. This allows any legal source-burst tape and every legal refill order from those states. All 164 placement searches exhausted, with at most 7,375 nodes in any one search under a 20,000-node cap. The test covers these entry words and admits 14 no-clear locks between bursts.

## Reproduction

Run from the QTris root. The guided miner records its target catalogs separately.

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$P/combo_refill_motif.py" "$D/public_finish_retile_closed2649_dev08.json" "$D/public_finish_retile_closed2649_pooled16_verified.json" /tmp/one-t-motifs.json --single-t-triple
uv run --no-sync python "$P/transform_combo_boards.py" /tmp/one-t-motifs.json "$B/single_t_transformed01.json"
uv run --no-sync python "$P/transform_combo_boards.py" "$P/combo_refill_motifs01.json" "$B/two_t_transformed01.json"
uv run --no-sync python "$P/combo_refill_graph.py" "$P/combo_refill_motifs01.json" "$P/combo_refill_initialized01.json" /tmp/two-t-graph.json
uv run --no-sync python "$P/single_t_transfer.py" "$B/single_t_transformed01.json" /tmp/one-t-transfer.json
uv run --no-sync python "$P/single_t_transfer.py" "$B/single_t_transformed01.json" /tmp/one-to-two.json --next-catalog "$B/two_t_transformed01.json"
uv run --no-sync python "$P/single_t_transfer.py" "$B/two_t_transformed01.json" /tmp/two-to-one.json --next-catalog "$B/single_t_transformed01.json"
uv run --no-sync python "$P/guided_single_t_miner.py" "$D/public_finish_retile_closed2649_dev08.json" "$D/public_finish_retile_closed2649_pooled16_verified.json" "$B/single_t_transformed01.json" "$B/single_t_guided_balanced01.json" "$B/single_t_guided_balanced_merged01.json"
uv run --no-sync python "$P/guided_single_t_miner.py" "$D/public_finish_retile_closed2649_dev08.json" "$D/public_finish_retile_closed2649_pooled16_verified.json" "$B/single_t_transformed01.json" "$B/single_t_guided_variance01.json" "$B/single_t_guided_variance_merged01.json" --one-unit-variance
uv run --no-sync python "$P/single_t_transfer.py" "$B/single_t_transformed01.json" /tmp/one-t-guided-staged.json --next-catalog "$B/single_t_guided_variance_merged01.json"
uv run --no-sync python "$P/conditional_combo_transfer.py" "$B/single_t_transformed01.json" /tmp/one-t-transfer.json /tmp/one-t-conditional.json
uv run --no-sync python "$P/conditional_combo_transfer.py" "$B/single_t_transformed01.json" /tmp/one-t-transfer.json /tmp/one-t-balanced.json --destination-catalog "$B/single_t_guided_balanced01.json"
uv run --no-sync python "$P/conditional_combo_transfer.py" "$B/single_t_transformed01.json" /tmp/one-t-transfer.json /tmp/one-t-guided.json --destination-catalog "$B/single_t_guided_variance01.json"
uv run --no-sync python "$P/guided_single_t_refill_audit.py" "$B/single_t_transformed01.json" "$B/single_t_guided_variance01.json" /tmp/one-t-all-guided-phases.json
```
