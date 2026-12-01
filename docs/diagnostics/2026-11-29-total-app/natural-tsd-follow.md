# Live continuation from a charged T-spin double

The charged branch finished seven credits behind the factual branch at
lock 512 in both run orders. Its six-credit lead after the forced moves
was followed by a 13-credit deficit over the next 82 live locks. Both
branches ended with eight cells, survived, and preserved the B2B bank.

## Common prefix and interventions

Both arms replay seed 937950368's actual first 424 keys from the verified
closed2649 long panel. The next six keys are forced and independently
checked. The factual arm uses the archived six. The charged arm plays
two nonclears, three non-T difficult singles, and a full T-spin double.
[Natural T-spin study](pc_patterns/natural-spin-charge.md)
Both arms resume the same live controller at lock 431 on the same raw
piece stream. The branch also changes the held piece, combo, and geometry
of the lower stack.

| State after lock 430 | Factual | Charged |
| --- | ---: | ---: |
| Generated attack over the six forced locks | 6 | 10 |
| Increase in payable bank | 2 | 4 |
| Remaining cells | 30 | 10 |
| Height | 8 | 3 |
| Holes | 0 | 1 |
| Held piece | T | S |
| Combo | −1 | 3 |

The continuation used closed2649, the Sold PC18 attention checkpoint,
256 simulations, 16 leaves per round, exploration constant 1.5, and
discount 0.97. Warm book and salvage libraries matched the archived
profile. The controller's public queue, board, and fallback history were
restored from the actual keys in each arm. The normal 100 ms deadline
includes serialization on all live decisions. Timing excludes restoration
and the six forced locks.

## Live outcome

| Endpoint at lock 512 | Factual, both orders | Charged, both orders | Charged difference |
| --- | ---: | ---: | ---: |
| Whole-game generated attack | 422 | 414 | −8 |
| Whole-game payable bank | 130 | 131 | +1 |
| Whole-game total credit | 552 | 545 | −7 |
| Whole-game total APP | 1.07813 | 1.06445 | −0.01367 |
| Generated attack during the live continuation | 70 | 58 | −12 |
| Increase in payable bank during the live continuation | 22 | 21 | −1 |
| Live perfect clears | 3 | 2 | −1 |

The factual arm reached empty at locks 455, 465, and 510. The charged
arm first reached empty at 495 and returned at 505. Both orders give
these same empty exits. All four arms completed the 512-lock horizon
without death, a B2B break, or a deadline miss. The worst live decision
was 88.52 ms. Independent game-core and scalar replay checked all 512
keys per arm, including the common prefix and the six forced locks.

The factual arm's live keys match exactly in both orders. The charged
arm differs at locks 460 and 461, then reconverges with matching board,
queue, and score. The running checkout built a different zero-pressure
survival guard for the second order. Neither build was queried in any
of the four continuations. These are order checks on one selected root.
The lower-stock branch had no terminal credit gain in this comparison,
and the result measures the combined change in height, hold, combo,
and geometry.

## Reproduction

[Launcher](natural_tsd_follow.py) · [Factual first](natural_tsd_follow01.json) ·
[Charged first](natural_tsd_follow_reverse01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/natural_tsd_follow.py" \
  "$D/public_finish_retile_closed2649_long512_08.json" \
  "$D/pc_patterns/natural_spin_charge01.json" /tmp/natural-tsd-follow.json
taskset -c 0-7 uv run --no-sync python "$D/natural_tsd_follow.py" \
  "$D/public_finish_retile_closed2649_long512_08.json" \
  "$D/pc_patterns/natural_spin_charge01.json" /tmp/natural-tsd-reverse.json --reverse
```

`--verify-prefix-only` runs both exact fixed-branch audits without loading
the live model.
