# Avoidable enclosed cells on high stacks

The experimental filter runs before the ordinary fallback search when the public board is exact, pending garbage is zero, the bank is payable and the stack is at least 17 rows high. It removes a preserving action only if it adds at least eight enclosed cells and a different, physically safe preserving action leaves no more enclosed cells than the current board. That alternative must have at least as much immediate attack and post-lock bank, and must leave a stack no higher than the removed choice. The existing native score and death gates remain in force. The filter has a three-millisecond budget drawn from the existing decision deadline.

In the recorded `c_puct=1.5` arm, 92 roots met the height and bank conditions. The filter has exclusions at 62 of them and would have removed eight recorded actions on two seeds. In the separate 16-game visible-guard reference, it has exclusions at all 17 qualifying roots and removes none of the recorded actions. The `c_puct=3.0` arm and the older closed2649 development, replication and 512-lock recordings had no qualifying roots. The largest audit call on the 109 qualifying roots took 1.02 ms.

Seed 1975973's lock 115 took the stack from one enclosed cell to 14 without scoring. The exact replacement `1 4 7 10` keeps one enclosed cell, height 17 and bank 23. Eight public candidates satisfy the same comparison. At lock 126 the recorded choice raises enclosed cells from two to 17. The replacement `4 6 10` keeps two enclosed cells, height 21 and bank 25. Thirty public candidates satisfy the comparison. Independent scalar and environment replay checked both replacements against their archived public prefixes.

## Timed continuations

Each fork restores the same archived prefix, forces one first action and then returns to the ordinary controller. Each pair was repeated in reverse order. Every game terminated before lock 192, so every terminal bank was forfeited.

| Start | Arm | Death locks | Generated attack |
|---|---|---:|---:|
| 115 | Recorded first | 146, 149 | 66, 91 |
| 115 | Low-hole first | 142, 142 | 62, 62 |
| 126 | Recorded first | 151, 151 | 67, 95 |
| 126 | Low-hole first | 149, 149 | 91, 91 |

At lock 116 the recorded first action left a full T-spin double worth five generated attack. At lock 127 it left a difficult one-row clear worth three. Neither low-hole replacement left any preserving next clear. In the broader audit, requiring a replacement to equal the screened move's best visible next-lock preserving attack would restore five of the eight recorded exclusions. Those are locks 59, 69, 115 and 126 on seed 1975973 and lock 166 on 465936900. The comparison restores eight of 264 screened keys across 79 roots and leaves at least one exclusion at all 79. The option uses the immediate score test.

The two-seed from-reset pilot fixed the two seeds with recorded exposures in the original arm. The ordinary controller finished both at 192, earning 149 generated plus 50 payable and 134 plus 47. The protected controller finished seed 1975973 at 137 plus 46 with zero exclusions. It died at lock 182 on seed 465936900 with 115 generated, zero payable, and 24 screened roots. Its first divergence occurred on a warm book move at lock 71, before the first exclusion at 158. Thus the pilot provides no causal estimate of the filter's effect on that death. Independent replay checked all 1,937 keys across the four live fork pairs and four from-reset games. The longest timed decision took 87.09 ms. The filter remains experimental.

## Reproduction

```bash
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$D/high_stack_protection_audit.py" "$B/high_stack_repeat.json" \
  "$D/paired_search_puct16.json" \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_retile_closed2649_long512_08.json" \
  "$D/public_finish_closed2649_visible_survival16.json"
uv run --no-sync python "$D/pc_patterns/high_stack_next_clear_audit.py" \
  "$B/high_stack_repeat.json" "$B/high_stack_next_clear_repeat.json" "$D"
uv run --no-sync python "$D/chosen_survival_fork.py" "$D/paired_search_puct16.json" \
  "$B/high_stack_115_repeat.json" --lock 115 --keys 1 4 7 10
uv run --no-sync python "$D/chosen_survival_fork.py" "$D/paired_search_puct16.json" \
  "$B/high_stack_126_repeat.json" --lock 126 --keys 4 6 10
uv run --no-sync python "$D/high_stack_protection_profile.py" "$D/paired_search_puct16.json" \
  "$B/high_stack_profile_repeat.json" --seeds 1975973 465936900
```
