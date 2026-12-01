# Guarded terminal index in the bounded fourth-placement search

The four configurations rotate their order on each of the original 32
arm roots, with four repeats per configuration. The guarded variant
replaces only the ordinary six-lock child solver. The first-action
enumerator, atlas path search, production three-lock certification,
candidate ordering, and post-reveal solve use the original code and
solver. All index arrays stay resident through the experiment.

| Solver and slot | Releases / 128 | Arm roots with a release | Certified probability | Exact chosen-or-factual probability | Actual verified routes / 128 | p95 elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, 50 ms | 25 | 8 | 6.98% | 12.45% | 11 | 46.46 ms |
| Guarded, 50 ms | 26 | 9 | 7.30% | 12.25% | 11 | 46.47 ms |
| Original, 40 ms | 27 | 8 | 7.37% | 12.84% | 11 | 36.69 ms |
| Guarded, 40 ms | 28 | 9 | 7.73% | 12.42% | 11 | 36.52 ms |

Both guarded slots found a new first placement once in four repeats at
seed `2028617752`, lock 124, selected arm. The exact first-placement
oracle certifies two of its three possible reveals. This experiment
certified one world before the choice and verified the actual route
using the unchanged post-reveal solver. None of the original-solver
repeats admitted that root. Across the full sample the change gave
the same number of actual routes and slightly lower exact coverage.

The guarded 50 and 40 ms calls spent median 37.45 and 26.26 ms in the
ordinary child phase. Roughly 97% of child queries were still capped
at the first 1 ms slice. The index produced 256 and 149 firm negative
answers, versus 158 and 85 with the original solver. Most releases
came from the unchanged atlas guide. Speeding individual children
reduces wasted work but generally leaves the broad first pass intact.

Five synchronous 40 ms trials overran their budget and abstained,
with three original and two guarded. None of the 50 ms trials overran.
No late keys were emitted. The independent ledger replayed 1,078
speculative keys and all 44 actual completion routes. Roots and
repeats are reused across slots, so the table compares execution
patterns on these fixed states. The shorter slot needs an external
cutoff before any live integration. The unfavorable H48 outcome on
uncovered reveals remains a separate constraint.
[Paired timing receipt](departure_contingency_guarded_01.json) ·
[Independent replay](departure_contingency_guarded_verified01.json) ·
[H48 consequence](../departure-contingency-forks.md)

## Reproduction

Compile the projection and atlas cover libraries as in the bounded
study, and use the registered guarded index under `reverse-terminal`.
The timing receipt pins each native binary and table hash.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
taskset -c 13 uv run --no-sync python "$P/departure_contingency.py" \
  "$D/live_fork_survival_confirm512_16.json" "$P/public_cycle_departures01.json" \
  "$P/departure_seven_worlds02.json" "$B/column_pc_repair.so" \
  "$B/departure_contingency_columns.so" "$B/guarded-contingency.json" \
  --slot 50 --repeat 4 --atlas "$P/terminal_clear_bursts01.json.gz" \
  --covers "$B/terminal_burst_covers.so" --guarded "$B/reverse-terminal" --guarded-cutoff 40
taskset -c 13 uv run --no-sync python "$P/verify_departure_contingency.py" \
  "$D/live_fork_survival_confirm512_16.json" "$P/public_cycle_departures01.json" \
  "$P/departure_seven_worlds02.json" "$B/guarded-contingency-verified.json" \
  --initial "$P/departure_seven_worlds01.json" --bounded "$B/guarded-contingency.json"
```
