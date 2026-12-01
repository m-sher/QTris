# Bounded fourth-placement contingency

The policy starts after three locks from a mature empty seam when the
closed graph has zero probability of a twelve-credit ten-lock return.
It receives the board, active piece, hold, five previews, bank, combo,
earned credit and remaining bag mask. It branches over each possible
last reveal using equal probability. The routine has no seed, actual
future draw, factual fourth choice or game outcome. It releases only a
surviving bank-preserving legal key with at least one complete certified
branch. After the reveal it can play the appropriate cached six-lock
certificate or try six visible locks against the same credit target.

Two seed-disjoint development panels supplied 31 eligible arm roots.
Column-deficit filtering with short exact calls, and a variant that
first made separate seven-lock calls by world, each found zero timely
certificates in two 60 ms passes. Most discovered development routes
ended in consecutive 1+1+2 clears. The final policy prioritizes this
global native atlas. A typed exact cover tests the difference between
each first afterboard and candidate terminal setup. The next three
placements must follow real native keys and fit that target. The
production repair solver certifies the final three visible locks.
Remaining time can go to ordinary six-lock exact searches. The
production binary hash begins `8e0234a8ed22` throughout.

Before testing the original first 16 per arm, the configuration fixed
the 1+1+2 guide, no seven-lock discovery pass, 50/60/75 ms slots, and
a 4 ms output reserve. The timed call includes first-action enumeration,
column projection, guided and exact search, and key padding. Catalogue
and native library initialization happen once before play. The timed
call abstains when it has no certificate or its clock exceeded the
slot. Timing of this CPU implementation does not include the preceding
book miss or controller integration.

## Results on the original first 16 per arm

Each slot has three repeats at all 32 arm roots. Each candidate's
exhaustive coverage is available only to the evaluator after the
timed selection. It includes legal reveals for which the timed call
lacked a certificate. An abstention retains the original first move.

| Slot | Certified releases / 96 | Changed first key | Certified probability | Exact chosen-or-factual probability | Actual verified routes / 96 | p95 / worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 ms | 21 | 13 | 8.11% | 12.27% | 8 | 46.43 / 46.94 ms |
| 60 ms | 20 | 12 | 7.85% | 11.67% | 8 | 56.45 / 56.71 ms |
| 75 ms | 20 | 12 | 7.93% | 12.10% | 9 | 71.42 / 73.34 ms |

The original first move had 8.33% exact coverage and the full
exhaustive selector had 16.09%. The original first move with unlimited
post-reveal repair had six actual successes per 96 repeats. Across all
slots the bounded choices reached eight arm positions at least once
and never reduced their exhaustive coverage relative to the factual
first. Repeats measure timing and search variation on the same states.
The 50 ms slot had the highest measured expected coverage on this set.

There were no deadline misses in the 288 held-out calls. The independent
ledger replayed 679 speculative keys on their claimed reveals and 25
full causal routes on their actual reveals from the original reset.
Development with the final 60 ms configuration certified ten worlds
across five roots and physically completed six actual routes including
one original-first pass. Unchanged factual choices could sometimes
recover through the separate known six-lock call after the reveal.

The taught subset uses three no-clear native builds into 1+1+2 and
does not cover the successful development routes that interleaved
clears with setup. Each emitted first move has at least one valid certificate.
The timed slot is measured on a pinned CPU. A preempted developer run
finished too late and returned no key before the output reserve was
increased. Live integration still needs a hard external worker cutoff
to protect the controller's absolute deadline. The matched full
continuation is recorded separately.
[50 ms](departure_contingency_holdout50_01.json) · [60 ms](departure_contingency_holdout60_01.json) · [75 ms](departure_contingency_holdout75_01.json) ·
[Independent replay](departure_contingency_verified01.json) · [Original oracle](departure-seven-worlds.md)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
cc -std=c99 -O3 -shared -fPIC -fopenmp "$P/departure_contingency_columns.c" \
  tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/departure_contingency_columns.so"
cc -std=c11 -O3 -shared -fPIC "$P/terminal_burst_covers.c" -o "$B/terminal_burst_covers.so"
for slot in 50 60 75; do
  taskset -c 13 uv run --no-sync python "$P/departure_contingency.py" \
    "$D/live_fork_survival_confirm512_16.json" "$P/public_cycle_departures01.json" \
    "$P/departure_seven_worlds02.json" "$B/column_pc_repair.so" \
    "$B/departure_contingency_columns.so" "$B/contingency_${slot}.json" \
    --slot "$slot" --repeat 3 --atlas "$P/terminal_clear_bursts01.json.gz" \
    --covers "$B/terminal_burst_covers.so"
done
taskset -c 13 uv run --no-sync python "$P/verify_departure_contingency.py" \
  "$D/live_fork_survival_confirm512_16.json" "$P/public_cycle_departures01.json" \
  "$P/departure_seven_worlds02.json" "$B/contingency_verified.json" \
  --initial "$P/departure_seven_worlds01.json" \
  --bounded "$B/contingency_50.json" "$B/contingency_60.json" "$B/contingency_75.json"
```
