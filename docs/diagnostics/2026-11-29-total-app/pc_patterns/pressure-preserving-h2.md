# Preserving two-lock survival under 15% pressure

The filter found 10 substitutions among 2,817 played locks in the two closed2649 pending-search panels. Each substitution preserves the B2B bank and raises the exact two-lock survival probability to 100%. The longer public continuations varied by seed and policy. Keep the filter in the diagnostic runner pending stronger evidence of durable survival.

## Public decision rule

The input is the reconstructed board, active and held pieces, current previews, bank, combo, and FIFO packet sizes inferred from committed keys and observed board and pending totals. Packet holes and future draws are inaccessible to the filter. The first action uses the current queue. After independently enumerating no arrival (85%) or a one- to four-row arrival (3.75% each), the second action can use the updated public board and queue. Marginalize the ten uniform hole columns for each push. The next active piece and any piece accessible through hold on that action are already visible at the root.

At height 19 or above, score the incumbent and accept a different physically executable first action only if it preserves the bank, is immediately safe for every public-compatible push, and strictly raises the exact two-lock survival probability. Retain the incumbent on ties, expiry, and when it already spends the bank. The second action maximizes survival after its own public observation.

## Census

| Panel | Played locks | Eligible roots | Pending among eligible | Substitutions | Seeds affected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 1,322 | 65 | 16 | 6 | 3 |
| Replication | 1,495 | 124 | 18 | 4 | 3 |
| Total | 2,817 | 189 | 34 | 10 | 6 |

The last lock of one capped game had height at least 19 and lacked a second lock within the cap. Every proposed move started with zero pending and improved a two-lock survival probability between 85% and 96.25% to 100%. The exact pass found 159 already-certain incumbents, 13 with no stronger preserving move, and seven existing bank spends. The budgeted pass found the same 10 substitutions and abstained at seven roots.

The chronological scan checked the reconstructed public observation against an independent rules replay and the production environment at every archived lock. On a single pinned CPU core with cold per-root placement and hole caches, added filter time was 0.624 ms median and 7.287 ms p95. The filter allowance was the smaller of 12 ms and the time left after subtracting the archived serialized decision from 92 ms. The greatest combined time at a substitution was 90.134 ms. A call can cross the nominal cutoff before the next deadline check, and the largest combined time across all roots was 92.313 ms on an abstention. These measurements add two separately recorded timings. Live integration latency remains unmeasured.

Both requested roots matched the independent probability calculation. Keys are the actual executable sequences.

| Seed and lock | Height | Original probability | Substitute keys | Extra CPU | Survived locks on recorded pressure |
| --- | ---: | ---: | --- | ---: | --- |
| 1961993348, 175 | 21 | 96.25% | `[10]` | 1.74 ms | 1 → 2 |
| 404752516, 188 | 19 | 96.25% | `[1, 3, 10]` | 8.45 ms | 1 → 5, capped |

At each requested root, 15 of the 16 fresh tails tied under both continuation policies. The remaining fresh tail lost four and one locks, respectively.

## Paired continuations

Fork both first actions at each substitution. Continue with the same public deterministic policy for both branches, under the archived piece stream and one shared garbage stream per pair. Test the original garbage stream plus 16 independently seeded arrivals and holes after each root. Both follow policies prioritize immediate survival. One then ranks board shape first, and the other preserves B2B before ranking shape on equal immediate survival. Every path is replayed through the production environment. Horizons are capped at the original 192-lock boundary.

Changes below average within seed before averaging the six affected seeds. The intervals are descriptive 95% seed bootstrap intervals, enumerating all ordered six-seed resamples. Longer results depend on the continuation policy and are conditional on the observed archived starting positions.

| Continuation | Garbage | H8 extra locks | H16 extra locks | H32 extra locks | H32 better / tie / worse | H32 seed interval |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Shape first | Recorded | +1.17 | +1.50 | +1.50 | 5 / 2 / 3 | −1.67 to +4.67 |
| Shape first | Fresh | +0.39 | +0.64 | +1.43 | 47 / 79 / 34 | −0.50 to +3.43 |
| Preserve B2B first | Recorded | −0.08 | +1.08 | +1.42 | 5 / 2 / 3 | −1.67 to +4.83 |
| Preserve B2B first | Fresh | −0.18 | +0.33 | +1.17 | 40 / 79 / 41 | −0.94 to +4.12 |

For shape-first continuation, the recorded H32 result was +3.33 on development and −0.33 on replication. Fresh H32 was +1.25 and +1.60, respectively. With B2B first, the recorded H32 results were 0 and +2.83, and the fresh results were +0.17 and +2.17. Removing seed 262819406 moves the B2B-first fresh result from +1.17 to −0.21. Using only the 12 additional fresh tails gives pooled H32 changes of +0.91 for shape first and +1.14 for B2B first. Full fallback continuation with the deployed search controller was outside the diagnostic.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
DEV=$D/public_finish_retile_closed2649_pressure15_packets_dev08.json
REP=$D/public_finish_retile_closed2649_pressure15_packets_rep08.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 13 uv run --no-sync python "$P/pressure_preserving_h2.py" \
  /tmp/pressure-preserving-census.json "$DEV" "$REP"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 13 uv run --no-sync python "$P/pressure_preserving_h2.py" \
  /tmp/pressure-preserving-sensitivity.json "$DEV" "$REP" \
  --prior-census "$P/pressure_preserving_h2_census01.json"
```

The census contains per-root decisions, timings, public inventories and source hashes. The sensitivity report pins the 10 bounded substitutions, verifies the existing shape-first path hashes, and records every paired outcome. [Census](pressure_preserving_h2_census01.json), [paired sensitivity](pressure_preserving_h2_sensitivity01.json), [runner](pressure_preserving_h2.py).
