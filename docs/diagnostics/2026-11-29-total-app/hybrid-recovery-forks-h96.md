# Same-bag live continuation through 96 locks

The first moves chosen by the paired-fit checkpoint gained 66 credits
through 96 locks across 24 matched pairs. They gained 63 after adjusting
for ending stock, or 2.625 credits per tail with a six-seed interval of
[+0.96, +4.58]. All arms survived, so forfeited bank was zero.

The extension uses exactly the six [H32 fork roots](hybrid-recovery-forks.md)
and four lawful draw tapes per root. Every draw on each stored H32 tape,
including its padding, matches the corresponding extended draw. The diagnostic runs both
branches anew so live deadline decisions can differ over that same stream.
It keeps the original cap of 512, the selected Sold checkpoint, the
closed2649 graph, and the pinned zero-pressure rescue guard. The forced
first move, source history and mature-fallback gate are unchanged.

## Paired scores and timing

| H96 outcome | Selected first move | Paired-fit first move |
| --- | ---: | ---: |
| Resolved and surviving | 24 / 24 | 24 / 24 |
| Generated attack | 1,819 | 1,893 |
| Net payable bank growth | 605 | 597 |
| Total credit | 2,424 | 2,490 |
| Ending stock across tails | 466 cells | 456 cells |
| Bank forfeited | 0 | 0 |

The mean raw gain is +2.75 credits per tail, with a paired seed interval
of [−0.46, +6.50]. The H96 rerun gains +38 stock-adjusted credits through
lock 32 and another +25 over locks 33–96. Those later locks average
+1.04 credits per tail with interval [−0.50, +2.46]. The intervals give
equal weight to each of the six roots and preserve its paired tail
sampling. Disjoint tail halves agree on the H96 stock-adjusted sign
in three of six roots, and on the locks 9–96 sign in three of six.
The H32 analysis agreed in five of six roots for total adjusted value.

The first 32 executed key buffers are identical to the shorter timed
run in 31 of 48 arms. All 24 actual draw tapes share the shorter prefix.
There were no B2B breaks, deaths, censors, or missed deadlines. The
worst serialized decision was 94.20 ms. Independent game-core replay
checked 7,128 keys with reset prefixes included. Scalar replay separately
checked all 4,608 fork keys and reconstructed every score and label.

## Physical return and paid cycle labels

| Outcome | Selected first move | Paired-fit first move |
| --- | ---: | ---: |
| Tails reaching empty anywhere in 96 locks | 19 | 23 |
| Tails reaching empty within 30 following locks | 10 | 14 |
| Physical perfect clears | 70 | 89 |
| Empty ends from the short finisher | 26 | 31 |
| Empty ends from warm graph or repair | 44 | 58 |
| Tails with any mature ten-lock cycle paying ≥12 | 15 | 18 |
| First empty within 30 followed by a paid ten-lock cycle | 6 | 11 |

All first-empty cycle labels resolve. Six matched tails have the label
on both arms, five only after the paired-fit move, and 13 on neither.
The first-move comparison covers six fresh, deliberately selected
disagreements. The positive H96 average and the weak within-root sign
replication describe this continuation sample. They do not establish a
ranking policy for the remaining roots or explain the earlier whole-game
decline when all choices used the paired-fit checkpoint.

## Reproduction

[Launcher](hybrid_recovery_forks.py) · [Timed H96 traces](hybrid_recovery_forks_fresh96_01.json) ·
[Independent replay](hybrid_recovery_forks_fresh96_verified01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10/x86_64-e1158b6d734ca38e9569bf997221cb401789daf2ead27923108c78469513fd1a
H=1fe4847b5d08e3779dfd5715289382cbee905cd4069ad6164b5f4332b56f10e6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/fork_projection_fresh512_08.json" /tmp/qtris-hybrid-recovery-h96.json \
  --run --horizon 96 --limit 8 --tails 4 --reference "$D/hybrid_recovery_forks_fresh32_01.json" \
  --guard-library "$B/visible_survival.so" --guard-sha256 "$H"
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/fork_projection_fresh512_08.json" "$D/hybrid_recovery_forks_fresh96_01.json" \
  --verify --reference "$D/hybrid_recovery_forks_fresh32_01.json"
```
