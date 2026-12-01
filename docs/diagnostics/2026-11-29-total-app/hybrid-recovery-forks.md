# Fresh fallback forks under the live hybrid

The first moves chosen by the paired-fit checkpoint gained 31 raw credits
over 24 matched 32-lock tails. They gained 25 credits after adjusting for
ending stock. The mean adjusted gain was 1.04 credits per tail with a
six-seed bootstrap interval of [−0.54, +2.38]. The two arms each made
21 perfect clears. Five selected starts and seven paired-fit starts led
to a verified ten-lock PC cycle worth at least 12 credits.

## Matching and controller state

The [fresh from-reset panel](fork_projection_fresh512_08.json) ran both
checkpoint policies on eight seed-disjoint 512-lock games. This fork
uses the first distinct physical placement on each matching pair. It
checks the consumed raw cursor, the current hold and preview, exact
board, bank, combo, and the prior physical action history from reset.
It does not rematch after divergence. The selected and paired-fit
moves must both be ordinary MCTS, preserve a mature bank, and start
and end nonempty. Six seeds qualified. One other first disagreement
was at an empty book decision and one had an immature bank.

Both arms replay the selected trace's actual prefix through the game
and the fallback history tracker. At the source decision both hybrid
policies had already fallen through to normal MCTS. The book, short
finisher, and visible rescue leave no pending route at that cut. The
rerun starts those planner instances fresh and does not recreate the
source's deadline-dependent cache state. Two tested roots immediately
follow book or salvage moves, so the exact prefix and reconstruction of
the historical bank and preview are material to the test.

Each pair retains its six public pieces. The environment receives a
uniform permutation of the remaining unseen part of that bag, followed
by independently shuffled complete seven-bags. The two branches use
the exact same generated tape. Each plays its archived first key buffer
then resumes the same selected `survival_sold_pc18_distill_01` checkpoint
with closed2649, exploration 1.5, discount 0.97, 256 simulations and 16
leaves per round. The controller cap remains 512. The 32-lock diagnostic
includes the forced move. Its 100 ms serialized deadline applies to
every continuation decision. Arm order alternates across roots and
tails. The guard binary is pinned from the smoke pass.

## Matched outcomes

| Horizon | Generated attack difference | Net payable difference | Raw credit difference | Ending stock difference | Stock-adjusted difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | −7 | +6 | −1 | −60 cells | −19 |
| 16 | −14 | 0 | −14 | +60 cells | +4 |
| 32 | +31 | 0 | +31 | −20 cells | +25 |

Differences use paired-fit minus selected. At H32 the selected starts
earned 576 generated plus 188 net payable credits. The paired-fit starts
earned 607 plus 188. All 48 arms survived, preserved the bank, and met
every deadline. There was no forfeited bank. The maximum live decision
time was 88.02 ms. Game-core replay checked 4,056 prefix and branch keys,
and scalar replay independently checked all 1,536 branch keys.

Disjoint even and odd tail halves agree on five of six seed-level signs
for H32 stock-adjusted value. Over locks 9–32 they agree on all five
decisive signs, with one tie in a half. The seed-stratified raw H32
interval is [−0.25, +2.58] credits per tail. These signs describe repeated
bags at six selected roots. The checkpoint changed all subsequent
decisions in the original from-reset experiment, where its 4,096-lock
credit fell from 4,416 to 4,377. The one-move forks measure a different
intervention and provide no deployment result or new training fit.

| Observed PC outcome at H32 | Selected first move | Paired-fit first move |
| --- | ---: | ---: |
| Tails reaching empty | 11 / 24 | 12 / 24 |
| Physical perfect clears | 21 | 21 |
| Empty ends from the short finisher | 11 | 12 |
| Empty ends from the warm graph or repair | 10 | 9 |
| Audited ≥12 ten-lock cycle | 5 | 7 |
| First-empty cycle target censored | 2 | 3 |

The target only counts a first empty in the next 30 locks followed by
another empty exactly ten locks later with no earlier empty and at least
12 credits. Nineteen matched pairs resolve both targets. Four have a
positive label on both arms, one on selected alone, and three on paired-fit
alone. Empty recovery and the ten-lock scoring target are recorded
separately. A late empty may leave too little observation to score the
next cycle in a 32-lock receipt.

## Reproduction

[Launcher](hybrid_recovery_forks.py) · [Timed traces](hybrid_recovery_forks_fresh32_01.json) ·
[Independent replay and paired analysis](hybrid_recovery_forks_fresh32_verified01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10/x86_64-e1158b6d734ca38e9569bf997221cb401789daf2ead27923108c78469513fd1a
H=1fe4847b5d08e3779dfd5715289382cbee905cd4069ad6164b5f4332b56f10e6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/fork_projection_fresh512_08.json" /tmp/qtris-hybrid-recovery-h32.json \
  --run --horizon 32 --limit 8 --tails 4 --guard-library "$B/visible_survival.so" --guard-sha256 "$H"
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/fork_projection_fresh512_08.json" "$D/hybrid_recovery_forks_fresh32_01.json" --verify
```

Omit `--run` for a CPU root census. `--cpu-smoke` also plays and checks
the forced keys and first synthetic reveal without loading TensorFlow.
Use `--limit 2 --tails 2` for the timed smoke.
