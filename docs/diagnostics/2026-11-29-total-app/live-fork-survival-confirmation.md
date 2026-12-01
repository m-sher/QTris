# Fresh zero-garbage survival confirmation

The credit-weighted fit and selected checkpoint play 16 new paired
512-lock games. The reset seeds use offsets 16–31 of the existing
hash sequence. The frozen plan checked all 16 against 72 distinct
seeds from 15 training, held-out, pressure and prior gameplay
inputs. It pins the checkpoint fingerprints, the runner and the
alternating arm order. [Prescoring plan](live_fork_survival_confirm512_16_plan.json)

Both arms use the live closed2649 profile at zero garbage, with
256 simulations, 16 leaves per round and a serialized key deadline of
100 ms. The runner waits for the fallback worker before switching
the score projection. All other model tensors are identical.

The prior eight-seed fresh panel had eight survivors for the credit
fit and seven for selected. The two same-seed repeats showed that
the fit could still die on that earlier failure seed. The present
panel uses fresh reset seeds. A completed game receives its
payable terminal B2B bank. A death forfeits that bank, and a
controller stop before the cap is marked censored. The paired credit
comparison excludes any censored pair and reports its denominator.
[Original fresh study](live-fork-policy-projection.md) · [Seed challenges](live-fork-survival-replication.md)

## Independent confirmation

| Arm | Capped games | Played locks | Generated attack | Payable bank | APP | Perfect clears | Longest decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected | 16 / 16 | 8,192 | 6,718 | 2,181 | 1.08630 | 307 | 94.79 ms |
| Credit-weighted | 16 / 16 | 8,192 | 6,756 | 2,165 | 1.08899 | 333 | 95.11 ms |

All 16,384 played keys passed independent replay. Both arms had
zero deaths, B2B breaks, censors and deadline misses. The fit won
eight pairs and lost eight. Its advantage was 22 credits in
8,192 scheduled locks, or +0.00269 APP, with a paired 95% seed
interval of [−0.01318, +0.01880].
[Raw games](live_fork_survival_confirm512_16.json) · [Replay audit](live_fork_survival_confirm512_16_verified.json)

The matched-cohort gallery record shows the credit fit on seed
18202902, with 441 attack and 140 payable in 512 locks for
1.13477 APP. All 512 gallery frames match the raw keys, board,
pieces and scores.
[Gallery replay](../../../src/qtris/demo/best_replays/aac183a375d9e7742c32325d.json.gz)

## Pooled clean reset evidence

| Sample and arm | Capped games | Played locks | Generated attack | Payable bank | APP per played lock | Credit per scheduled lock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean24 selected | 23 / 24 | 11,909 | 9,705 | 3,138 | 1.07843 | 1.04517 |
| Clean24 credit-weighted | 24 / 24 | 12,288 | 10,059 | 3,250 | 1.08309 | 1.08309 |
| Jointly completed selected | 23 / 23 | 11,776 | 9,648 | 3,138 | 1.08577 | 1.08577 |
| Jointly completed credit-weighted | 23 / 23 | 11,776 | 9,631 | 3,115 | 1.08237 | 1.08237 |

The pool is the original eight plus the new 16 fresh reset pairs.
The fit wins on 13 seeds and loses on 11. It gains 466 credits
over 12,288 scheduled locks, with an interval of
[−0.01335, +0.12728] APP. The only discordant survival seed is
626294333 from the original eight. Its fit arm supplies +506 of
those credits. One discordant pair gives a two-sided exact
survival sign-test p-value of 1. On the 23 jointly completed
seeds the fit loses 40 credits, or −0.00340 APP with an interval
of [−0.01681, +0.01011].
[Pooled audit and per-seed gains](live_fork_survival_confirm512_pooled24_verified.json)

The selected checkpoint remains the recommended demo model.
The fresh confirmation observed equal survival and a small,
uncertain APP change. The pressure panel has a deadline censor,
and the challenge runs repeat known failure seeds. Both are
reported separately from the clean reset pool.
[Pressure test](live-fork-pressure.md) · [Repeated seed challenges](live-fork-survival-replication.md)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$D/fresh_fork_projection.py" \
  checkpoints/survival_live_fork_credit_01 "$B/confirm512_rerun.json" \
  --count 16 --seed-offset 16 --cap 512 --first-arm selected
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python \
  "$D/verify_live_fork_survival_panel.py" \
  "$D/live_fork_survival_confirm512_16_plan.json" \
  "$B/confirm512_rerun.json" "$B/confirm512_verified_rerun.json" \
  --prior "$D/live_fork_weighted_fresh512_08.json"
```
