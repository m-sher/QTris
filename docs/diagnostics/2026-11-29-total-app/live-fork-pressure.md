# Credit-weighted pressure test on eight fresh seeds

The selected and credit-weighted checkpoints play paired 192-lock
games using the live closed2649 pressure profile. At each lock a
packet arrives with probability 0.15, with one through four rows
chosen uniformly and a shared hole column. Both arms reset to the
same piece seed and use the same incoming packet sequence by lock.
The order alternates across the eight pairs. The plan pins the two
checkpoint fingerprints and derives its seeds from a new hash
domain, with no overlap with the 12 registered fit, validation,
pressure or gameplay inputs. [Frozen plan](live_fork_pressure15_fresh08_plan.json)

The controller sees the visible board, active piece, hold, five
previews and pending row count. It reconstructs public FIFO packet
lengths and samples hidden holes inside search. Both arms use exact
root admission, the same book, the same sampled-search settings, up
to 256 simulations and 16 leaves per round. The runner waits for the
previous search worker before assigning the next arm's policy kernel.
All other model tensors match the selected checkpoint.

The CPU-only smoke check matched all 1,536 scheduled draws to an
independent pressure generator and replayed 192 historical pressure
keys. In the live environment path, mutating the first packet's hole
left both players' public observations identical until the packet
pushed, when the different hole became visible in the board.
[Smoke receipt](live_fork_pressure15_fresh08_smoke.json)

## Primary results

| Arm | Played locks | Reached 192 | Deaths | Censored | Generated | Payable on resolved games | Cancelled | Uncancelled | B2B breaks | Perfect clears |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected | 1,022 | 2 | 5 | 1 | 937 | 113 | 100 | 837 | 4 | 1 |
| Credit-weighted | 1,264 | 3 | 5 | 0 | 1,224 | 152 | 134 | 1,090 | 5 | 1 |

The selected checkpoint censored on seed 115053949 after 125 locks.
Its next key call took 122.74 ms and was discarded. The credit fit
died at lock 100 on that seed. The censor stays in the primary ledger
with an unresolved bank. The credit fit's longest call was 84.02 ms.
Independent replay validates all 2,286 played locks and reconstructs
the two arms' FIFO queues, cancellations, actual pushes, scoring,
deaths and terminal banks.

Seven pairs resolved in both arms. Their combined generated attack
and payable bank were 794 + 113 for selected and 1,135 + 152 for
the credit fit. On those pairs the credit fit gained 380 credits,
or +0.28274 per scheduled lock, with a paired 95% seed interval of
[−0.03274, +0.63318]. Five pairs gained and two lost credit. The
two jointly completed games had +18 and −18 credits, so their net
difference was zero. The distinct played exposure includes early
deaths in both arms.

The selected checkpoint searched 190 pending-packet turns and the
credit fit searched 235. Neither arm broke B2B or died on a
positive-simulation pending-packet decision. Each made one perfect
clear and neither completed a book PC10. The first physical action
changed while a packet was pending in one of eight pairs.
[Raw gameplay](live_fork_pressure15_fresh08.json) · [Independent pressure replay](live_fork_pressure15_fresh08_verified.json)

## Reverse-order censor challenge

A separate repeat put selected first on 115053949. The selected
checkpoint died at lock 51 with 52 attack, and the credit fit died
at lock 45 with 47. Each broke B2B once and had a zero payable
bank. The 96 played locks passed the same independent replay.
There were no deadline misses, with a longest decision of
83.81 ms. This post hoc test leaves the primary result intact.
[Challenge plan](live_fork_pressure15_censor_reversal01_plan.json) · [Challenge replay audit](live_fork_pressure15_censor_reversal01_verified.json)

The best complete credit-fit game was seed 465233029, with
205 generated and 42 payable in 192 locks for 1.28646 APP.
The pressure gallery retained its existing 1.33854 individual
record. The demo checkpoint remains the selected parent.

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$D/live_fork_pressure.py" smoke \
  "$D/live_fork_pressure15_fresh08_plan.json" "$B/pressure_smoke_rerun.json"
uv run --no-sync python "$D/live_fork_pressure.py" run \
  "$D/live_fork_pressure15_fresh08_plan.json" "$B/pressure_live_rerun.json"
uv run --no-sync python "$D/live_fork_pressure.py" verify \
  "$D/live_fork_pressure15_fresh08_plan.json" "$B/pressure_live_rerun.json" \
  "$B/pressure_verified_rerun.json"
uv run --no-sync python "$D/live_fork_pressure_challenge.py" verify \
  "$D/live_fork_pressure15_fresh08_plan.json" "$D/live_fork_pressure15_fresh08.json" \
  "$D/live_fork_pressure15_censor_reversal01_plan.json" \
  "$D/live_fork_pressure15_censor_reversal01.json" \
  "$B/pressure_challenge_verified_rerun.json"
```
