# A five-lock exit from an active PC10

The active PC10 could switch to a preserving empty exit at lock five
in five of 112 successful cycles. All five exits were already
detectable at the original empty entry. Taking the first available
exit earned 0.8 more stock-adjusted credit at the early endpoint,
then lost 2.15 over the following 40-lock comparison. The evidence
weighs against automatically preempting an active PC10.

## Exact census

The sources are the [development trace](../public_finish_retile_closed2649_dev08.json)
and the [replication trace](../public_finish_retile_closed2649_rep08.json).
Their hashes match the [independent closed2649 verification](../public_finish_retile_closed2649_pooled16_verified.json).
There were 82 mature successful attempts and 30 cold, with 64 cycles
in development and 48 in replication. The recorded ten-lock
completions include five later repaired attempts. An independent
replay reconstructed all public roots, bank history and raw draw
cursors from the original keys. Of 448 depth observations, 443 still
selected a typed PC10 follow. The other five were already taking
a repair at depth four.

The matched native ColumnPC library exhaustively optimized each
preserving suffix from the observed board, requiring empty after
`5 − depth` locks. It independently solved all 112 complete empty
entries at five locks, and the [compiled PC5 book](empty_pc5_book01.json)
was queried on the same public input. The smallest possible new
empty-to-empty interval is five locks because each placement adds
four cells and each row removes ten. With occupied hold a five-lock
plan consumes five raw pieces. Filling an empty hold can consume
one extra piece only once. Thus the six pieces visible at the
original entry suffice for every later known-order exit. The scan
checks this identity for every depth, including both hold paths.

| Observed depth | Still choosing PC10 | Cold short finishes | Mature short finishes |
| --- | ---: | ---: | ---: |
| 1 | 112 | 2 | 3 |
| 2 | 112 | 1 | 1 |
| 3 | 112 | 0 | 0 |
| 4 | 107 | 0 | 0 |

The seven depth certificates describe five distinct cycles. Every
entry in this group supports the same best five-lock credit in the
native solver and in the compiled book. One more entry, seed 710661980
at lock 56, supports a seven-credit PC5 but loses that possibility
after the recorded first placement. Thus the later test exposes
zero new supplies and has less coverage than entry. There were no
search timeouts. Median and maximum occupied scan times were under
0.020 ms and 2.26 ms respectively in the single-core diagnostic.
The 30 locks of the six independent entry routes and all 35 locks
of the combined factual-prefix and short-suffix witnesses passed
game-core playback and independent scoring.

The factual controller generated zero attack before lock five at
the seven feasible interior decisions and retained 20 board cells.
The immediate PC5 recorded six credits in one cycle and seven in
the other four, returning empty. Valuing the factual stock at 0.3
credit per cell leaves a tie for the six-credit cycle and +1 for
the others. Four of five would reduce completed-cycle pace if the
PC5 rate were repeated in place of the recorded PC10. Seed 262819406
at entry lock 151 is the exception, with seven over five versus
13 over ten.

## What the older entry gate declined

The [certified PC5 gate](../certified_pc5.py) requires B2B at least
four and an exact native PC10 forecast. It then compares the PC5
credit to all expected attempted PC10 credit, including forecast
branches that give up early. For the four feasible mature entries
in closed2649, all four recorded forecasts meet the exact-forecast
condition and the total-credit condition would decline all four.
Three of the four PC5s would earn more per attempted lock than the
forecast. The two feasible cold entries are excluded by maturity,
and one of these beats the PC10 forecast per attempted lock.

| Seed and entry | PC5 credit | Forecast PC10 credit | Forecast credit per attempted lock | Recorded successful PC10 |
| --- | ---: | ---: | ---: | ---: |
| 1975973 at 11, cold | 6 | 14.625 | 1.463 | 13 |
| 915569661 at 126 | 7 | 7.267 | 1.032 | 16 |
| 1956974593 at 61 | 7 | 13.381 | 1.441 | 16 |
| 710661980 at 56 | 7 | 7.648 | 1.035 | 13 |
| 1988729525 at 11, cold | 7 | 12.458 | 1.283 | 15 |
| 262819406 at 151 | 7 | 12.125 | 1.249 | 13 |

The [actual earlier PC5-enabled fresh games](../public_certified_pc5_fresh08_01.json)
had two supported positions among 66 observed entry queries with five
played locks available. The gate played one PC5 and declined the
other at seed 1277471072 lock 46. The declined PC5 offered seven over
five, above the forecast's 1.132 per attempted lock, while forecast
total credit was 9.667. All four [preselected legacy forks](../public_certified_pc5_forks_01.json)
played their initial PC5. These observed admissions are kept separate
from applying the static gate to the closed2649 traces.

## Matched continuations

The first feasible interior root from each of the five cycles was
played against an exact public replanner continuing the already
active closed2649 route. Each root used four matched lawful future
tapes consistent with the six displayed pieces and public bag phase.
The control reproduced the recorded first physical follow in all
20 trials and reached empty on schedule in 17. The short arm
completed all 20 certificates after four locks and returned empty
11 more times than the control across the 40-lock window.
After a route completed or lost its empty proof, both arms used
the same closed2649 entry policy on empty boards and native scalar
preserving fallback otherwise. Each arm reached all endpoints.
Independent geometry, scorer and game-core replay agreed on all
1,600 executed locks.

| Locks after short-exit decision | Earned credit difference | Ending stock difference | Stock-adjusted credit difference |
| --- | ---: | ---: | ---: |
| 4 | +6.80 | −20.0 cells | +0.80 (+0.40, +1.00) |
| 9, original PC10 due | −5.90 | +15.5 cells | −1.25 (−2.40, −0.10) |
| 20 | −2.30 | +4.5 cells | −0.95 (−1.35, −0.55) |
| 40 | +0.40 | −8.5 cells | −2.15 (−3.50, −1.30) |

At 40 locks generated attack rose 0.85 and payable-bank growth
fell 0.45. Raw credit's 95% interval is −12.45 to +16.45.
The stock-adjusted measure uses 0.3 credit per remaining cell,
as in the earlier paired boundary analyses. Its 40-lock mean
is negative for all five source roots. The intervals resample five
source seed clusters. These results describe the available physical
opportunities in successful recorded cycles and the common offline
continuation. They do not estimate preemption on failed PC10s or
under the live neural fallback.

## Reproduction

[Scan](pc10_early_pc5.py) · [Scan evidence](pc10_early_pc5_scan01.json) ·
[Earlier gate audit](pc10_early_pc5_scan_legacy01.json) ·
[Fork runner](pc10_early_pc5_forks.py) · [Fork results](pc10_early_pc5_forks01.json)

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
R=build/pc10/8e0234a8ed2213c6a361e603e3bbf6d1a843466565a1a99165f862dddb278158
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$P/pc10_early_pc5.py" \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_retile_closed2649_pooled16_verified.json" \
  "$R/column_pc_repair.so" "$P/empty_pc5_book01.json" /tmp/pc10-short-scan.json \
  --legacy "$D/public_certified_pc5_fresh08_01.json" "$D/public_certified_pc5_forks_01.json"
uv run --no-sync python "$P/pc10_early_pc5_forks.py" \
  /tmp/pc10-short-scan.json "$P/retro_capture192_book.json" \
  "$P/retro_closure_full01.json.gz" "$P/retro_retile_closed2649_01.json.gz" \
  "$B/retro_bellman_indexed.so" /tmp/pc10-short-forks.json
```
