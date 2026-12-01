# Fresh 512-lock packet-pressure confirmation

Eight newly registered seeds pair selected closed2649 with the same
controller and the original emergency-surge diagnostic enabled. Each arm
restarts the real game and planner. The 512-lock horizon, 15% uniform
one-to-four-row pressure and 100 ms end-to-end key deadline are fixed.
The two arms share each seed's piece and pressure streams. Arm order
alternates and the plan excludes the earlier pressure and registered
zero-pressure cohorts. It uses the same selected checkpoint and the
unchanged two-row, 40% H24 public intervention rule.

The 192-lock pilot had eight survivors per arm and zero interventions.
Its ordinary decisions varied between timed runs. This independent
long panel tests pressure durability and measures how often the opt-in
actually spends. It retains all original deaths and censors, and
reports generated attack, payable bank, played and scheduled locks,
serialized timing, and every verified activation. Death forfeits the
bank. A deadline or no-key stop censors horizon credit. An arm with
zero activations provides data on ordinary pressured play, with no
causal test of the emergency spend.
[192-lock results](pressure-surge-live.md) ·
[Frozen long plan](pressure_surge_live512_plan01.json)

## Results

| Measure | Selected control | Opt-in |
| --- | ---: | ---: |
| Survived / died / censored | 4 / 4 / 0 | 4 / 4 / 0 |
| Played / scheduled locks | 3,536 / 4,096 | 3,375 / 4,096 |
| Generated attack | 3,736 | 3,554 |
| Payable terminal bank | 341 | 368 |
| Bank forfeited at death | 256 | 222 |
| Credit per played lock | 1.15300 | 1.16207 |
| Credit per scheduled lock | 0.99536 | 0.95752 |
| Breaks / realized surge attack | 5 / 411 | 10 / 351 |
| Emergency-rule activations | 0 | 4 |
| Serialized p95 / maximum | 82.73 / 87.65 ms | 82.75 / 88.67 ms |

The scalar ledger checked every one of the 6,911 played keys and 2,890
shared arrivals. Both arms missed zero deadlines. The opt-in arm
played 161 fewer locks and finished with 155 fewer credits, while the
same number of games survived. Every pair had diverged on an ordinary
placement before any intervention. The four safely played emergency
spends and their eventual games were:

| Seed / lock | Chosen H24 | Best safe keep height | Spend height | Holes, chosen → spend | Bank released | First generated attack | Game outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 59770223 / 127 | 0.50854 | 22 | 19 | 16 → 16 | 36 | 39 | Death at 149 |
| 1495475689 / 265 | 0.53489 | 21 | 19 | 21 → 13 | 67 | 69 | Survived 512 |
| 882063992 / 127 | 0.44670 | 20 | 18 | 15 → 15 | 32 | 34 | Survived 512 |
| 1360519013 / 333 | 0.41587 | 26 | 24 | 15 → 13 | 95 | 97 | Death at 391 |

The first physical divergences at those seeds were locks 30, 61, 33
and 37. From-reset outcomes measure the whole timed policies. They leave
the spending effect at any identical starting position unresolved.
[Matched continuations at all four activations](pressure-surge-activated.md)

Seed `1401139080` established the 512-lock individual record for this
pressure law with 495 generated attack plus 157 payable bank in 512
locks, or 1.27344 APP. This replay had zero breaks and zero emergency
spends. Separate 192-lock records continue to apply to that horizon.
[Played panel](pressure_surge_live512_08.json) ·
[Independent keys](pressure_surge_live512_08_verified.json) ·
[Individual pressure replay](../../../src/qtris/demo/best_replays/06418d8f80435cca2f3b2857.json.gz)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_live.py" \
  plan "$D/pressure_surge_live512_plan01.json" --cap 512
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/pressure_surge_live.py" \
  run "$D/pressure_surge_live512_plan01.json" "$D/pressure_surge_live512_08.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_live.py" \
  verify "$D/pressure_surge_live512_plan01.json" "$D/pressure_surge_live512_08.json" \
  "$D/pressure_surge_live512_08_verified.json"
```
