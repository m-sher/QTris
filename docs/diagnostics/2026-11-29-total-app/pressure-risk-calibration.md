# Executed-action risk calibration under 15% packet pressure

The sample contains all 2,286 executed decisions in the paired fresh08
pressure panel. It includes five deaths in each arm and one selected-arm
deadline stop. The two controllers used the same death head. Their
policy projections could choose different actions and produce different
future states. This study evaluates the selected checkpoint's forecasts
against each arm's observed consequences. [Matched pressure panel](live-fork-pressure.md)

## Public observations and outcome masks

The sampler reconstructs the planner-visible board from its bottom 24
rows, the public counters and the previously committed keys. It packs
the production attention inputs and identifies the exact executed slot
among the public legal candidates. Every observed lock has a usable
slot. It freezes the input tensors and their hash before loading the
selected checkpoint. Neither pressure holes that have yet to land nor
future bag draws enter inference.

The H6, H12 and H24 targets include the chosen lock. A death makes
all greater horizons positive. A surviving cap or deadline stop leaves
unobserved horizons censored. The ordinary group uses locks that
returned an attention prior or a completed MCTS choice. Off-network
book, fallback and forced-loss choices are reported separately. All ten
states in which every legal move was publicly certain to die were the
final forced-loss locks, outside the ordinary group.

| Horizon | All observed locks | All observed deaths | Ordinary observed locks | Ordinary observed deaths |
| --- | ---: | ---: | ---: | ---: |
| 6 | 2,256 | 60 | 2,150 | 47 |
| 12 | 2,220 | 120 | 2,114 | 106 |
| 24 | 2,148 | 240 | 2,049 | 224 |

The calibration gap compares mean forecast with observed frequency. Its
interval resamples the eight matched seeds, keeping their complete
action histories together. Height uses the exact public reconstruction.
Pending garbage uses the visible total. AUC compares the head and these
two simple signals across executed actions. The results describe
forecasts under the observed continuations. Ranking alternative first
moves would require separate action and outcome data.

## Calibration on ordinary choices

| Horizon | Mean forecast | Observed death | Brier | Head AUC | Height AUC | Pending AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1.61% | 2.19% | 0.0142 | 0.951 | 0.930 | 0.559 |
| 12 | 4.11% | 5.01% | 0.0329 | 0.907 | 0.891 | 0.519 |
| 24 | 10.50% | 10.93% | 0.0680 | 0.870 | 0.857 | 0.529 |

The equal-seed calibration gap intervals in percentage points are
[−1.51, +0.19] at H6, [−3.26, +0.81] at H12, and [−5.79, +3.32] at
H24. At H24 the selected arm forecast 10.86% against 12.35% observed.
The paired arm forecast 10.22% against 9.81% observed. Both sets of
forecasts come from the selected head.

The aggregate gap combines overestimates at intermediate heights and
underestimates closer to the ceiling. With zero pending rows, the H24
forecast and observed frequencies were 3.18% and 2.85% below height 12,
10.32% and 6.42% at heights 12–17, 25.73% and 36.28% at 18–23, and
62.58% and 79.49% at 24 or higher. Of 215 H24 forecasts between 20% and
40%, the mean was 27.83% and 42.33% of outcomes were deaths. Of 56
forecasts between 40% and 70%, the mean was 51.50% and 71.43% were deaths.

Every fatal episode had an ordinary H24 forecast of at least 10%
between 14 and 24 locks before death. The median forecast on ordinary
actions with 2–3 locks left was 63.26%, and all 19 such actions crossed
10%. Public certainty appeared only on the final forced-loss lock.
Across all observed ordinary H24 outcomes, the 10% threshold flagged
679 actions. Of those, 187 died within 24 locks and 492 survived that
window. The threshold detected 83.5% of observed H24 deaths. Each
forecast scores an executed move at its own state, so this analysis
supports early warning without measuring whether a different move
would improve survival.

[Metrics by seed, arm, height and pending rows](pressure_risk_calibration01.json) ·
[Selected head cumulative forecasts](pressure_risk_curves01.npz)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_risk_sample.py" \
  "$D/live_fork_pressure15_fresh08.json" "$B/pressure_risk_sample01.npz"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python \
  "$D/pressure_risk_calibration.py" score "$B/pressure_risk_sample01.npz" \
  /tmp/qtris-pressure-risk-curves.npz
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_risk_calibration.py" \
  summarize "$B/pressure_risk_sample01.npz" "$D/pressure_risk_curves01.npz" \
  /tmp/qtris-pressure-risk-calibration.json
```
