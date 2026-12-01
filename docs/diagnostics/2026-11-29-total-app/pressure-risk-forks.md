# Matched pressure forks for lower raw-risk actions

Overriding the selected action with the lower raw-H24-risk alternative
increased deaths from 10 to 13 across 28 matched H24 worlds. At H48, deaths
increased from 9 to 15 across the 24 worlds scheduled that far. The
equal-budget native reconstruction excluded the alternative from the final
propagated gate at every root. This panel measures forced overrides.

## Frozen screen and admission

The selected arm of the verified fresh08 15% uniform-packet panel had
969 ordinary neural choices. Of those, 141 had raw H24 risk at least 20%.
The active-bank and scheduled-horizon requirements removed 46. Four more
had no distinct preserving and immediately surviving option with a native
root slot. The frozen 91-root screen contained 3,166 such alternatives.
Twenty-seven roots offered a raw risk reduction of at least five percentage
points. The fixed hash rule retained one root per qualifying seed, four
discovery seeds and three confirmation seeds. The screen used public
observations and executed keys. Eventual deaths and scores did not enter
root or action selection.

The CPU check compared public and native placements by physical footprint,
hold and spin. Both forced actions at each retained root were preserving
and survived the immediate lock for all publicly compatible packet holes.
All seven pairs had unique native matches. The alternate on seed 842049079
lock 116 matched native slot 8 by normalized footprint and spin across
different descriptors. [Frozen cohort](pressure_risk_alternatives01.json)

The separate native check restored each original public determinization and
read eligibility at the exact archived budget of 128–256 simulations.
All seven searches reproduced the archived winner. Every alternative had
at least seven visits and failed the final propagated gate. Two received
more visits than the chosen action before gating. The shared hard admission
establishes an executable first move. Longer-horizon safety remains the
outcome under test. [Native gate replay](pressure_risk_gate01.json)

## Paired continuations

Each root used four new conditional seven-bag tapes and four pressure
tapes. The branches shared the tape and the resampled holes of already
pending packets. The original prefix established the board, bank, combo,
reveal history and packet lengths. The selected closed2649 controller ran
both branches after their forced first move. Seed 278741755 lock 158 was
scheduled for H32 because of the original game cap. Its four pairs are
outside the H48 comparison. All scheduled endpoints resolved without a
deadline or missing-key stop.

| Horizon and split | Pairs | Deaths, chosen → alternative | Realized attack, chosen → alternative | Payable bank, chosen → alternative |
| --- | ---: | ---: | ---: | ---: |
| H24 discovery | 16 | 9 → 8 | 210 → 335 | 68 → 22 |
| H24 confirmation | 12 | 1 → 5 | 306 → 290 | 172 → 132 |
| H32 discovery | 16 | 10 → 9 | 247 → 374 | 79 → 21 |
| H32 confirmation | 12 | 1 → 5 | 387 → 340 | 185 → 144 |
| H48 discovery | 12 | 8 → 10 | 238 → 153 | 40 → 18 |
| H48 confirmation | 12 | 1 → 5 | 613 → 454 | 153 → 173 |

At H24, five worlds survived only with the chosen move and two survived
only with the alternate. Both alternate-only survivors came from the
H32-scheduled discovery seed. In confirmation, the four additional deaths
came from two seeds. At H48, six worlds across four seeds survived only
with the chosen move and zero survived only with the alternate. Dead
branches forfeited their bank. The H48 attack and payable totals were
851 + 193 for chosen and 607 + 191 for alternate.

The CPU verifier rebuilt the exact public roots, verified both forced
actions against every possible hole, and matched the draw, pressure and
pending-hole tapes. Scalar accounting and the game core agreed over 4,872
historical prefix locks and 1,656 continuation locks. The maximum decision
through key serialization was 83.74 ms. The sample has seven physical
seeds, with one root per seed. Its results apply to these forced overrides
and leave within-gate risk ranking untested.
[Raw traces](pressure_risk_forks48_01.json) · [Independent replay and per-seed endpoints](pressure_risk_forks48_verified01.json)

## Reproduction

The CPU replay uses the fixed source, frozen cohort and timed receipt.

```sh
D=docs/diagnostics/2026-11-29-total-app
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/verify_pressure_risk_forks.py" \
  "$D/live_fork_pressure15_fresh08.json" "$D/pressure_risk_alternatives01.json" \
  "$D/pressure_risk_forks48_01.json" /tmp/qtris-pressure-risk-forks-verified.json
```
