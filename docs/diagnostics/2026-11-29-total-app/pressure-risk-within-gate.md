# Lower-risk actions inside the final pressure search gate

This scan revisits all 91 preregistered selected-checkpoint pressure
roots. The roots had an active B2B chain, at least 32 scheduled locks
remaining, and a raw predicted 24-lock death risk of at least 0.20 on
the executed placement. The frozen plan records physical candidate
classes, public observations, search world hashes, committed
simulation counts and the original seed split.
[Frozen plan](pressure_risk_alternatives_plan01.json.gz)

The same checkpoint scores every planned alternate using the frozen
attention inputs. The lowest raw risk at each root is checked against
the original inference receipt. The search then restores the fully
recorded key prefix, rebuilds the public board, queue and packet
lengths, and verifies that the exact native class and public search
world agree. This uses the same archived-round eligibility check as
the earlier seven-root audit and cross-checks all seven saved
results. The wider scan reads every candidate's eligibility and
committed visits at the archived simulation count.

A candidate qualifies if it is a distinct, surviving, bank-preserving
action with exact public admission, at least 0.05 lower raw H24 risk
than the chosen action, an open final native gate and at least one
committed visit. The rerun must reproduce the archived publication
at the exact simulation count. Among qualifiers the original raw
risk ranking is retained. If one seed has several qualifying roots,
the original seed-specific hash order selects its first root. No
post-action returns enter this rule.
[Original risk inference and forks](pressure-risk-forks.md)

## Frozen census

| Split | Roots | Physical alternates | Visited | Final gate open | Raw risk falls by at least 0.05 | Met all conditions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 49 | 1,768 | 811 | 48 | 43 | 3 |
| Confirmation | 42 | 1,398 | 627 | 13 | 26 | 1 |
| Total | 91 | 3,166 | 1,438 | 61 | 69 | 4 |

All 91 roots reproduced the exact completed round and archived
publication. This includes 88 MCTS winners and three prior fallbacks.
The 69 lower-raw-risk actions appeared at 27 roots. All four
final-gate passes had positive visits. The seven original raw-minimum
overrides remained ineligible. Three of the four newly admitted roots
had an empty pending queue. The fourth had a two-row packet.

| Seed and lock | Split | Pending rows | Raw H24 before → after | Chosen / alternate visits | Alternate raw-risk rank |
| --- | --- | ---: | ---: | ---: | ---: |
| 465233029 / 37 | Discovery | 0 | 0.32527 → 0.27144 | 201 / 13 | 1 |
| 637671754 / 126 | Discovery | 0 | 0.86697 → 0.81163 | 50 / 4 | 1 |
| 1607311890 / 118 | Confirmation | 0 | 0.27091 → 0.19630 | 98 / 28 | 2 |
| 278741755 / 86 | Discovery | 2 | 0.24499 → 0.18227 | 43 / 18 | 2 |

[All search receipts](pressure_risk_within_gate01.json.gz) · [Frozen cohort](pressure_risk_within_gate_cohort01.json)

## Matched future worlds

Four lawful future bags and packet sequences per root were frozen
before gameplay under the independent domain
`qtris-within-gate-h24-v1`. The CPU freeze replays every prefix
and independently checks legality and B2B preservation for both
first keys under every possible pending hole column. Seed
1607311890 at lock 118 overlaps the earlier raw-risk study.
Its new bag and arrival tapes differ from all earlier tapes at
that root.
[Prospective world plan](pressure_risk_within_gate_worlds01.json)

## Matched outcomes

| Horizon | Chosen survived | Alternate survived | Chosen attack + payable bank | Alternate attack + payable bank | Alternate credit difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 locks | 10 / 16 | 10 / 16 | 325 + 216 | 262 + 238 | −41 |
| 32 locks | 10 / 16 | 9 / 16 | 460 + 169 | 359 + 221 | −49 |
| 48 locks | 9 / 16 | 7 / 16 | 568 + 169 | 533 + 123 | −81 |

All 16 pairs resolved at every horizon. The independent replay checked
983 played continuation locks and 2,904 repeated prefix locks, plus all
frozen bag and packet worlds. There were no deadline misses. The
longest serialized decision took 83.96 ms.

| Root | Chosen → alternate survivors at 48 | Alternate locks gained | Alternate credits gained |
| --- | ---: | ---: | ---: |
| 465233029 / 37 | 3 → 1 | −21 | −93 |
| 637671754 / 126 | 0 → 0 | 0 | 0 |
| 1607311890 / 118 | 3 → 3 | +30 | +23 |
| 278741755 / 86 | 3 → 3 | −28 | −11 |

At the single confirmation root both actions survive three of four
new worlds. The alternate earns 23 more credits across those worlds.
At the three discovery roots it costs 104 credits across 12 worlds,
and two fewer reach 48 locks. Lower raw risk inside the final gate
did not improve survival or credit in the combined sample. The four
roots give limited evidence about performance on other pressure
streams. There is no controller or checkpoint change.
[Raw forks](pressure_risk_within_gate_forks48_01.json) · [Independent replay](pressure_risk_within_gate_forks48_verified01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
S="$D/live_fork_pressure15_fresh08.json"
C="$D/pressure_risk_within_gate_cohort01.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$D/pressure_risk_sample.py" "$S" "$B/within_gate_sample_rerun.npz"
uv run --no-sync python "$D/pressure_risk_within_gate.py" \
  "$S" "$D/pressure_risk_alternatives_plan01.json.gz" \
  "$B/within_gate_sample_rerun.npz" "$D/pressure_risk_curves01.npz" \
  "$D/pressure_risk_alternatives01.json" "$D/pressure_risk_gate01.json" \
  "$B/within_gate_audit_rerun.json.gz" "$B/within_gate_cohort_rerun.json"
uv run --no-sync python "$D/pressure_risk_within_gate_forks.py" freeze \
  "$S" "$C" "$D/pressure_risk_forks48_01.json" "$B/within_gate_worlds_rerun.json"
uv run --no-sync python "$D/pressure_risk_within_gate_forks.py" run \
  "$S" "$C" "$B/within_gate_worlds_rerun.json" "$B/within_gate_forks_rerun.json"
uv run --no-sync python "$D/pressure_risk_within_gate_forks.py" verify \
  "$S" "$C" "$B/within_gate_worlds_rerun.json" "$B/within_gate_forks_rerun.json" \
  "$B/within_gate_forks_verified_rerun.json"
```
