# Early surge under a high death forecast

Use the selected checkpoint's H24 forecast on the recorded action and the public
board to identify opportunities to spend a payable chain for immediate room.
The source is the existing eight-seed 15% pressure panel. This is exploratory
analysis of previously studied games. Neither the screen nor seed-level root
ranking inspects the subsequent moves, pressure, or game outcome.

Require an ordinary B2B-preserving decision with a forecast of at least 40%,
no queued garbage, at least a payable bank of four, and 32 scheduled locks
remaining. A surviving break must finish at least two rows lower than **every**
surviving preserve and leave at most as many enclosed holes as the recorded
preserve. Rank spends by ending height, holes, then shortest canonical key.
Choose one qualifying root per seed by a SHA-256 ranking of seed and lock.

Nine positions satisfied the starting conditions, six had a safe spend, and three
had a spend that met the geometry conditions. All three came from the same game.
The retained seed is 919737082, lock 37. The archived placement had a 72.9% H24
death forecast and left height 25 with 23 enclosed holes. The alternative spends
bank four, generates six attack, and leaves height 23 with 13 holes.

Play eight paired independent lawful piece and garbage continuations from the
frozen root, varying their order. Compare H24 deaths, 48-lock survival, generated
attack, payable terminal bank, and further breaks. All moves after the first use
the selected live controller. The eight continuations share a single initial
state, so this test measures local benefit only.

## Verified outcome

The first alternate press spent the full bank of four, generated six
attack, and survived in all eight worlds. The independent CPU screen
reproduced all three candidate sites and confirmed the frozen H24 risk
of 72.88%. At lock 37 there were five surviving native preserves and two
surviving native spends. The two-row improvement held against every
surviving preserve.

| Horizon | Survival, chosen → spend | Realized attack, chosen → spend | Payable bank, chosen → spend |
| --- | ---: | ---: | ---: |
| H24 | 1/8 → 4/8 | 48 → 140 | 0 → 5 |
| H32 | 0/8 → 3/8 | 48 → 162 | 0 → 5 |
| H48 | 0/8 → 3/8 | 48 → 207 | 0 → 23 |

At H24, four worlds survived only with the spend and one survived only
with the chosen action. At H48, three worlds survived only with the spend.
There were ten later breaks in the chosen arm and seven in the spend arm,
in addition to its eight forced first-lock spends. The clock peaked at
83.42 ms. All scheduled endpoints resolved. The replay verified 576
historical prefix locks, 305 continuation locks, and each shared conditional
piece and pressure tape. The evidence covers a single source seed and root.
[Frozen cohort](pressure_surge_cohort01.json) · [Paired continuations](pressure_surge_forks48_01.json) · [Independent replay](pressure_surge_forks48_verified01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/verify_pressure_risk_forks.py" \
  "$D/live_fork_pressure15_fresh08.json" "$D/pressure_surge_cohort01.json" \
  "$D/pressure_surge_forks48_01.json" /tmp/qtris-pressure-surge-audit.json \
  --sample "$B/pressure_risk_sample01.npz" --curves "$D/pressure_risk_curves01.npz"
```
