# All-reveal fourth placements after three book locks

The confirmation traces contain 343 arm-specific positions after three
locks from a mature empty seam where the original book gives less than
100% chance of a twelve-credit return within ten locks. The active piece,
hold and next five pieces are visible. The seventh raw piece enters preview
after the fourth lock. Each oracle candidate fixes the fourth placement
across every next reveal allowed by the public bag remainder, then searches
the six now-known locks for each reveal. Cycle credit is realized attack
plus the payable bank change since the seam. All evaluated placements
preserve B2B and all certified continuations finish empty.
[Source trajectories](../live_fork_survival_confirm512_16.json) ·
[Book assessments](public_cycle_departures01.json)

The initial pass used the first two positive-but-partial roots per seed and
arm. One root in each arm had a strict improvement over the factual placement.
Mean coverage went from 43.155% to 44.405% in selected and from 45.677% to
46.927% in paired fit. Across its 64 roots, the native enumeration produced
3,351 distinct first placements and 15,259 placement × reveal branches.
[Limited oracle receipt](partial_root_certificates01.json.gz)

The expanded pass takes every root below full book coverage. The table gives
equal-root means. A strict win requires more certified reveals than the
factual action's upper bound. A universal win also requires a certificate
for every possible reveal.

| Source arm | Book coverage | Roots | Factual coverage | Best coverage | Strict wins | Universal wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Selected | Partial | 91 | 39.359% | 41.941% | 6 | 5 |
| Selected | Zero | 66 | 2.237% | 13.474% | 17 | 3 |
| Paired fit | Partial | 128 | 40.999% | 45.264% | 12 | 8 |
| Paired fit | Zero | 58 | 6.034% | 19.384% | 17 | 5 |

The independent checker reconstructed all root memberships and public bag
options, matched all 17,310 native first-placement classes by board, held
piece and scored effect, and replayed every certified seven-lock sequence
against scalar movement and scoring. All 72,805 branches resolved under
the 150 ms per-branch solver budget. Of these, 1,029 were certified, 1,806
finished below the target and 69,970 had no completion in the solver's
move universe. The check reproduced the oracle's coverage and tie-break
for the proposed first action. Offline absence is relative to the strict
solver's placement and key limits.
[Expanded oracle receipt](partial_root_certificates_all01.json.gz) ·
[Independent audit](partial_root_certificates_verified01.json)

## Frozen H48 cohort

Of the 52 strict wins, 21 arm rows have all-reveal certificates. Three
cross-arm duplicates have the same seed, lock, board, occupied hold,
visible raw pieces, bag remainder, combo, sunk credit and complete
oracle receipt. The selected source represents each of those geometries.
Two duplicates carry different starting banks, 101 versus 103 at
1196208256/389 and 128 versus 130 at 18202902/479. Exact banks are restored
and matched within each retained pair. Deduplication gives 18 roots.
At 14 roots the stored branches use one common sequence of played
tetromino types and movement keys after simulating the hold swaps and
stripping the hold key. Reserve identity can differ. A split among the
stored witnesses leaves open whether another common path exists.

Starting at locks 479 and 499 would cross the 512-lock cap by H48. This
leaves 16 roots from nine seeds, including 13 with a common typed path.
On these roots all 55 possible reveals have certificates after the proposed
move and 19 have certificates after the factual move. The factual rate is
31.875% averaging roots equally, 33.272% averaging seeds equally, and
34.545% pooling reveals. The all-reveal cohort shares two physical seeds
with the earlier H48 study. It shares zero exact roots and zero sampled
future tapes.

Each root uses its actual historical prefix. A fresh RNG domain fixes one
lawful continuation for each possible seventh draw, with both arms seeing
the same six initial pieces and the same future. The actual historical
seventh draw does not decide the first placement. The factual arm forces
the archived keys. The proposed arm forces the best recorded first
placement. In both arms a certificate is followed only after its reveal
appears in public preview. An arm without a certificate resumes the
selected closed2649 attention and MCTS immediately. Both arms resume that
same controller after any certificate. Private planner attempts and
search caches are reset in both arms.

CPU preflight checked 34,650 historical locks and 554 forced locks
across 110 arms. It verified the public root before installing the future,
checked that installation did not change the observation, and replayed
all 74 matching certificates to an empty board with the certified
credit. These checks establish admission and immediate cycle credit.
H48 survivorship, timing, realized attack and payable bank require the
separate live run. The cohort selects for oracle opportunity and
supports conditional comparisons at those roots. A from-reset win rate,
an online selection latency and downstream performance remain unmeasured.
[Frozen plan](../departure_universal_forks48_plan01.json) ·
[CPU preflight](../departure_universal_forks48_smoke01.json) ·
[Earlier H48 study](../departure-contingency-forks.md)

## Reproduction

The [physical terminal index build](terminal-index-search.md) supplies
the guarded six-row solver and table. Fresh paths keep the frozen
evidence available.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research/terminal-reproduction
R="$B/partial_root_reproduction"
S="$D/live_fork_survival_confirm512_16.json"
G="$P/public_cycle_departures01.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
mkdir "$R"
uv run --no-sync python "$P/partial_root_certificates.py" "$S" "$G" \
  "$B" "$B/stream6.so" "$B/physical6-b22.bin" "$R/limited.json.gz"
uv run --no-sync python "$P/partial_root_certificates.py" "$S" "$G" \
  "$B" "$B/stream6.so" "$B/physical6-b22.bin" "$R/all.json.gz" --include-zero --per-seed 0
uv run --no-sync python "$P/verify_partial_root_certificates.py" "$S" "$G" \
  "$R/audit.json" "$P/partial_root_certificates01.json.gz" "$P/partial_root_certificates_all01.json.gz"
uv run --no-sync python "$D/departure_contingency_forks.py" prepare "$S" \
  "$P/partial_root_certificates_all01.json.gz" "$R/plan.json"
uv run --no-sync python "$D/departure_contingency_forks.py" smoke "$S" \
  "$P/partial_root_certificates_all01.json.gz" "$R/plan.json" "$R/smoke.json"
```
