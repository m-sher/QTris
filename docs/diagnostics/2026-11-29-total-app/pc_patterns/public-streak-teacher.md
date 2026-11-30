# Public setups learned from scored continuations

Across 32 development fallback roots, the bounded teacher found no
scoring-pair setup with higher stock-adjusted return than the incumbent
first move. It found two plausible switches in the replication roots.
On new lawful draws, those switches and the lightweight public ranker
both fell slightly short of the incumbent at 24 locks.

Earlier [setup search](../mcts-early-setups.md) found one changed-first
paid-combo improvement among 707 probes. The
[stock-adjusted fallback search](../retro-fallback-combos.md) found four
qualifying one-build roots across 332 with two known Ts, all without
combo uplift. This pilot permits two mixed clears instead of demanding
three consecutive ones, scores competing first moves under a shared
longer teacher horizon, and evaluates the learned choice on fresh
draws from different source seeds. The
[hybrid trace labels](../fallback-search-and-learning.md) imitate played
moves and do not compare such counterfactuals. The
[nonempty-surface study](../surface-margin.md) retained multiple
row counts and held-T states at five visible locks, with no downstream
public forks on its exported pairs.

## Pilot protocol

The cohort uses 64 deterministic natural roots, four per trace seed and
32 per panel. Each root is a nonempty mature ordinary MCTS decision
with occupied hold in verified zero-garbage closed2649. Development
fits a public action ranker and replication stays seed-disjoint.
Cohort selection uses no later piece, score, or streak data.

The public shortlist includes the recorded MCTS outcome and preserving
nonclearing alternatives proposed by shape and one-clear readiness.
Four independently generated legal tapes give the offline teacher eight
known placements. Each candidate, including the incumbent, has the same
candidate-specific beam budget. The first unseen piece can enter the
search at placement seven. Streak certificates use two difficult
clears by placements three through six with at most one intervening
nonclear and at least three credits per cleared row between the two.
Every search trajectory stays nonempty. A terminal witness needs at
least two cleared rows, at most two extra holes, and height at most the
larger of seven and two over the starting height. This permits mixed
clear timings and measures a productive setup without an empty-board
handback. Positive labels require certified streaks in at least three
worlds and compare against the best unconstrained incumbent paths on
the same tapes. Beam failure establishes no impossibility.

The lightweight student fits public before- and after-placement
geometry, current and shown piece inventory, and the immediate
placement and next-clear effects. Only the offline target generator
receives hidden tape suffixes, and even there each first action is
held fixed across worlds. The student and the oracle choose before
evaluation tapes are generated. The primary replication comparison
plays one selected first action followed by the same deterministic,
B2B-preserving, zero-garbage continuation. It reports generated attack,
payable-bank change, ending material, and stock-adjusted credit at 8
and 24 locks. Held-out paths get four shared lawful tapes, independent
of the teacher tapes. Independent movement and scoring and game-core
key playback check both teacher witnesses and matched evaluation.

## Candidate coverage and held-out play

The census had 644 development and 712 replication roots. Initial
teacher coverage of the incumbent's legal H8 endpoint across all four
worlds was 43 of 64 sampled roots. The same-width recovery distributed
each beam across zero, one, and at least two cleared rows before
filling spare slots by its normal rank. That raised coverage to 57 of
64, and comparable alternative labels from 100 to 202. It directly
tested whether initially missing endpoints were causing label scarcity.

| Search | Baseline covered on all four worlds | Development roots with a four-world alternative pair | Replication roots with a four-world alternative pair | Profitable pair switches at >0.25 credit, dev / rep |
| --- | ---: | ---: | ---: | ---: |
| Original beam | 43 / 64 | 10 / 32 | 8 / 32 | 0 / 1 |
| Cleared-row strata | 57 / 64 | 9 / 32 | 6 / 32 | 0 / 2 |

The recovered teacher switched at seed 710661980 lock 37 and
487023596 lock 168, with H8 hindsight margins of +2.0 and +0.5.
Its comparison fixes each initial action across the four teacher
tapes. The later branch can use the full tape. The public ranker
fits a ridge regression on candidate feature differences, with
zero or negative gains for alternatives failing the scoring-pair
gate. It extrapolated to 11 switches in replication despite
having zero positive development targets. These switches supply
an evaluation of the fit, with no evidence of learned positive
setup selection.

Each held-out comparison uses all 128 pairs, including zero-delta
unchanged roots. The chosen first actions receive new tapes and
then the same scalar continuation, which can make its own public
choices after each lock. Intervals resample the eight source seeds.

| Selection on recovered teacher | Changed roots | H8 adjusted credit | H24 raw credit | H24 adjusted credit |
| --- | ---: | ---: | ---: | ---: |
| Scoring-pair teacher | 2 | −0.133 (−0.398, 0.000) | +0.102 (−0.023, +0.328) | −0.133 (−0.445, +0.047) |
| Public ridge ranker | 11 | −0.141 (−0.375, +0.055) | −0.242 (−0.828, +0.485) | −0.078 (−0.516, +0.289) |
| Geometry-only first alternative | 32 | −0.188 (−0.797, +0.461) | −1.734 (−2.344, −1.047) | −0.352 (−1.188, +0.250) |
| H8 teacher without pair requirement | 8 | −0.289 (−0.680, +0.094) | −0.219 (−0.617, +0.211) | −0.125 (−0.484, +0.164) |

The scoring-pair teacher's H24 raw premium consists of +0.047
generated and +0.055 payable credit, with 0.781 fewer remaining
cells. The original beam's single switch netted +0.016 stock-adjusted
credit at H24 over the full panel. The generic teacher is a
follow-up check of whether removing the pair requirement reveals
useful first-action labels under the same budget. Both original and
recovered searches and evaluations retained the exact keys. The
teacher's 7,560 and 9,936 distinct locks and the evaluation's 6,624
and 7,392 distinct locks passed independent key and scorer replay
and the game core. All held-out pairs survived and maintained B2B
through 24 locks. The scaffold is a bounded search on a public
shortlist, and the common CPU continuation differs from live MCTS.

## Alternate material check

Across all 1,610 mature occupied-hold nonempty ordinary fallback
locks in closed2649 development and replication, the controller
generated 1,182 and added 421 bank credits, with 623 rows removed.
Of 223 locked Ts, 204 were already full spins (55 singles and 149
doubles), one was a mini and 18 were nonclears. Seventeen of those
nonclears left no T in hold. A same-score, no-worse-height, hole
or scalar-cost T reservation is possible in 15, and none gives a
new full T-spin on the next visible action. Only one of the 1,610
locks earned any true combo uplift. The
[T reservation scan](public_reserve_t_scan01.json) retains the
15 independently played alternatives.

The next ceiling test should seek distinct recurrent scoring surfaces.
Returning to the same nonempty board stock and held piece after
five complete bags takes 35 locks, clears exactly 14 rows, and
spends exactly five Ts. With a mature unbroken bank and no perfect
clear, a non-full-T clear pays at most two credits per row. A full
T-spin adds at most two more over that floor before combo scaling.
Even the optimistic base total is therefore 38 credits. A repeatable
1.2 APP route needs 42, so at least four credits must come from actual
combo uplift. This gives a measurable threshold for a geometry or
reset-reachability search before fitting more choices on the current
fallback distribution.

## Reproduction

[Cohort](public_streak_teacher_cohort01.json) ·
[Original labels](public_streak_teacher_labels01.json) ·
[Recovered labels](public_streak_teacher_labels_stratified01.json) ·
[Original forks](public_streak_teacher_eval01.json) ·
[Recovered forks](public_streak_teacher_eval_stratified01.json)

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
dev="$D/public_finish_retile_closed2649_dev08.json"
rep="$D/public_finish_retile_closed2649_rep08.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$P/public_streak_teacher.py" pin "$dev" "$rep" \
  "$D/public_finish_retile_closed2649_pooled16_verified.json" /tmp/streak-cohort.json
uv run --no-sync python "$P/public_streak_teacher.py" label /tmp/streak-cohort.json \
  /tmp/streak-labels.json --stratified
uv run --no-sync python "$P/public_streak_teacher.py" evaluate /tmp/streak-labels.json \
  /tmp/streak-eval.json
uv run --no-sync python "$P/public_reserve_t_scan.py" "$dev" "$rep" /tmp/reserve-t-scan.json
```
