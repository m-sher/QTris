# What the public preview can recover

The reference controller uses the closed PC10 move graph and QTris attention-guided
MCTS. In eight complete 512-piece games it generated 3,312 attack and finished with
1,087 payable B2B across 4,096 locks. The 1.2 target requires at least 4,916 credits
on this panel, 517 more than the reference. All eight games survived and preserved
B2B within the key deadline.

## Two consecutive perfect clears

The long panel, the 16-game panel and the fresh eight-game panel supplied 238 mature
empty boards with occupied hold and a full 20-lock horizon. With the actual future
draws, the current graph can finish one cycle from 221 boards, two from 218 and two
worth at least 24 realized plus additional payable credits from 189. Python dynamic
programming and the compiled first-action scorer agreed at all 238 roots. The replay
checks the placement keys and resulting score. This is a feasibility measurement
with advance knowledge of future draws.

The public test sampled 48 lawful 20-piece orders from the current six visible
pieces and the observed bag remainder. Each sampled rule changed only the first
move. All arms then used the same public planner as new pieces appeared. Graph
failure ended the trial. Neither the full-game fallback nor its timer is part of
this comparison.

| First move | At least one PC | Two PCs | Two PCs earning ≥24 |
| --- | ---: | ---: | ---: |
| Current public rule | 132 | 74 | 62 |
| Sampled orders, rank one cycle | 131 | 72 | 60 |
| Sampled orders, rank two cycles | 130 | 74 | 60 |

The sampled first moves changed on 107 and 126 boards. Both lost two qualifying
finishes. The native scorer, independent reference and per-root results are in
`pc_patterns/retro_two_cycle_scores.cpp`, `pc_patterns/retro_two_cycles.py`,
`pc_patterns/retro_two_cycles01.jsonl` and `pc_patterns/retro_two_cycle_choice01.jsonl`.

## Recovering a failed cycle

On all 97 mature graph handoffs with 15 pieces available from the start of the
interrupted cycle, a bounded search tried to return to empty at lock 15. The
search knew the future order, allowed 72 states per layer and used the time
and six-lock finish limits in `pc_patterns/failed_cycle_extension.py`. The
unrestricted first move found 36 empty finishes, of which three reached the
18-credit target. All three were on two long-panel seeds. Keeping the original
first move also allowed two of those three finishes. Independent key replay
and the game environment checked all 67 witnesses across both arms.

These counts describe the routes found within the search budget. They leave
open whether a wider search can find others. The three artifacts are named
`pc_patterns/failed_cycle_extension_{long01,completed16,replication_08}.json`.

## Independent public bag samples in MCTS

Eight full-budget searches changed the physical move on 27 of 192 sampled
fallback boards. Each of the 27 changes was compared with the original move on
eight independently sampled bag continuations. Both arms used the same frozen
continuation policy after the first move. Keys and effects were checked across
41,258 locks. The intervals below resample the eight source seeds.

| Horizon | Pairs surviving and preserving B2B in both arms | Realized gain | Additional payable gain | Credit gain per changed decision (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| 32 | 216/216 | +0.708 | +0.292 | +1.000 (+0.565 to +1.531) |
| 96 | 201/216 | +0.731 | +0.114 | +0.846 (−0.883 to +2.617) |

By lock 96 the single-world choice had 11 deaths and the eight-world choice
had five. Ten pairs died only with the original move, four only with the
eight-world move and one with both. Each arm broke B2B once. Allowing 0.3
credits per occupied cell for stock remaining on the board reduces the mean
96-lock gain to +0.219 (−0.747 to +1.085). Neither the survival difference
nor the conditional credit gain establishes a whole-game improvement.

The per-root search outputs are in `fallback_eight_world_teacher01.json`.
`fallback_eight_world_forks_h96_01.json` includes the 32-lock and 96-lock
endpoints. The score summary is `fallback_eight_world_summary_h96_01.json`.
The first timed two-tree test generated 1,234 attack and ended with 397 payable
over 1,536 locks, compared with 1,237 and 386 for the single-tree reference.
The paired APP change was +0.0052 (−0.0436 to +0.0456). Each search tree had
16 leaves per round. On the other eight seeds the two-tree run earned 1,195
plus 386 versus 1,241 plus 404. The pooled 16-game rate fell to 1.0456
versus 1.0638 for the original. The 95% interval for the paired difference
was −0.0495 to +0.0117 APP. Both arms survived and preserved B2B, with all
6,144 locks independently replayed. The public demo retains the single tree.

## Predicting ensemble choices

Fitting a small readout on one tree's visits and the original policy assigned
the winning physical move on 85.48% of 1,536 comparisons with the other seven
trees, against 85.29% using the existing rule. Adding geometry and bag features
gave 85.35%. The fits excluded the evaluation seed pairs. On the eight changed
choices in the first tree covered by matched 32-lock forks, the richer readout
lost 0.469 realized plus payable credits per change. The fit and held-out results
are in `ensemble_vote_distill.py` and `ensemble_vote_distill01.json`.

Increasing the original attention logits by a fitted factor of 1.805 reduced
held-out visit cross-entropy from 2.397 to 2.118. Its eight-game run generated
1,198 attack plus 372 payable over 1,536 pieces (1.0221). The original
16-game baseline used repair binary `8e0234a8ed22`; this variant and the
long 512-lock run used `68f56b195fbf`. A repeat of the unmodified policy
with the latter binary completed seven of eight games. On seed 465936900 it
stopped after 44 locks when key latency reached 102.79 ms. The eight-game
total rate is censored. On the seven mutually complete games the unmodified
policy earned 1,085 realized plus 335 payable. The calibrated policy earned
1,050 plus 326 on those seeds. Both binary hashes and all timings are saved
in `public_finish_wild_matched_dev08.json` and the calibration report.

## Distilling the leaf evaluator

The parent checkpoint labeled actual MCTS leaves at 192 fallback roots on
eight fresh seeds. Sampling six leaves uniformly per round and up to two
additional near-threshold leaves produced 20,784 distinct inputs. Six seeds
trained the student and two were held out. Validation seeds were processed
first, eliminating duplicate inputs from training. Shard hashes, legal
mask counts and all 24 cumulative risk horizons were checked.

The 133,146-parameter attention model reduced median 256-simulation search
time from 98.56 to 73.87 ms. Its policy agreed with the parent's top legal
choice on 38.44% of 5,146 held-out leaves. At the 0.10 gate it placed
4,186 of 4,268 parent-above-threshold legal candidates on the safe side.
The student produced another 55 crossings in the opposite direction.
The parent remained at the real root during this probe. Its 32 final root
eligibility masks matched despite substantial leaf-level disagreement.
The student was excluded from live play. The teacher manifest and student
report are under `build/pc10-research/leaf_teacher_fresh08_01/` and
`build/pc10-research/compact_leaf_student_01/`, respectively.

## Entering an expanded graph from ordinary MCTS boards

We replayed the mature-cycle reference panels and probed each ordinary MCTS
decision for a placement that joins the 1,500-layout expansion. A qualifying
continuation had to return to empty on every compatible public future. It
had to earn 1.2 credits per placement and repay the starting board at 0.3
credits per occupied cell. This test also includes early fallback positions.

Across 5,641 fallback positions there were 114 positions with a causal
completion edge. The bounded test admitted seven positions under both
score and completion requirements. Three changed the first physical move,
all on the 512-lock panel. See `pc_patterns/retro_reentry_expanded_fallback01.json`.

The exact native kernel can skip reveal enumeration once every remaining
piece is visible. It can also precompute compatible piece inventories as a
bitset at each late graph node. Applied together to the 1,500-layout graph,
these changes preserved all 80 exact root actions, completion and score
counts, and attempted-credit and attempted-lock sums. In alternating cold
queries at target 12 the median fell from 26.85 to 22.30 ms and p95 from
112.62 to 93.12 ms. The source delta is `pc_patterns/retro_exact_inventory.patch` and
the paired timings are in `pc_patterns/retro_exact_kernel_inventory01.json`.
In the timed expanded solver, the indexed version admitted all 40 natural
root moves and found a first move covering 4,067 qualifying worlds in total.
The unmodified anytime solver covered 3,981 and exact unbounded choices
covered 4,069. Both timed versions reached 27 actual PCs on these roots.
A second implementation dropped the redundant sorted per-node index and
also matched the original on 17 empty-hold reset previews at both targets.
Its timings and complete receipts are in `pc_patterns/retro_exact_kernel_indexed01.json`,
with the corresponding source change in `pc_patterns/retro_indexed_inventory.patch`.

## Live expanded planner

With the original attention fallback, the 1,500-layout expansion reached
1.08984 APP (1,277 realized + 397 payable over 1,536 pieces) on the first
eight matched seeds. The baseline reached 1.05664 (1,237 + 386). All eight
survived without a break or late decision. The paired interval for the gain
of 0.03320 APP spans −0.04362 to +0.12370. This comparison changes both the
graph and its budgeted native query. It uses the original repair binary.

On seed 915569661 the first physical divergence was on piece two, after the
same reset-table opening. The new game made 18 perfect clears, used hold on
84 of 192 placements and reached B2B 54. The reference on this seed made
three perfect clears and reached B2B 45. The new run earned 193 attack plus
54 payable, or 1.28646 APP. Seven runs of three consecutive clears followed
at least two non-clearing placements. The scorer awarded seven lines of
combo uplift over the game. Its 57-credit gain exceeds the 51-credit gain
across all eight games. Independent key replay checked all 3,072 placements
in the paired comparison. The recording is
`src/qtris/demo/best_replays/37da3ebbccf3d04f805d8feb.json.gz`.

For 128 reset previews selected by hashing the public queue, we enumerated
all 840 equally weighted continuations per preview. Keeping the original
first move, the expanded graph increased the number of successful 10-piece
returns from 59,421 to 62,736 out of 107,520. Allowing the expanded graph
to choose its own first move raised that count to 63,428. It improved 33
of the 128 decisions. These counts measure first-cycle completion with no
future information at decision time. The full returns and keys are in
`pc_patterns/retro_reset_growth128_01.json`.

On the replication half of the 16-game panel the expanded controller scored
1,243 realized plus 392 payable, ten credits below its reference. All games
finished within the deadline and without deaths or breaks. The pooled result
was 1.07715 APP (2,520 + 789) against 1.06380 (2,478 + 790). Nine of 16 seeds
improved. Resampling the paired seeds gives a 95% interval of approximately
−0.034 to +0.065 APP. The 512-lock follow-up distinguishes the selected
record seed from the pre-existing eight-seed long panel.

### Perfect clears and matched garbage

With the expanded 5,040-entry opening table, the development eight generated
1,283 attack and held 394 payable over 1,536 locks. All survived and kept B2B.
Seed 915569661 generated 194 and held 54 (1.29167 total APP). Its 18 PCs
accounted for 116 generated attack. Thirteen of those clears qualified as
difficult solely because of the PC. Holding the observed line count, spin
and pre-lock counters fixed, the PC scoring rule added 85 attack over ordinary
clear scoring, excluding hypothetical surge payouts. Across eight seeds the
corresponding numbers were 71 PCs, 451 attack on PCs and 317 added by scoring.
This decomposition measures immediate scoring. The value of changing policy
to stop seeking PCs requires a separate experiment.

The same controller played those eight seeds from reset with a 15% independent
chance per lock of one to four incoming rows, uniformly distributed. All eight
died after 54 to 180 locks (median 81). Every decision met the deadline. The
two PCs occurred in the same game. They generated 13 of 564 attack, including nine additional credits
from PC scoring. Over 761 locks, 117 arrivals brought 297 rows. The player
cancelled 67, took 229 and had one pending at top-out. Its four B2B breaks
paid 69 in realized surge. The terminal banks contributed zero. Generated and
uncancelled attack per played lock were 0.74113 and 0.65309. Five of the eight
death locks pushed queued garbage. On each of those five boards, at least one
legal B2B-breaking clear survived that lock. Every B2B-preserving action died.
On seed 915569661 the first 115 locks
generated 110 with no PC and two breaks. Seven B2B were forfeited.

Per-key attribution and both source hashes are in
`pc_attack_share_opening1500_dev08.json`. The record replay is
`src/qtris/demo/best_replays/8fe3832e53e25977d215bc78.json.gz`.
