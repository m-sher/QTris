# Public opening and fallback experiments

Eight games start at reset with the seeds from the first half of
`public_finish_salvage_completed16.json`. Each game has 192 locks and zero
incoming garbage. The reference uses the Sold-distilled QTris attention
checkpoint, an 88 ms MCTS budget and up to 256 simulations with 16 leaves
per round. All variants use the same public key admission, survival rules,
B2B scorer and horizon. Scores include realized attack and a payable
terminal bank. The 100 ms deadline extends through key serialization.

| Variant | Realized | Payable B2B | Total APP | Completed ten-piece cycles |
| --- | ---: | ---: | ---: | ---: |
| Current live controller | 1,237 | 386 | 1.0566 | 39 |
| Opening chosen by stopping utility | 1,182 | 388 | 1.0221 | 26 |
| Board material credited at handoff | 1,203 | 388 | 1.0358 | 35 |
| Short finish search allowed 24 ms | 1,223 | 400 | 1.0566 | 38 |
| Retile the first four placements | 1,206 | 389 | 1.0384 | 33 |
| Retile five, return a certified action at the cutoff | 1,213 | 396 | 1.0475 | 47 |
| Previously fitted MCTS visit prior checkpoint | 1,214 | 393 | 1.0462 | 30 |
| Learned equal-stock return prior | 1,211 | 391 | 1.0430 | 37 |
| Two MCTS trees on independent public bag samples | 1,212 | 382 | 1.0378 | 37 |
| Retrained hybrid fallback value projection | 1,236 | 398 | 1.0638 | 42 |

The stopping-utility opening uses one credit per attempted placement and
a four-credit bonus for a completed cycle when selecting its first move.
It reached the node limit on 8 of 28 mature opening queries. The separate
material experiment ranks choices with uncertain remaining pieces by
generated attack plus net payable, less 2.5 credits per cleared row, plus
four per completed cycle. Its best game earned 178 generated and 50
payable for 1.1875 total APP. The keys and all 193 frames are archived in
`src/qtris/demo/best_replays/0d7f7577244277d0b3a866d8.json.gz`.

Increasing the short finish allowance from 8 to 24 ms exchanged 14 realized
attack for 14 payable bank on the panel. The expanded five-placement graph
produced more warm completions (30 versus 23) and more combo attack (30
versus 21). Over all 192 moves per game it generated 24 less attack and
banked ten more. The fitted return prior used only boards reached during
ordinary MCTS play on 16 other seeds. It predicts an empty board within
12 subsequent locks. Its held-out equal-stock AUC was 0.541. In gameplay
its score shifts only the rankings of candidates with equal material.

The prefix generator retiled each four-row, unscored board at the selected
depth. It enumerated exact tetromino covers and retained prefixes connected
to the original graph by executable QTris actions. The four-placement
overlay adds 21,599 boards and 180,016 edges. The five-placement overlay
adds 94,785 boards and 924,342 edges. Independent scalar key checks covered
214 and 278 new edges, respectively. Both runs reused the original public
reset-table action, remapped by physical board. Every alternative after
that action was chosen from the current public observation.

All nine experimental panels in the table completed every game with zero
deaths, B2B breaks and late moves. All 13,824 experimental locks passed
independent replay with seeded supply, board and scorer checks. Reports
are named `public_finish_*_dev08.json`. The live default remains the
controller documented in `SURVIVAL_FIRST.md`.

## Value-head replication

The new checkpoint is `checkpoints/survival_hybrid_fallback_value_01`.
The fitter changed the final value projection of the Sold-distilled attention
checkpoint. It used 2,668 MCTS decision roots on 14 training seeds. Each
label counts 32 discounted locks of actual hybrid attack and payable changes
and bootstraps from the original value at the window end. The two validation
games supplied 701 roots. Held-out RMSE was 0.02358 for the original head,
0.01056 with an intercept adjustment alone, and 0.00988 for the fitted head.
The published checkpoint reload matched the fitted weights.

The first eight evaluation games gained 11 credits and the other eight lost
22. All 16 seeds were excluded from fitting and validation. Across 3,072
locks the fit generated 2,464 (2,462 productive) and retained 793 payable
B2B, or 1.0602 total APP. The parent generated 2,478 and retained 790 for
1.0638. All games survived with zero breaks or misses.

## Information available at the opening

On 16 observed mature opening states, the expanded graph admits at least one
ten-lock route worth 12 net credits for 86.53% of futures if the controller
can see the remaining bag order. A player restricted to its real display
can obtain that payout in 48.04% of futures. These are averages over roots
with each legal suffix weighted uniformly within its root. Committing the
first move before revealing the rest yields 68.43%. The inventory-only
upper bound is 100%. The certificate concerns this graph and horizon.

The gap suggests looking for different scoring routes that can start with
the same placement. Choosing the held piece six locks before exit has less
room. In the three completed baseline panels, 139 mature six-lock graph
finishes were feasible and only six offered multiple terminal holds at
the same maximal credit. Details are in `pc_patterns/retro_first_commit_d5_01.json`,
`pc_patterns/retro_information_bounds_d5_01.json` and
`pc_patterns/retro_warm_exit_hold_01.json`.

## Repair after a public commitment

Holding only the first public move fixed, the offline nine-piece search found
three routes in 32 sampled futures under a 600 ms cap. The other 29 timed out.
Adding the three routes produced 42 independently verified edges and zero
additional qualifying futures under the public policy.

Holding the first four public moves fixed leaves six fully displayed pieces.
Of 113 sampled missed payouts, the independent six-lock solver certified nine
routes worth at least 12 credits for their complete cycle under a 150 ms cap.
Eight returned within 36 ms. Independent key replay checked all 44 new edges.
Across the sixteen sample roots, public twelve-credit coverage rose from
48.04% to 49.20%, with 59 additional qualifying futures across seven roots.
Across 110 other mature public observations from ten disjoint seeds, coverage
rose from 46.26% to 46.31%. Four first choices changed. Both comparisons give
each observation equal weight. These are opening forecasts. Whole-game APP
requires live play from reset.

On the eight 512-lock reference games, 61 completed mature cycles earned
793 credits over 610 locks (1.300). Fifty interrupted mature cycles earned
104 over 238 locks (0.437) before handing control back. Ordinary
attention-guided MCTS accounted for 2,821 of 4,096 locks and earned 2,079
realized plus 738 bank credits (0.999 APP). Later finishers may collect
attack from earlier setups, so these segment rates describe where credits
were booked. The full run earned 3,312 realized plus 1,087 payable (1.0740).

See `pc_patterns/retro_repair_coverage_01.json`,
`pc_patterns/retro_factual_repair_coverage_01.json` and
`pc_patterns/retro_factual_repair_heldout_01.json` for per-root counts.
