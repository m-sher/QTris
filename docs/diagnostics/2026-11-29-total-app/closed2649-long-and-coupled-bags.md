# Sustained public play and a persistent hypothetical bag

The closed2649 planner played eight 512-lock zero-garbage games on the same streams as the original long-panel reference. Every game reached the cap with no B2B break or deadline miss. The independent scalar model and gameplay environment reproduced all 4,096 treatment keys and all 4,096 reference keys.

| 512-lock panel | Generated | Payable bank | Combo uplift | Total APP |
| --- | ---: | ---: | ---: | ---: |
| Original hybrid | 3,312 | 1,087 | 56 | 1.07397 |
| Closed2649 | 3,355 | 1,064 | 54 | 1.07886 |

The 20-credit difference has a paired seed-bootstrap 95% interval of −0.02173 to +0.03198 APP. The reference uses its older graph and different native planner and repair binaries, so the comparison measures the full profiles. All 3,355 generated attack in the closed2649 run was productive. Peak serialized decision time was 94.14 ms. The 1.2 target on this panel costs 4,916 credits, leaving a gap of 497. The saved cohort replay features seed 1438986870 at 1.10547 APP. Launch the gallery with `uv run demo --replays` and choose the 512-lock closed2649 entry at 15:36:16 PST on November 30.

We split each game at actual empty-board returns. The 96 ten-lock segments from one PC to the next contributed 929 generated attack and 279 additional payable bank (1.25833 APP). They occupied 960 of 4,096 locks. The remaining 3,136 locks earned 1.02392 APP, and the longest completed interval between PCs lasted 230 locks. Holding both measured rates fixed would require roughly 75% of play in ten-lock intervals to reach 1.2. The measured fraction was 23%. This arithmetic motivates testing recovery from nonempty positions and cannot establish what an intervention would earn.

## Keeping the same hypothetical bag across MCTS turns

The experimental player derives a synthetic shuffle from the six visible opening pieces. As new pieces appear it removes them from the current hypothetical bag and keeps the order of everything else. The ordinary search draws a fresh compatible world at every root. Both arms used the same graph, opening table, native solvers, checkpoint, one-world 256-simulation cap, 16-leaf batch width, and decision budgets.

| 192-lock games | Ordinary total APP | Persistent-bag total APP | Paired credits |
| --- | ---: | ---: | ---: |
| First eight | 1.10221 | 1.07943 | −35 |
| Second eight | 1.07161 | 1.05078 | −32 |
| All 16 | 1.08691 | 1.06510 | −67 |

The treatment earned 2,477 generated and 795 payable across 3,072 locks. All games survived with no B2B breaks or deadline misses. It made 115 PCs against 135, and earned 52 combo uplift against 62. The paired 95% interval on the APP difference was [−0.05632, +0.01139]. Thirteen pairs first differed on attention-guided MCTS. Three first differed on a time-limited warm book query with zero MCTS simulations at that decision. One reporting process initialized TensorFlow briefly during replication. The timing figures describe the observed serialized runs. The ordinary search remains the live default.

An independent replay checked every original and treatment lock in both panels. Forecast validation checked the public reset, first use of empty hold, bag boundaries and ordered suffix after each reveal. Before live testing, all 1,127 correctly forecast reveals in the 16 control games retained every remaining forecast piece across the next lock.

A separate retrospective compared alternative fallback afterboards with identical public starting state, immediate score, cleared rows, ending hold and counters. A necessary lower bound on locks to empty counts the occupied rows that must clear and the four cells added by each future piece. Of 91 roots with different boards across 37 archived reports, 29 separated on this bound. The nearer board reduced the bound by five locks, with an average −0.98 percentage points in observed probability of a PC over the next 30 locks and +0.61 raw credit, weighted equally over 13 seeds. Different later policies and sparse matches limit causal interpretation.

## Reproduction

Use the inputs and native checksums from `public_finish_retile_closed2649_dev08.json`. Run `public_mcts_closed_book.py` with the original 5,040-opening table, closed2649 boundary overlay, strict repair and utility solver, and `--anytime-book --prefetch-forced-exit --fallback-finish --sims 256 --leaves 16 --fallback-ms 88`. The long treatment uses `--steps 512` and the seeds from `public_finish_salvage_long512_08.json`. The bag experiment adds `--couple-public-bags` to the ordinary 192-lock profiles and uses the ordered seeds in each raw report.

Run `verify_coupled_bags.py OUTPUT CONTROL TREATMENT --matched` for each 192-lock panel. Run the 512-lock profile comparison without `--matched`. The verified files contain the input hashes, individual outcomes, and empty-return accounting. The PC-distance fork receipt identifies the historical input reports by filename and SHA-256 for `pc_patterns/pc_distance_forks.py OUTPUT INPUT ...`.

We repeated the entire second eight-seed persistent-bag panel after gallery archival finished. It generated 1,213 attack and 394 payable across 1,536 locks (1.04622 total APP), 39 credits below the ordinary matched control and seven below the first persistent-bag run. All eight reached 192 without a B2B break or deadline miss. Every key passed the same independent replay. The raw and verified reports carry the suffix `rep08_clean`.
