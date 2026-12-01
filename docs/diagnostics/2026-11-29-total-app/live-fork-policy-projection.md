# Training a policy projection on live fork returns

The new labels measure the effect of two first placements under the
deployed closed2649 controller. Each pair starts at the same public
position, follows the same lawful bag tail across both arms, and runs
for 32 locks including the forced first move. The target compares
generated attack, the change in payable B2B, and 0.3 credits per net
occupied cell at the endpoint. A positive target favors the left action,
which is the challenger for every new live fork.
[Live return study](deployed-fork-labels.md)

The independent audit recovered all signed live labels from attack,
bank and occupied bits in the key traces. The combined training set has
106 rows, with 94 legacy pairs and 12 deployed pairs. The 39 validation
rows cover 29 legacy pairs, four deployed pairs from two held-out seeds,
and six separate live fork roots. All 22 live roots resolved. The
deployed split was assigned by a seed hash before checking outcomes.
[Pair labels](live_fork_pairs01.json) · [Independent audit](live_fork_training_verified01.json)

## How much did the new forks distinguish?

The all-four-tail oracle chooses the alternate only when its mean
gain is positive. The split-tail check chooses from even tails and tests
on odd tails, then swaps the roles and averages. Ties keep the actual
placement. The oracle uses the same returns to choose and score its
actions, so it describes the observed opportunities in this sample.

| Source of fork roots | Roots | All-tail oracle credit per root | Split-tail credit per root |
| --- | ---: | ---: | ---: |
| Natural deployed roots | 16 | +0.25000 | −0.03125 |
| First disagreements with the earlier projection | 6 | +1.45833 | +1.33333 |

Four of 16 natural roots favor the alternate across all four tails.
Among the 11 roots where both halves gave a nonzero advantage, nine
agreed in sign. Eight agreed on the actual action and one on the
alternate. These credits are conditional on the sampled matched forks.
[Labels](live_fork_pairs01.json)

## Matched GPU fits

Both fits use the same 96 Adam updates, with eight legacy and eight
deployed pairs in each batch. The vote objective fits which action wins
each tail. The credit objective weights by the size of the credit
difference, with a quarter-credit smoothing term per side and weights
normalized over the same equal-origin sampling law. Both objectives
retain the same KL anchor to the selected policy. Optimizer batches
draw from training seeds only.

The saved fits change 55 of 64 entries in the policy projection
kernel. The other 302 model tensors and the objective file match the
selected checkpoint byte for byte. Before training, the two GPU
processes agreed on every compared pair decision and top admitted
class. Their prefit pair margins differed by up to 0.00328. Exact
checkpoint copies are in `checkpoints/survival_live_fork_vote_01` and
`checkpoints/survival_live_fork_credit_01`, committed in the checkpoint
repository at `0e70f6d`.
[Vote fit](live_fork_fit_vote01.json) · [Credit fit](live_fork_fit_weighted01.json)

| Held-out source | Rows | Vote pair credit change per row | Credit-weighted pair credit change per row |
| --- | ---: | ---: | ---: |
| Legacy pairs | 29 | +0.0603 | −0.1336 |
| New deployed roots | 4 | 0 | 0 |
| Separate live fork roots | 6 | 0 | 0 |

Neither fit changed the higher-ranked action within a held-out live
pair. The credit fit did change the top admitted class at one separate
live root. A prior can select outside the two measured actions, so the
table measures binary preferences within each fork.
[Offline audit](live_fork_fit_assessment01.json)

## Fresh paired 512-lock games

The credit-weighted fit played eight unseen seeds against the selected
checkpoint, alternating arm order. The closed2649 planner, 256 simulations,
16 leaves per round and serialized 100 ms decision limit were shared.
The vote fit was the offline loss control.

| Checkpoint | Locks played | Generated attack | Payable bank | Deaths | APP per lock played | Credit per scheduled lock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected | 3,717 | 2,987 | 957 | 1 | 1.06107 | 0.96289 |
| Credit-weighted | 4,096 | 3,303 | 1,085 | 0 | 1.07129 | 1.07129 |

The weighted fit earned 444 more credits overall, or +0.10840 per
scheduled lock with a paired 95% seed interval of [−0.03247, +0.36597].
One seed, 626294333, contributed +506 credits. The selected arm died
on lock 133, with 57 generated and a forfeited bank of 24. The weighted
arm finished that seed with 428 generated and 135 payable. Across the
other seven seeds both arms completed 512 locks. The selected arm led
there with 2,930 generated plus 957 payable versus 2,875 plus 950,
a weighted-fit difference of −0.01730 APP with a paired 95% seed
interval of [−0.03962, +0.00167] for those seven games. All games had zero B2B
breaks, deadline misses and censors. The longest serialized calls were
88.76 ms for selected and 94.31 ms for the credit fit. Independent
replay verified all 7,813 real locks.
[Gameplay](live_fork_weighted_fresh512_08.json) · [Key and score audit](live_fork_weighted_fresh512_08_verified.json)

The credit-weighted replay for seed 626294333 earned 1.09961 APP
over 512 locks. The live demo still uses the selected checkpoint
while the survival result awaits replication.
[Gallery replay](../../../src/qtris/demo/best_replays/89123c0f7e7367d9922be93c.json.gz)

## Reproduction

```bash
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
C=checkpoints/survival_sold_pc18_distill_01
uv run --no-sync python "$D/live_fork_labels.py" \
  "$B/live_fork_input_rerun.npz" "$B/live_fork_pairs_rerun.json" \
  "$D/deployed_fork_live32_01.json" "$D/hybrid_recovery_forks_fresh32_01.json"
uv run --no-sync python "$D/fit_fork_projection.py" "$D/live_fork_pairs01.json" \
  "$D/live_fork_training01.npz" "$C" "$B/live_fork_vote_rerun" --balance-origins
uv run --no-sync python "$D/fit_fork_projection.py" "$D/live_fork_pairs01.json" \
  "$D/live_fork_training01.npz" "$C" "$B/live_fork_credit_rerun" \
  --balance-origins --credit-weighted
uv run --no-sync python "$D/verify_live_fork_training.py" \
  "$D/live_fork_training01.npz" "$D/live_fork_pairs01.json" "$C/ckpt-1" \
  checkpoints/survival_live_fork_vote_01 checkpoints/survival_live_fork_credit_01 \
  "$B/live_fork_archive_rerun.json"
uv run --no-sync python "$D/fresh_fork_projection.py" \
  checkpoints/survival_live_fork_credit_01 "$B/live_fork_fresh512_rerun.json" \
  --seed-offset 8
uv run --no-sync python "$D/verify_search_discount.py" \
  "$B/live_fork_fresh512_rerun.json" "$B/live_fork_fresh512_verified_rerun.json"
```
