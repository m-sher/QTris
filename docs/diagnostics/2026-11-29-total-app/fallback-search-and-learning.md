# Search decisions during public MCTS fallback

The long reference played 2,821 ordinary MCTS locks, with 2,079 realized
attack and 738 net payable B2B. To examine those moves, a stratified sample
took 24 MCTS decisions in each of the eight 512-lock games. Exact public
history and keys reconstructed each sampled position. Each search used the
original attention checkpoint and its public bag determinization.

Repeating search for the recorded number of completed simulations selected
the archived physical outcome on 190 of 192 roots. The median search
reached 12 placements. In all 192, the most-visited executable move passed
the final risk gate, and pooling native aliases did not change the winner.
The highest-prior move and MCTS winner differed on 55 roots. With 640
simulations, the winner differed from the ordinary search on 51 roots.
The extended search is an offline teacher.

## Controlled first-move comparison

For each of the 80 roots where any of the three choices differed, four
new legal bag tails were sampled from the observed remainder. Each arm
played its proposed first action and then the identical frozen,
risk-guarded single-pass attention policy. Every branch survived and
preserved B2B through 32 locks. Independent scalar key and scoring replay
verified 22,528 placements. These results measure a first-action change
under this specific continuation policy.

| On roots where the two moves differed | Roots | Added realized attack, 32 locks | Added realized plus payable | Added credit after adjusting ending stock |
| --- | ---: | ---: | ---: | ---: |
| Ordinary MCTS versus highest attention prior | 55 | +0.605 | +0.741 | +0.659 |
| 640 simulations versus ordinary MCTS | 51 | +0.039 | +0.201 | +0.289 |

The stock adjustment credits 0.3 per additional occupied cell at the
common endpoint, equivalent to charging three per additional cleared row.
Resampling the eight source seeds gives 95% intervals of +0.32 to +1.14
and −0.12 to +0.78 for the two adjusted differences. The four tails at a
position share its initial board and first move.

Using three sampled bag tails to rank the two available actions and a
fourth to score the choice gave no clear additional benefit. Using
16-lock stock-adjusted returns for selection, switching between the
attention and ordinary MCTS moves earned +0.086 adjusted credits at 32
locks relative to always following MCTS (95% interval −0.214 to +0.362).
Switching between ordinary and extended search earned +0.225 (−0.226 to
+0.708). Each tail served as the held-out tail once. The intervals resample
the source games. `fork_tail_validation.py` and
`fork_tail_validation_long01.json` record all three ranking horizons.

The commands below rebuild the per-root reports in fresh output paths.
The native/GPU studies used one TensorFlow or OpenMP MCTS process at a time.

```sh
D=docs/diagnostics/2026-11-29-total-app
R="$D/public_finish_salvage_long512_08.json"
uv run --no-sync python "$D/fallback_search_decisions.py" "$R" /tmp/qtris-live-work.json
uv run --no-sync python "$D/fallback_search_decisions.py" "$R" /tmp/qtris-deep-work.json --fixed-sims 640
uv run --no-sync python "$D/fallback_search_forks.py" "$R" /tmp/qtris-live-work.json /tmp/qtris-deep-work.json /tmp/qtris-work-forks.json
```

## Live experiments

| Controller change | Matched panel | Realized attack | Payable bank | Total APP | Reference |
| --- | --- | ---: | ---: | ---: | ---: |
| Six-lock target repair | Replication 8 × 192 | 1,190 | 388 | 1.0273 | 1.0358 |
| Eight-candidate root halving | Replication 8 × 192 | 1,217 | 384 | 1.0423 | 1.0358 |
| Eight-candidate root halving | Separate 16 × 192 | 2,449 | 789 | 1.0540 | 1.0638 |
| State value corrected from hybrid returns | Development 8 × 192 | 1,190 | 402 | 1.0365 | 1.0566 |
| Policy score layers trained on ordinary MCTS | Development 8 × 192 | 1,213 | 384 | 1.0397 | 1.0566 |
| Policy score layers trained on hybrid decisions | Development 8 × 192 | 1,221 | 383 | 1.0443 | 1.0566 |
| Static PC tiling added to the leaf value | Development 8 × 192 | 1,215 | 393 | 1.0469 | 1.0566 |
| Static tiling guides the short exact finisher | Replication 8 × 192 | 1,204 | 389 | 1.0371 | 1.0358 |

All eight panels completed with zero deaths, breaks or 100 ms deadline
misses. On the target-repair panel, the only accepted route had the same
six keys as the existing controller. Timing-limited search produced later
divergences even on six seeds with no accepted repair. The positive
ten-credit root-halving difference on eight seeds has a paired bootstrap
95% interval of −0.0143 to +0.0267 APP.

The separate 16-game root-halving run lost 29 realized attack and one
payable credit. Four seeds improved, two tied and ten declined. Its paired
seed-bootstrap interval for the APP difference was −0.0358 to +0.0212.
Independent key replay verified all 6,144 placements in the two arms.

The hybrid policy checkpoint learned from 4,607 planner and search choices.
On 1,024 decisions from two held-out seeds, its agreement with the executed
move rose from 64.36% to 64.94%. In eight whole games it lost 16 realized
attack and three payable credits against its parent on the same seeds.
The report is `public_finish_hybrid_guarded_policy_dev08.json`.

The guided short finisher gained two total credits across eight games.
Seed differences ranged from −11 to +11. One other process briefly
initialized TensorFlow during this timed run and exited before inference.
The largest recorded decision time was 88.24 ms. This panel gives little
evidence of a strength change.

The hybrid state-value fit solved a 24-step discounted Bellman residual
using the public board, visible pieces and counters, the parent critic,
and scored hybrid continuations. The term was added to each MCTS
evaluation. The linear fit reduced validation error at fallback states
from 0.01160 with a constant correction to 0.01023. Whole-game attack
fell despite this calibration improvement.

Training `checkpoints/survival_mcts_guarded_policy_01` updated the hidden
and final candidate score layers using executed MCTS targets. The loss
anchors the parent move probabilities and the 24 per-placement hazard
logits. The encoder, value layers and final risk projection were frozen.
One of 27,501 admitted validation slot forecasts crossed the 0.1 risk
threshold. Held-out teacher-move agreement rose from 69.97% to 71.01%.
The score-layer fit used the previously exported 12-game MCTS corpus.

For the static-PC test, a 0.67-credit leaf bonus was estimated from
24-lock observations on separate games. The probe checks the occupied
hold and up to five ordered raw pieces at the evaluated node. In search,
later positions come from the hypothetical public-bag continuation.
A positive static cover predicts an opportunity. Native movement, spin
and intermediate line clears still govern gameplay. The bonus changed
whole games and fell short of the reference on its development panel.

Per-root data are in `fallback_search_decisions_long01.json`,
`fallback_search_decisions_long640_01.json` and
`fallback_search_forks_long640_01.json`. The holdout analysis is in
`pc_patterns/static-pc-afterstate.md`. Matched archived forks across
controllers are documented in `matched-fallback-forks.md`.

## Score between empty boards

Splitting each reference trajectory at every actual empty board counts
all moves, including planner handoffs. A mature interval begins empty with
an already payable B2B bank. Its credit equals realized attack plus the
change in payable bank between its endpoints. The table excludes opening
intervals with an immature bank and the unfinished tail of each game.

| Panel | Mature ten-lock intervals | Realized + net bank / locks | Mature longer intervals | Realized + net bank / locks |
| --- | ---: | --- | ---: | --- |
| 8 × 512 | 63 | (631 + 183) / 630 = 1.2921 | 43 | (1,838 + 626) / 2,345 = 1.0507 |
| 16 × 192 | 62 | (602 + 175) / 620 = 1.2532 | 20 | (706 + 236) / 905 = 1.0409 |
| 8 fresh × 192 | 29 | (269 + 83) / 290 = 1.2138 | 10 | (238 + 83) / 305 = 1.0525 |

These intervals have equal starting and ending board stock. Grouping by
realized duration selects on the outcome. It identifies where the 1.2 rate
already occurs but cannot predict how changing a move would affect it.
