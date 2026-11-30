# Survival-first player

The headless evaluator and both demos use the same controller. It reads the player's bottom 24 rows, active and held pieces, five previews, B2B, combo and pending total. It tracks its own history, generates executable key sequences, and scores up to 128 candidate afterstates in one CPU inference request. [Objectives and scoring proofs](<reports/Survival-first neural player.md>)

## Train and play

From the repository root, rebuild the native extensions and create a small checkpoint.

```bash
(cd tetrisenv && uv run python setup.py build_ext --inplace)
uv run survival-first train --chance 0.15 --output checkpoints/survival_first
uv run survival-first evaluate --checkpoint checkpoints/survival_first --episodes 3 --steps 192
uv run demo --controller survival-first --checkpoint checkpoints/survival_first
uv run demo --controller survival-first --mode 1v1 --checkpoint checkpoints/survival_first
```

Training requires a fresh output directory. To continue a checkpoint, supply `--initial` and a different `--output`. This restores model weights and Adam state, freezes the input checkpoint as the collector's continuation policy, and writes a new bundle. A 1v1 demo uses the supplied player on both sides by default. Use `--opponent` for a different survival-first bundle. The existing MCTS demo and trainer retain their own checkpoint format.

A training root contains a public position, its recent history, candidate features, outcome labels and supervision masks. The collector forces selected first moves in copies of the same game, then lets the frozen policy play the remaining locks of the 24-lock window. Raw piece draws stay paired when empty hold advances the queue. External arrivals stay paired by lock. The file for each root records its seed, lock index, continuation policy, pressure law and trace source. Unknown labels carry zero weight. Censored continuations still contribute the survival observations they actually reached.

The bundle contains `training.npz` with optimizer state, `player.npz` with portable CPU weights, `examples/` with paired examples, and `run.json` with the rules and policy versions. The loader verifies weight and provenance agreement before play. The NumPy inference worker uses a Linux-local memory mapping and a single outstanding request. On timeout the controller returns an already verified action when available. A missed 100 ms deadline or failure to produce a legal action ends the evaluation episode and is counted separately from death.

## Defensive breaks

Immediate rescues require complete coverage of possible preserving moves. Ambiguous hidden rows can restrict the generator to provable direct placements. An omitted keep prevents a forecast license. In ordinary play the risk head helps rank preserving moves. A more aggressive spending rule requires independent qualification.

```bash
uv run survival-first qualify --checkpoint checkpoints/survival_first \
  --chance 0.15 --groups pending no_pending --seed 876234 --episodes 256 --steps 192
```

Freeze the checkpoint, candidate groups and reference law before qualification. Use fresh seeds and, for `--traces`, a directory of distinct held-out trace files. The audit selects an observation time independently of the rollout in each sampled episode. Earlier forecast proposals use the same controller that would ship. At a sampled proposal it compares the selected break with all keeps in matched continuations. A censored keep cannot count as a death and a censored break counts against the proposal. The audit requires the simultaneous 95% lower bound on best-keep mortality to exceed 10% and the lower bound on its reduction to exceed five percentage points.

`qualification.json` records the outcome once for that bundle. All proposed groups must pass. Qualification applies to the audited pressure law, trace corpus, and lock window from reset. It supports a group-level decision. An unaudited checkpoint can still perform exact immediate rescues. Responsive 1v1 play uses immediate rescue rules because the exogenous calibration does not cover opponent-dependent arrivals.

## Read the evaluation

Use `--seed 0 --episodes 3 --steps 192` for the historical no-garbage comparison. Use separate seeds and a longer `--steps` horizon for durability. The report includes deaths, every break, bank trajectory, time to reactivate, actual combo uplift, and setup bursts with at least two non-clears followed by at least three difficult clears and positive combo uplift. The latency distribution covers observation read through the serialized key buffer, with startup reported separately. Passing the pipeline smoke establishes that the player can train, reload and play. Strength requires surviving and exceeding 1.1 productive APP with autonomous setups.

Every APP denominator counts all locked pieces. Realized attack is the attack the
scorer generated before garbage cancellation. It sums productive attack on difficult
clears, ordinary attack and surge already paid. `terminal_surge_potential` is the final
B2B counter when it is at least 4, and zero otherwise.
`cashable_terminal_surge_potential` is zero after death and equals the terminal
potential for a live ending. `realized_plus_cashable_app` adds that cashable potential
to realized attack and divides by locks. A break resets the bank, so the same surge
cannot contribute to both its realized payout and the potential.
`outgoing_attack_on_surge` counts attack left after cancellation on surge-producing
locks.

### Pretrained placement policy

Use `--controller legacy-attention` with a placement checkpoint prefix or directory
to evaluate the pretrained placement policy behind the same exact survival gate.
The controller scores up to 128 executable placements in one warmed CPU attention
pass. It ranks admitted placements by raw policy logits, after preferring placements
that are certainly safe. Incomplete coverage, over-capacity positions and inference
that runs past its deadline use the exact fallback.

```bash
uv run survival-first evaluate --controller legacy-attention --checkpoint PLACEMENT_CHECKPOINT
uv run demo --controller legacy-attention --checkpoint PLACEMENT_CHECKPOINT --garbage-chance 0
```

Use `demo --mode 1v1` with `--opponent OTHER_PLACEMENT_CHECKPOINT` to compare two
placement checkpoints. Without `--opponent`, both sides use the supplied checkpoint.
Checkpoint loading and CPU warmup happen before the first game. Headless evaluation
reports the resolved checkpoint prefix and its startup time.

### First local smoke result

The first bundle at `checkpoints/survival_first` contains six optimizer updates from 18 paired continuations under a 0.15 arrival probability. On the Ryzen 7 9800X3D it played 227 decisions across nine evaluation episodes with no measured deadline miss. The slowest decision was 48.65 ms. A separate 69-candidate position took 6.27 ms with inference and 97.22 ms with the inference process stopped. All nine games ended in death with zero productive APP. The bundle has no qualified forecast groups. Per-episode results, latency distributions and the checkpoint fingerprint are in `checkpoints/survival_first/verification.json`.

## Zero-garbage imitation pilot

`survival-first imitate` first trains a placement ranker on fallback games. It then freezes those weights, plays fresh games with that learner and labels each visited position with the fallback's exact key sequence. The second training stage combines both datasets. Each training root includes every enumerated legal candidate. The loss compares the selected key sequence against the other candidates at that root. The ranker uses the same 32-wide attention encoder and public inputs as the outcome model.

```bash
uv run survival-first imitate --output checkpoints/my_imitation_run
uv run survival-first review-imitation --checkpoint checkpoints/my_imitation_run
uv run demo --controller survival-first --checkpoint checkpoints/survival_imitation_01 --garbage-chance 0 --seed 1
```

The output directory must be fresh. The bundle contains the frozen first-stage player in `collector.npz`, the final weights and optimizer, and one compressed example file per training seed. Each file records the teacher and executed keys and the candidate indices at each lock. Candidate arrays from successive locks are concatenated along their first axis. Slice them with adjacent `candidate_offsets`. Ordinary ranked play applies exact survival and B2B protections before comparing logits. Forced rescues use exact evidence. Above the single-request capacity of 128, the player takes the exact fallback over the enumerated candidates. The ranking model has no forecast spending authority.

The paired review runs both players from reset on each held-out seed. It compares capped locks, deaths, surviving activation, growth beyond activation, every break, timing and inference coverage. Productive APP charges every lock. The common-prefix APP comparison truncates both games on each seed to the shorter game. The historical three seeds can be reviewed separately with `--seed 0 --episodes 3`.

### First pilot result

The local candidate in `checkpoints/survival_imitation_01` used seeds 20000 through 20063, 3,813 labeled positions and 2,340 optimizer updates. On fresh zero-garbage seeds 24000 through 24011 with a 192-lock cap, it failed the survival and B2B comparisons.

| Measure | Imitation | Fallback |
| --- | ---: | ---: |
| Mean locks played | 56.0 | 76.4 |
| Games surviving the cap | 0/12 | 0/12 |
| Games activating B2B before death | 10/12 | 12/12 |
| Games growing B2B after activation | 6/12 | 9/12 |
| Productive attack / locks | 10/672 | 75/917 |
| Pooled productive APP | 0.0149 | 0.0818 |
| Breaks / paid setup combos | 0 / 0 | 0 / 0 |

Inference ran on 656 of 672 decisions. Four used the capacity fallback and 12 were forced losses. Maximum observed learner decision latency was 11.53 ms with zero misses. Over the 664 common-prefix locks, productive attack was 10 versus 56. On historical seeds 0, 1 and 2, the candidate played 42, 75 and 65 locks. The fallback played 67, 122 and 73.

On eight separate diagnostic seeds, 23000 through 23007, the final player matched the fallback's exact keys on 74 of 376 visited positions. Of the 302 disagreements, 291 chose a higher board cost at the same immediate death status, resulting bank and productive attack. The other 11 tied on cost and those priorities. The cost sums column heights, twice adjacent height differences and eight times the number of enclosed holes. This identifies the criterion the player missed. The effect of any individual placement on later death requires a matched continuation.

The original smoke checkpoint remains the default. The pilot bundle includes per-game results in `review_held_out.json` and `review_historical.json`, per-action comparisons in `action_diagnostic.json`, and training configuration and provenance in `run.json`.

## Placement attention with and without search

Plain `uv run demo` uses the placement MCTS controller. The
`legacy-attention` controller loads a placement checkpoint and makes one policy
evaluation per ordinary decision. It selects among reachable placements admitted
by the immediate survival and bank rules. The native pathfinder also supplies the
keys. The paired fits started from the MCTS-trained `1v1_placement_az/ckpt-1325`
weights and changed the placement ranking using offline matched continuations.

```bash
uv run demo --controller legacy-attention --checkpoint checkpoints/survival_pairs_01 --garbage-chance 0
```

On the same 24 development seeds from reset, zero garbage, capped at 384 locks:

| Single-pass checkpoint | Survived cap | B2B breaks | Realized attack | Payable ending bank | Locks | Total APP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ckpt-1325 | 2/24 | 7 | 2,822 | 85 | 5,299 | 0.549 |
| survival_pairs_01 | 6/24 | 7 | 3,103 | 506 | 5,682 | 0.635 |
| survival_pairs_02 | 6/24 | 4 | 3,188 | 525 | 5,994 | 0.619 |

These figures come from batched native rollouts. The two fitted players tie on
survival count. The second played more locks and broke B2B less often, while the
first had higher pooled total APP. Neither passes the zero-garbage acceptance run.
The measurements and per-game records are in
`docs/diagnostics/2026-11-29-total-app/comparison01.json` and `comparison02.json`.

## Active-bank geometry residual

The optional `checkpoints/survival_pairs_02_active_geometry` bundle pairs the frozen
`survival_pairs_02` weights with the `trajectory_active02.npz` geometry residual.
The loader checks the residual payload, model shards, index, and objective profile against
the manifest. The residual adds to the attention logits when the board is fully known,
the B2B bank is active, and pending garbage is zero. Exact admission still governs play.

```bash
bundle=checkpoints/survival_pairs_02_active_geometry
uv run survival-first evaluate --controller legacy-attention --checkpoint "$bundle" \
  --geometry-residual "$bundle" --chance 0 --episodes 4 --steps 192
uv run demo --controller legacy-attention --checkpoint "$bundle" \
  --geometry-residual "$bundle" --garbage-chance 0
```

The same parent model can be supplied from `checkpoints/survival_pairs_02` with the
geometry bundle selected explicitly. In a demo duel with an explicitly supplied
`--opponent`, the option applies to the primary player. A self-play duel uses the same
configuration for both sides.

On the 24 development seeds capped at 384 locks, the residual survived 7 games,
made 3 B2B breaks and reached 0.631 total APP. Its parent survived 6 games,
made 4 breaks and reached 0.619. The native rollout records are in
`docs/diagnostics/2026-11-29-total-app/comparison_trajectory_active02.json`.

The evaluation JSON records `hold_uses`, `hold_swaps` and `first_hold_lock`
from the serialized actions that reached the game. Lock numbers start at one.
On zero-garbage seeds 0, 1 and 2, the active geometry bundle used hold on
71/192, 84/192 and 48/144 locks. It survived the first two games, with zero
B2B breaks and zero deadline misses across the three. Use the same bundle for
the policy and its residual.

```bash
P=checkpoints/survival_pairs_02_active_geometry
uv run demo --controller legacy-attention --checkpoint "$P" --geometry-residual "$P" --garbage-chance 0
```
