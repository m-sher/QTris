# Productive-attack 1v1 training

The learner credits B2B-building attack and ordinary recovery combos, with a separate
own-death risk gate. The behavior goal is greater than 1.1 productive APP through
setups and B2B-building combos. Code checks do not establish that playing strength.

## Launch and resume

The launcher builds the native extensions before starting the trainer:

```bash
scripts/run_1v1_az.sh
```

Training writes to `checkpoints/1v1_placement_az`. If that directory is empty, it
initializes the encoder and policy from `checkpoints/placement_pretrained_policy`
when available. Without pretrained weights it starts from random initialization.
Attack output starts at zero; candidate risk curves start at 5% cumulative death
probability at placement 24. These are initialization priors.

Subsequent launches resume the encoder, policy, critics, optimizer, generation counter
and opponent pool. Replay and unfinished games start empty. The current objective
and search profile must match; unsupported objective profiles are rejected without
conversion. There is no alternate checkpoint discovery or migration chain.
An interrupted initialization that leaves files without a training checkpoint is
rejected; restore a complete checkpoint or use an empty destination.

The launcher sources `.env`, writes its log and PID under `logs/`, and forwards CLI
arguments. Defaults are 16 games, horizon 64, 256 simulations, eight leaves per round,
batch 512, four epochs, 512-placement game cap, evaluation every 20 generations and
14-step attack targets. Gamma is 0.97, attack weight 0.006, risk threshold 0.10, and Q
normalization is enabled. Training uses root noise. Reward shaping and death weight
are zero. The shared search uses committed-visit-weighted current child values.

`--init-checkpoint` explicitly imports current model weights into an empty destination
with fresh optimizer, replay, generation and pool. Current attack/risk models retain
both critics; pretrained models copy encoder and policy only. `--checkpoint-dir`
selects an explicit destination. Neither option changes the automatic checkpoint names.

## Pretraining labels

Datagen exports oracle root scores at the final search frontier. Pretraining and data
append require the `oracle_scores.json` contract. Regenerate or relabel old data into
a fresh dataset before pretraining; adding a manifest to existing labels is invalid.
This correction affects newly trained weights. Resuming 1v1 self-play does not perform
oracle pretraining or automatically alter existing weights.

## Demo

Copy the canonical checkpoint directory with its objective sidecars, then run:

```bash
uv run demo --garbage-traces garbage_traces/
```

The demo defaults to `checkpoints/1v1_placement_az`, its saved search profile
and seed 0. It reads nonempty `.npy` traces from the selected directory or,
if there are none, from the last populated tier in name order. Select a
specific tier with `--trace-tier NAME`. The demo disables Dirichlet noise
and move temperature.
Use `--num-simulations` and `--leaves-per-round` to override the saved budget.
Press **S** during play to edit these settings and restart on the same seed.
Use `--garbage-chance 0.15` without a
trace argument for random garbage. Both demos share the training search implementation.

The solo demo uses a 50-hole death limit and 512-placement display limit. Its
`--num-simulations 0` selects raw greedy policy without survival gating; the 1v1 demo
requires positive simulations. `--checkpoint` can explicitly select the pretrained
policy, a checkpoint prefix or a pool snapshot. Each 1v1 player loads its own profile.
Risk weights without a matching current objective profile are rejected.

## Reward and survival rules

A B2B-building clear receives `0.006 * raw_attack`. An ordinary clear receives the
same credit when the pre-move B2B counter is -1 and the pre-move combo counter is at
least 0. This rewards recovery combo continuations. Non-clears, ordinary combo openers,
and actual B2B-breaking clears receive zero, including any surge. All physical attack
still cancels garbage and reaches the opponent. There is no hand shaping or duel reward.
Productive APP continues to count only B2B-building attack.

Own death ends the attack return with zero bootstrap. There is no terminal death
penalty or height/hole shaping. Survival is learned through the separate risk head
and enforced through the search gate.

The attack critic is linear. Its default target sums 14 discounted action rewards
with gamma 0.97, followed by the learner's state-value bootstrap. Both players'
bootstrap states are evaluated by the same learner before updates. Own death keeps
the final credited attack and sets the bootstrap to zero.
A cap or opponent death uses the
actual state after the last placement and garbage exchange, captured before reset.

The risk head predicts conditional own-death hazards for 24 placements per
candidate. Training supervises the chosen action with observed survival/death and
masks unobserved future placements. Opponent death does not label the surviving
player safe for another 24 placements. Simultaneous death is positive own-death
evidence for both players.

At every search node, a breaking action changes an active B2B counter (at least 0)
to -1. Ordinary clears with B2B already inactive do not break a chain.

1. Exclude known immediate deaths if any legal action survives the simulated step.
2. If any surviving preserving choice has at most 10% predicted death risk, exclude
   breaks. Otherwise all immediately surviving actions may be explored.
3. Credited-attack PUCT explores the admitted choices.
4. Final action selection uses conditional tree-risk estimates to rank the admitted
   choices. It uses choices at or below 10% tree risk when available, otherwise the
   minimum, with a numerical tie tolerance of 1e-6.
   Prefer preserving moves within that set. Visit targets, temperature sampling, and
   fallback selection all obey the final mask.

Policy cross-entropy and the policy KL diagnostic normalize over all legal moves.
Their targets remain gated, so a single eligible target can still train the policy.

`--risk-threshold` sets the safe probability threshold.
`--gamma`, `--n-step`, `--value-coef`, and `--risk-coef` control target/loss settings.
The 24-placement horizon is part of the versioned model contract.

Break admission uses the network's action-risk curves with known immediate death
overriding them. Those forecasts remain unchanged by search visits. Final selection
uses a separate conditional tree-risk estimate, refined by shifting and averaging leaf
curves over simulated continuations. This estimate is conditional on the search's
omission of future garbage; it is not a calibrated real-play death probability.
Virtual visits affect selection only. Completed backups, including terminal-only
rounds, count toward the exact simulation budget.

## Evaluate the deployed run

The trainer emits at most 35 scalar series, plus W&B's standard system metrics.
Unavailable event averages are omitted. Run settings remain in the run config.

- `attack`: `total_app`, `productive_app`, `surge_app`
- `optimization`: `policy_loss`, `value_loss`, `entropy`, `update_kl`,
  `explained_var`, `grad_norm`
- `risk`: `loss`, `predicted_h24`, `death_rate_h24`, `brier_h24`, `observed_h24`,
  `censored_fraction_h24`
- `gameplay`: `avg_b2b`, `b2b_at_death`, `chain_run_len`
- `counts`: `n_deaths`
- `gate`: `breaks_chosen`, `break_risk_reduction`
- `outcomes`: `win_rate_vs_ref`, `ref_decisive`
- `search`: `seconds`, `inference_calls`, `inference_batch_utilization`, `max_depth`,
  `eligible_candidates`, `top1_visit_share`, `effective_root_alternatives`
- `progress`: `generation_seconds`, `optimization_seconds`, `updates`, `buffer_size`,
  `completed_games`

Training APP metrics count the learner's realized attack. The training series
`attack/total_app` excludes any unpaid bank. Productive APP measures attack from B2B-building
clears. Other attack is total minus productive minus surge. Read productive APP
alongside learner deaths, chain length, and B2B at death. Reference win rate and
its decisive-game count describe the most recent reference evaluation.

Risk calibration scores break-admission forecasts on observed learner outcomes. Brier
scores never score censored futures as safe. Value loss and explained variance describe
the credited-attack critic. Entropy and update KL describe the policy over legal moves.

Root visit statistics average over learner searches with committed visits, including
visits to moves excluded by the final gate. The top share measures concentration
on one action. Effective alternatives equal the reciprocal sum of squared shares
at each root. A uniform four-way split gives four effective alternatives.

Search timing and inference counts sum both players' collection searches, including
root evaluations. Batch utilization is useful rows divided by padded row capacity.
Reference evaluation is excluded from these search metrics but included in generation
time. Optimization time includes minibatch preparation, updates, and policy KL
measurement. Collection diagnostics are also emitted during replay warmup and
generations with no completed games.

Opponent ratings remain in the checkpoint's `pool/ratings.json`; they are not emitted
as individual W&B series. Per-generation board images are not logged.

The gate enforces the rule against its risk estimates. Its usefulness depends on
learning calibrated risk. The search simulation still omits future opponent attacks
and extends the hidden piece queue using the copied game RNG; those modeling
limitations remain outside this implementation. Local smoke-test timing does not
predict throughput on the separate training machine.
