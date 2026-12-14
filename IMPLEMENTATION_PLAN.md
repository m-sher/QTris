# Placement learning implementation

## Behavior goal

Survive, preserve and build B2B, and exceed 1.1 productive attack per placement by
constructing setups for B2B-building combos. Spend the bank only when preservation
poses unacceptable death risk. Passing code checks does not establish this behavior.

## Search and training

- Use the shared attack/risk MCTS in training and both demos, with 256 simulations
  and eight leaves per round. Current child continuations are weighted by committed
  visits; empirical return and risk backups keep their existing readouts.
- Credit B2B-building attack and ordinary combo continuations with B2B inactive.
  A breaking clear receives no attack credit. There is no death or board-shaping penalty.
- Learn a linear discounted attack value using 14-step targets and gamma 0.97.
  Own death has zero bootstrap. Caps and opponent deaths bootstrap the final state.
- Learn chosen-action conditional death hazards over 24 placements, masking censored
  futures. The search risk threshold is 0.10. Real immediate deaths override predictions.
- Keep policy targets gated while normalizing the loss over all legal candidates.

## Checkpoints and launch

- Use `checkpoints/1v1_placement_az` for the 1v1 learner and demo.
- Initialize an empty destination from `checkpoints/placement_pretrained_policy`
  when available. Copy encoder and policy; initialize the attack and risk heads.
- Resume current training checkpoints with optimizer, generation and opponent pool.
  Explicit current-model initialization into an empty destination retains all model
  weights with a fresh optimizer and pool. Reject unsupported objective profiles.
- Maintain no alternate named-checkpoint discovery or objective conversion paths.
  The profile records settings for exact resume checks and demo inference.
- The launcher builds the native extensions before training starts.
- Launch with `scripts/run_1v1_az.sh`: 16 games, horizon 64, batch 512, four epochs,
  512-placement cap, evaluation every 20 generations, and the shared search defaults.
  Demos use greedy decisions without Dirichlet noise.

## Oracle supervision

Export root scores from the final expanded beam frontier. The teacher's chosen move
must receive a maximum score in the complete nonempty root export. Legal roots absent
from that frontier retain a finite score floor. Do not interpret missing beam coverage
as proven death. Datagen and DAgger save the score contract; pretraining and append
require it. Regenerate or relabel incompatible datasets into a fresh destination.

## Validation

Keep TensorFlow and native-search checks sequential and short. Verify policy transfer,
current checkpoint resume, launcher defaults, demo loading and oracle label contracts
through production entry points. Evaluate actual attack, combo payoff and survival
separately from imitation metrics. The corrected-label policy-head experiment did not
meet the behavior goal and does not establish that full pretraining will solve it.
