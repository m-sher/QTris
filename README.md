# QTris

The survival-first player has a separate training pipeline and CPU controller. [Train, evaluate and play the survival-first player](SURVIVAL_FIRST.md)

Vision-transformer reinforcement-learning agent for modern Tetris, trained by behavioral
cloning from a fast C beam-search oracle then refined with AlphaZero-style MCTS, in
a Tetris environment added here as a subtree (mine).

## Watch the best games

```bash
uv run demo --replays
```

Pick a dated run from the dropdown. Press Space to play or pause, use the arrow
keys to step one lock at a time, or drag the timeline to a clear. The board,
hold and preview show the game at that lock. **Generated APP** counts attack
already produced per piece before garbage cancellation. **Banked B2B per piece**
shows the current surge potential. At the completed horizon, **Total APP**
adds the surviving player's payable bank to generated attack per piece.
A death forfeits the bank. An early controller stop leaves total APP unknown.
A paid surge moves into generated attack and leaves the bank. The replay uses
pieces placed as its denominator. The evaluation group uses all pieces placed
across its games.

Public policies see the hold and five previews. The offline oracle also sees
future draws. Zero-garbage evaluations save verified improvements by policy
category and game length, and track group records on matching seeds. Earlier
records stay in the dropdown. Reopen the gallery to see new records.
The checkout stores replays in `src/qtris/demo/best_replays/`.

The current placement agent (AlphaZero-style MCTS, trained by 1v1 self-play), ranks env's legal candidate placements optimizing APP while handling incoming garbage:

https://github.com/user-attachments/assets/c9977fe0-0242-44c0-862b-2001b0db2b20

## Overview

The model is a **vision-transformer encoder**: the board is cut into patches by a small
CNN, the piece queue and the back-to-back/combo/garbage (BCG) scalars become tokens, and
paired cross-attention decoder layers mix board and piece representations. The
`PlacementPolicyValueNet` head **ranks the env's legal candidate placements** (up to 128)
by cross-attention and scores the state, one merged policy + value net. It is bootstrapped
by behavioral cloning against a C beam-search oracle (`CB2BSearch`), then improved with
**AlphaZero-style MCTS** self-play (single-player and 1v1).

## Training & data pipeline

- **Pretraining (BC):** distill the beam/oracle datasets into a policy (and value). Soft
  cross-entropy to the oracle's per-candidate scores; value regresses the oracle return.
  `uv run pretrain`.
- **AlphaZero-style MCTS:** PUCT self-play with a multi-generation replay buffer; the policy
  imitates the search visit counts and the value regresses the search-bootstrapped return.
  `uv run train --mode 1v1` to rotate an opponent pool of past checkpoints.
- **Data generation:** collect expert datasets with the C beam search, or **DAgger**
  (roll a trained policy forward and relabel its states with the oracle).
  `uv run datagen [--dagger]`.

The expert throughout is the C beam-search engine `CB2BSearch`.

## Quickstart

```bash
uv sync                                                    # install (requires Python 3.11)

# Behavioral-cloning pretrain from the beam/oracle dataset
uv run pretrain

# AlphaZero-style MCTS self-play
scripts/run_1v1_az.sh                                      # self-play with opponent pool

# Generate / relabel training data
uv run datagen --num-steps 200000
uv run datagen --dagger --checkpoint checkpoints/placement_pretrained_policy

# Watch a checkpoint play (pygame)
uv run demo
uv run demo --mode 1v1 --opponent checkpoints/placement_pretrained_policy
```

Run any command with `--help` for the full flag surface (MCTS knobs, garbage schedule,
garbage traces, etc.).

The selected live public MCTS checkpoint is available at `checkpoints/latest`.

```bash
uv run demo --controller public-mcts --pc10-planner closed2649 --checkpoint checkpoints/latest
```

To change this selection, use the publisher documented in the [checkpoint repository](checkpoints/README.md).

Both demos load the checkpoint's critic heads and saved search profile, disable Dirichlet
noise, and choose moves greedily. Copy the checkpoint's `.objective.json` sidecar (or its
directory's `objective.json`) with its weights. Search defaults come from that profile;
without one, the budget is 256 simulations and 8 leaves per round. Explicit CLI flags
override the budget. Solo `--num-simulations 0` selects raw greedy policy without the risk
gate. Solo garbage uses the chance model or supplied traces; 1v1 garbage comes from the
opponent.

The 1v1 trainer credits B2B-building attack and recovery combos, with a 24-placement
own-death risk gate.
See [the training guide](ATTACK_RISK_TRAINING.md) for the C rebuild, initializing from
a selected checkpoint with a fresh optimizer and opponent pool, and evaluating the run.

## Environment

`tetrisenv/` is a subtree of [TFTetrisEnv](https://github.com/m-sher/TFTetrisEnv).
It provides `PyTetrisEnv` and `PyTetris1v1Env` (tf-agents environments implementing modern
Tetris: SRS rotation, hold, garbage, back-to-back/combo scoring) plus the C
`b2b_search` core (a beam-search oracle and a PUCT MCTS engine) exposed to Python through
`CB2BSearch` and `qtris.search.cmcts`.
