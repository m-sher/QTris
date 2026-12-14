# QTris

The survival-first player has a separate training pipeline and CPU controller. [Train, evaluate and play the survival-first player](SURVIVAL_FIRST.md)

Vision-transformer reinforcement-learning agent for modern Tetris, trained by behavioral
cloning from a fast C beam-search oracle then refined with AlphaZero-style MCTS, in
a Tetris environment added here as a subtree (mine).

## Watch the best games

```bash
uv run demo --replays
```

Press **Tab** to search by title, date, seed or source. Use Up and Down to
choose a game and Enter to open it. Space plays or pauses, Left and Right
step one lock, and minus and plus change speed. Drag the timeline to inspect
clears, incoming garbage, pushes and cancellations.

**Generated APP** counts attack already produced per piece before garbage
cancellation. **B2B bank potential** shows how much the current bank could pay.
At the completed horizon, **Total APP** includes the surviving player's
change in payable bank since the start of the replay, divided by locks.
A death forfeits the bank. An early controller stop leaves total APP unknown.
A paid surge moves into generated attack and leaves the bank. The replay uses
pieces placed as its denominator. The evaluation group uses all pieces placed
across its games.

Public policies see the hold and five previews. The offline oracle also sees
future draws. Zero-garbage evaluations save verified improvements by policy
category and game length, and track group records on matching seeds. Earlier
records stay in the gallery. Reopen it to see new records.
The checkout stores replays in `src/qtris/demo/best_replays/`.

To inspect a local TETR.IO bot recording, pass its JSON file to
`uv run demo --replays PATH`. The same playback controls step through
pre-move snapshots in file order, including discarded plans. The viewer
shows the recorded inputs and round tags. It leaves the file untouched
and does not infer missing moves or score the game from partial boards.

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

Help follows the selected mode. Try `uv run demo --mode 1v1 --help`,
`uv run demo --controller public-mcts --help` or `uv run datagen --dagger --help`.

In a live game, press **Space** to pause, **Right** to step, **R** to restart
with the same seed or **S** to open settings. Set a pieces-per-second cap
or leave it blank to follow the display loop (up to 60 updates per second).
Pace changes apply to the current game.
Changing MCTS simulations or leaves per round starts a fresh game. In a duel,
an edited search setting applies to both players.

Solo placement, legacy attention and survival-first demos accept
`--garbage-traces DIR`. Use `--trace-tier NAME` to select a child directory.
Otherwise, the demos use nonempty `.npy` traces directly in `DIR` first,
then the last populated child directory in alphabetical order.

When a placement MCTS game ends, save the recording as an MP4 or skip saving
to watch it with the same playback controls as the gallery.

The selected live public MCTS checkpoint is available at `checkpoints/latest`.

```bash
uv run demo --controller public-mcts --pc10-planner closed2649 --checkpoint checkpoints/latest
```

To change this selection, use the publisher documented in the [checkpoint repository](checkpoints/README.md).

Public MCTS defaults to 128 simulations and 8 leaves per round, or 256 and 16
with a PC10 planner. The placement MCTS demos load the checkpoint's critic heads
and saved search profile, disable Dirichlet noise and choose moves greedily.
Copy the checkpoint's `.objective.json` sidecar (or its directory's
`objective.json`) with its weights. Without a profile, the placement budget
is 256 simulations and 8 leaves per round. Explicit CLI flags
override the budget. In solo placement MCTS, `--num-simulations 0` selects
raw greedy policy without the risk gate. Public MCTS keeps its root checks
at zero simulations. Solo placement accepts a garbage chance or supplied
traces. In 1v1, garbage comes from the opponent.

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
