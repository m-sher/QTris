# First-party public MCTS training labels

`public_mcts_labels.py` exports the existing placement inputs from saved QTris
MCTS key traces. It independently replays the source keys, boards, public queue,
and scoring, then binds each executed search action to an exact native outcome
class. Classes share the same board, known post-lock queue and lock effects.
A different valid key path to the same outcome can share the class. Fallback,
forced-only, unmatched and capacity-limited roots receive no policy
supervision. The legal input mask stays separate from the admitted outcome
classes used by the policy loss.

The executed policy is a one-hot label. When the archive includes native
visits, a second distribution independently replays and aggregates those keys
by exact outcome class. A missing distribution stays masked. The soft target
represents visits among the reported native final-gate choices. It does not
assert a preference order for zero-visit moves or determine safety at playback.
The co-recorded one-hot and visit distributions can be compared separately.

The root-inclusive value is the discounted sum of generated attack and changes
in payable bank from the executed trajectory. Each lock receives its own
discount. Payable is zero after death. If a break pays the bank in generated
attack, the simultaneous loss of payable cancels that prior credit. The
export records each component, productive attack, horizon length observed,
death, and masks separately. A cap or interruption before the horizon is
right-censored, while actual death resolves the target with zero later
rewards. The search-only value mask excludes windows containing any
unconfirmed search action. The defaults are gamma .99 and horizons 16, 48,
and 96.

The eight archived evaluation seeds are permanently diagnostic in this
export path. All other assignments are by whole game seed. The old 256
trace exported 1,536 exact selected-action rows, 1,416/1,160/776 resolved
value rows, and zero fit rows. Its total-reward MCTS counterpart chose a
different exact outcome on ten of 139 matched public roots. The older Sold
rank dataset shared zero exact network observations.
[Diagnostic split and coverage](mcts_expert_iteration_diagnostic08_01.json)

The fresh 12-game export has 2,304 executed targets and 39,094 keyed visit
entries, all matched exactly. It uses nine train seeds and three validation
seeds. Resolved value rows are 1,593/1,305/873 train and 531/435/291 validation
at horizons 16/48/96. None of its seeds overlap the eight reserved games.
[Fresh split and coverage](mcts_expert_iteration_labels12_01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
uv run --no-sync python "$D/public_mcts_labels.py" \
  "$D/mcts_expert_iteration_train12_01.json" --expected-episodes 12 \
  --output "$D/mcts_expert_iteration_labels12_01.npz" \
  --validation-seed 1316331016 --validation-seed 1783899172 \
  --validation-seed 883171212
```

`fit_public_mcts_prior.py` uses the existing frozen-decoder fitter on
seed-disjoint rows and changes only the final policy projection. It validates
the teacher checkpoint hashes and checks every other model weight for exact
unchanged equality. The value and hazard outputs use the frozen trunk and
heads. The fit report records train/validation classification agreement,
cross-entropy and Brier score, including agreement with the executed choice
when the soft target is used. The value arrays are available for a separate
fit and are not used by this entry point.

```sh
uv run --no-sync python "$D/fit_public_mcts_prior.py" \
  "$D/mcts_expert_iteration_labels12_01.npz" \
  checkpoints/survival_sold_pc18_distill_01 /tmp/qtris-mcts-prior \
  --target visits
```

Label fit and validation measure agreement with the first-party teacher.
Gameplay acceptance separately requires fresh disjoint seeds, executable
keys, survival, bank preservation, productive and total APP, and complete
100 ms decision timing.

### Oracle cycle distillation

The archival planner sees entire seed streams. It found 56 qualifying
100-lock trajectories among 120 fresh resets. Their 5,600 moves have
separate native outcome-class and game-core checks. Training takes the
public board, active, hold, five previews and counters. Seed modulo four
equal to zero selects the validation fold. The score-top-only fit
preserves every other model weight.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
uv run --no-sync python "$D/fit_oracle_prior.py" collect \
  "$P/oracle_book_361200_100.jsonl" "$P/oracle_book_361200_100_outcomes.json" \
  /tmp/qtris-pc-class-targets.npz
uv run --no-sync python "$D/fit_oracle_prior.py" fit /tmp/qtris-pc-class-targets.npz \
  checkpoints/survival_sold_pc18_distill_01 /tmp/qtris-pc-class-checkpoint
```

The original, final-projection fit and public afterstate prior scored
1.0208, 1.0208 and 1.0091 total APP on the same eight fixed-search games.
Real-key reports are `distilled_mcts_total256_gpu08.json`,
`oracle_prior_total256_gpu08.json` and `oracle_afterstate_total256_gpu08.json`.
The independently fitted early afterstate model and its public board
support are described in `oracle-afterstate.md`.
