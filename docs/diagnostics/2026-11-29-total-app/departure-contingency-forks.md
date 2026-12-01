# Clean H48 continuations after an exact fourth-placement improvement

The exhaustive fourth-placement study found seven arm roots where its
best first move beat the upper bound for the factual first. The same
seed, lock and physical state appeared in both arms once. The frozen
cohort represents it with the selected source and contains six roots
from five seeds. Every root has at least 48 locks available under its
original cap. The proposed key follows the original oracle's stable
native order after coverage and shortest-key ties.

The first action in each arm is fixed before the seventh piece is
visible. Each possible reveal receives one matching independently
generated legal continuation of its current bag and new shuffled bags.
The branch selector reads the actual next public preview only after the
first move. If that arm has a certified route for the reveal, it
executes those six placements with exact live admission. Otherwise it
resumes the selected closed2649 attention and MCTS immediately. The same
selected hybrid takes over after every completed certificate. Both
arms restore the actual public history. The pre-root search cache and
private planner attempts are reset in both arms.

CPU preflight checked 6,678 original prefix locks and 94 forced locks
over 46 arms. All 23 paired worlds admit both first actions and eight
proposed paths certify a twelve-credit return on their particular
reveal. These are worlds at prospectively fixed teacher positions and
use the exhaustive oracle for action choice. The experiment estimates
the matched continuation consequence of those actions. The bounded
policy has its own timed receipt.
[Frozen plan](departure_contingency_forks48_plan01.json) ·
[Independent CPU preflight](departure_contingency_forks48_smoke01.json) ·
[Bounded policy](pc_patterns/departure-contingency.md)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/departure_contingency_forks.py" \
  prepare "$D/live_fork_survival_confirm512_16.json" "$P/departure_seven_worlds02.json" \
  "$D/departure_contingency_forks48_plan01.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/departure_contingency_forks.py" \
  smoke "$D/live_fork_survival_confirm512_16.json" "$P/departure_seven_worlds02.json" \
  "$D/departure_contingency_forks48_plan01.json" "$D/departure_contingency_forks48_smoke01.json"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/departure_contingency_forks.py" \
  run "$D/live_fork_survival_confirm512_16.json" "$P/departure_seven_worlds02.json" \
  "$D/departure_contingency_forks48_plan01.json" "$D/departure_contingency_forks48_01.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/departure_contingency_forks.py" \
  verify "$D/live_fork_survival_confirm512_16.json" "$P/departure_seven_worlds02.json" \
  "$D/departure_contingency_forks48_plan01.json" "$D/departure_contingency_forks48_01.json" \
  "$D/departure_contingency_forks48_verified01.json"
```
