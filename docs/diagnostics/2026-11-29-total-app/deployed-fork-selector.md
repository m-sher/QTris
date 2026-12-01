# Natural fallback forks for training

The selected arm of the sparse 192-lock panel supplies 16 fork roots,
two per seed. Each has two distinct, executable, bank-preserving first
actions that pass both exact public coverage and the selected
checkpoint's native risk gate. No continuation return entered root
or challenger selection. [Frozen candidate file](deployed_fork_candidates01.json)

The prescoring plan identified 686 mature, nonempty ordinary MCTS
roots with an occupied hold, a surviving preserving recorded action,
and at least 32 archived locks including the root. It hash-ranks the
eligible locks within locks 1–96 and 97–161 for every seed. The
scoring stage enforces a 32-lock gap before trying late roots.
All 16 first eligible choices passed, and the smallest actual gap
was 40 locks. The other 670 eligible roots were not scored. These
eight seeds are reserved for training. The previous closed2649,
fresh512 and sparse512 seeds were confirmed disjoint.
[Prescoring plan](deployed_fork_plan01.json)

The archived games did not store candidate visits. The selector
reconstructs the full public position from the played prefix and
reruns one compatible public determinization using the original
checkpoint, 16 leaves per round and the archived count of committed
simulations. Counts ranged from 160 to 224. The selector only
compares distinct physical effects with positive rerun visits and
an open final native gate. It picks the highest-ranked of the first
three eligible challengers that differs in the immediate clear or
the best surviving preserving next clear. When those three have
the same clear prospects, it picks the highest-ranked physically
distinct challenger. The next-clear comparison uses known pieces
and an occupied hold. It has no access to a newly revealed piece.

Fifteen challengers rank second among admitted physical classes
and one ranks third. Three change the immediate clear and nine
change the next clear's attack; the three immediate differences
are within those nine. The other seven change the placement
effect. Raw predicted 24-lock risks across both actions range from
0.00675 to 0.03954. The receipt records predicted risk separately
from the native eligibility flag. The scorer verified both first
actions in the original game core and against independent movement
and scoring. A second CPU-only pass replayed all 1,536 selected-arm
archive keys and the 32 frozen actions, using a new lawful next
piece for the latter.

The candidate file pins the source and plan hashes, checkpoint
fingerprint, public boards, exact hold and bag remainder, factual
and alternative keys, and their first-lock effects. It omits the
newly revealed preview. Offline visits are a means of selecting
plausible alternatives. Their timings and continuation returns are
outside this selector.

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
uv run --no-sync python "$D/deployed_fork_selector.py" \
  "$D/sparse_projection_192_08.json" "$B/deployed_fork_plan_rerun.json"
uv run --no-sync python "$D/deployed_fork_selector.py" \
  "$D/sparse_projection_192_08.json" "$B/deployed_fork_plan_rerun.json" \
  --candidates "$B/deployed_fork_candidates_rerun.json" --device /GPU:0
```
