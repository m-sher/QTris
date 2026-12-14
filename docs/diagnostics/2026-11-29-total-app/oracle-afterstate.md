# Public afterstate opening prior

The NumPy policy ranked the oracle's exact outcome first on **218/640 held-out
early locks (34.1%)**, compared with 20.9% for the parent attention policy, 20.5%
after fitting its final projection, and 23.0% for native board cost. Early means
the first four positions of a recorded oracle cycle. Top-three accuracy was
57.5% and mean reciprocal rank was 0.497. By position within the four-lock
window, top-one accuracy was 21.9%, 28.1%, 38.1%, and 48.1%.

Four separate 200-lock oracle games from the same source book gave 33.4% early
top-one accuracy over 320 targets, compared with 24.7% for native board cost.
Both sets compare exact executable outcome classes. The oracle could see the
entire stream when selecting its target. These results measure imitation on
oracle positions. They do not establish a gameplay or attack improvement.

## Inputs and support

The source has 5,600 verified locks from 56 qualifying oracle games. The fit
uses 40 train seeds and 16 validation seeds, with `seed % 4 == 0` reserved for
validation. The scorer abstains when the root has more than four occupied rows of
height, more than 12 blocks, unobserved cells, or pending garbage. There are
2,590 labelled roots inside that support, including all 640 early validation
targets. On the matched fixed-256 parent trajectories, 282/1,536 roots were inside
the geometric threshold, including 250 after the first four gameplay locks.

The model fits a within-root softmax over native alive, B2B-preserving outcome
classes. It combines a small dense geometry score and hashed interactions among
the candidate low rows, mirror-mapped feature patterns, and the visible next
active, hold and preview pieces. The fit uses no seed, oracle cycle index, future
draws, or game score as policy inputs. Spinning or clearing only reaches the
features through the exact public candidate's board and immediate outcome.

The production controller accepts a generic predictor callback. The diagnostic
adapter uses the controller's already enumerated exact afterboards and effects.
It subtracts the mean auxiliary logit among scored executable keeps and adds
the weighted offsets to the network's root logits. Unmatched or ineligible
candidates retain their original logits. Existing admission, value, risk and
leaf policy evaluation apply as before. The optional anytime controller uses
the same offsets for its root policy and its prior-only result.

A no-TensorFlow check matched the production candidate adapter to the independent
native rollout on 4,055 outcomes across 82 covered roots. The adapter abstained
on the other 98 sampled roots. Score preparation and mapping took 0.57 ms median
and 0.70 ms p95 in that single-thread offline probe. The typical centered
auxiliary score had a standard deviation of 2.22 logit units across legal
outcomes. Weight 1 is a deliberate initial experimental setting.

## Reproduce

```bash
D=docs/diagnostics/2026-11-29-total-app
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$D/oracle_afterstate.py" \
  "$D/pc_patterns/oracle_book_361200_100.jsonl" "$D/oracle_afterstate_repro.npz"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$D/oracle_afterstate_probe.py" \
  "$D/oracle_afterstate01.npz" "$D/pc_patterns/oracle_book_361200_100.jsonl" \
  "$D/pc_patterns/oracle_book_361400_200.jsonl" "$D/oracle_afterstate_probe_repro.json"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 \
  uv run --no-sync python "$D/public_mcts.py" checkpoints/survival_sold_pc18_distill_01 \
  "$D/oracle_afterstate_total256_gpu08.json" \
  --seeds 111650951 175187614 2087594791 1598700229 1022328764 713490333 142711992 264105543 \
  --steps 192 --device GPU --sims 256 --leaves 8 --total-attack-credit --save-keys \
  --oracle-afterstate-prior "$D/oracle_afterstate01.npz" --oracle-afterstate-weight 1
```

The trained artifact and training manifest are `oracle_afterstate01.npz` and
`oracle_afterstate01.json`. Adapter timings and the second cohort are in
`oracle_afterstate_probe02.json`. The evaluation runner records the model path,
SHA-256 and root-logit weight.
