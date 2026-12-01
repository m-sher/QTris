# GPU fine-tune of the MCTS fallback attention

The candidate set the development cohort record at **1.1250 total APP**.
It lost 52 credits to the frozen reference on replication and finished
the full 16-game panel at **1.08138**, versus **1.08691** for the frozen
parent. Every game survived all 192 locks with zero B2B breaks or
deadline misses. The selected live checkpoint remains the parent.

## Fit and checkpoint evidence

The fit sampled 2,048 action-label rows from 14 training seeds in the
earlier 512-lock salvage and eight-game replication traces. The 1,024
validation rows came from two other seeds. The development and
replication panels used 16 seeds disjoint from both splits.

The RTX 3080 Ti completed 128 Adam steps with batch 16 and learning
rate 0.00002. The target was the recorded executed action, pooled by
admitted physical action class. The loss included a KL anchor to the
parent's policy and a penalty for changes in value and risk predictions.
Validation cross-entropy fell from 2.1905 to 2.1412. Top agreement moved
from 64.36% to 64.16%.

A CPU-only comparison of the saved checkpoint shards independently
found 303 model tensors. Only the ten tensors in the final piece
decoder's cross-attention layer changed, with a maximum absolute
change of 0.00250231. The other 293 tensors and the objective sidecar
matched byte for byte. The changed shared features can still affect
value and risk predictions.

The exact evaluated checkpoint is preserved locally at
`checkpoints/survival_attention_fallback_01/ckpt-1`, in checkpoint-repo
commit `65c448f`. Its data SHA-256 is
`f02e6390937621325c74f264a116c740265142c0ed9d0596520dc8648dc4d538`.
The fitted label archive is `hybrid_policy_labels16_01.npz` with SHA-256
`ce39d841dfa5389107c8f59bbe6c6e848246b2493ecdadde24fd66a120b037c3`.
The tensor audit records the parent and candidate index, data and
objective fingerprints. Both gameplay traces record the audited
candidate fingerprint. [Training code](fit_attention_fallback.py) · [Fit receipt](attention_fallback_fit01.json) · [Tensor audit](attention_fallback_fit_verified01.json)

## Matched gameplay

Closed2649 used the same seeds, public graph, opening table, score
objective and fallback settings. The profile allows up to 256 simulations
with 16 leaves each round, an 88 ms fallback budget and a 100 ms serialized
deadline. The newer from-reset parent used the same visible-survival guard
library as the candidate. The frozen reference predates this guard.
No guard made a rescue move in any of these traces.

| Panel | Candidate realized + payable | Candidate APP | Frozen parent APP | Newer parent APP |
| --- | ---: | ---: | ---: | ---: |
| Development 8 × 192 | 1,324 + 404 | 1.12500 | 1.10221 | 1.05534 |
| Replication 8 × 192 | 1,208 + 386 | 1.03776 | 1.07161 | 1.04167 |
| Pooled 16 × 192 | 2,532 + 790 | 1.08138 | 1.08691 | 1.04850 |

Relative to the frozen parent, paired gains were +35 and −52 credits
on development and replication, for −0.00553 APP overall. The exact
paired seed-bootstrap 95% interval was [−0.02539, +0.01432].
Relative to the newer parent the same differences were +107 and −6,
for +0.03288 APP with interval [−0.00553, +0.07813]. Development drove
the advantage on the newer reference, and replication trailed both.
The two parent measurements on the same 16 seeds differed by
0.03841 APP. Time-bounded search can make different decisions between
repeats even with the same nominal budget.

The independent scalar rules and game core agreed on all 9,216 locks
across candidate and references. The longest serialized candidate
decision took 91.78 ms. The frozen-parent comparison first diverged on
15 MCTS moves and one warm book move. The candidate made 140 perfect
clears across the two panels, versus 135 for the frozen parent and
122 for the newer parent. The completed zero-garbage panels establish
survival and B2B parity through 192 locks. They leave longer-horizon
gain and play under incoming pressure untested.

The gallery retains the new development record, represented by seed
915569661 at 1.24479 APP, and the verified historical pooled reference.
The candidate pooled panel scored below that cohort record. The
gallery frames for both saved records match the independently
replayed source keys, boards and scores. [Development gallery](../../../src/qtris/demo/best_replays/3dc0b91150307b85926e7fac.json.gz) · [Historical gallery](../../../src/qtris/demo/best_replays/f31b078aaf519f5877ad8fde.json.gz)

The evidence supports keeping the current live checkpoint. A repeat
would need new fixed seeds, paired execution with alternating arm
order, and a longer horizon to tell whether a gain persists.

[Development trace](attention_fallback_dev08.json) · [Replication trace](attention_fallback_rep08.json) · [Newer reference](public_finish_closed2649_visible_survival16.json) · [Pairing and source fingerprints](attention_fallback_comparison01.json) · [Independent gameplay receipt](attention_fallback_keys_verified01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
C=checkpoints/survival_attention_fallback_01
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$D/verify_attention_fallback_fit.py" \
  checkpoints/survival_sold_pc18_distill_01/ckpt-1 "$C/ckpt-1" \
  "$D/hybrid_policy_labels16_01.npz" "$C/paired_fit.json" /tmp/attention-fit-check.json
uv run --no-sync python "$D/verify_coupled_bags.py" /tmp/attention-keys-check.json \
  "$D/attention_fallback_dev08.json" "$D/attention_fallback_rep08.json" \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_closed2649_visible_survival16.json"
```
