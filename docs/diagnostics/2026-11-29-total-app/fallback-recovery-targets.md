# Delayed outcome targets for the attention fallback

A CPU-only test found no basis for fitting a fallback head to predict access to profitable PC10 cycles. The first paid cycle after a return to empty was sparse in the archived games, and public afterboard features performed worse than its training base rate on disjoint seeds. Matched continuations did contain repeatable late attack differences. Those differences gave no advantage over always taking the 640-simulation choice on the available alternatives.

## Checkpoint and previous targets

The deployed `survival_sold_pc18_distill_01/ckpt-1` descends from `1v1_placement_az/ckpt-1325` through two offline paired ranking fits. The last Sold fit ranks exact admitted placement classes at 868 roots. It updates the shared candidate score trunk and the policy projection. The state encoder, candidate decoder, and value head keep their inherited weights. The risk projection itself is frozen, but it also consumes the fitted score trunk. The checkpoint still declares the 14-step productive-attack recovery objective and 24-lock risk horizon. The public controller backs up generated attack plus payable-bank change with a .97 discount. [Paired ranking fits](../../../SURVIVAL_FIRST.md) · [Sold fit](sold-attention.md) · [Original training loss](../../../src/qtris/training/attack_risk.py) · [Distillation variables](distill_preview.py).

First-party MCTS collection exported exact visit distributions and factual 16-, 48- and 96-lock returns. The prior fitter uses only the policy projection and visit targets. A different hybrid experiment fit a factual 24-lock value residual and lowered validation error. Its live APP fell from 1.0566 to 1.0365. The guarded and hybrid policy fits also earned less than the pinned parent. A short PC classifier trained on initialized warm suffixes lost top-one accuracy on natural boards. Compact leaf distillation reproduces parent outputs as labels and previously misclassified 4,186 of 4,268 parent-unsafe near-gate validation leaves as safe. These results motivate measuring the new target before touching the checkpoint. [MCTS export and fit](public-mcts-training.md) · [Hybrid trials](fallback-search-and-learning.md) · [Short PC labels](pc-attention-labels.md) · [Compact leaf diagnostic](../../../build/pc10-research/compact_leaf_student_01.md).

## Factual recovery to a paid cycle

Reconstruct all 7,168 keys in the closed2649 long and two 192-lock panels using the independent scalar rules. Every game reached its recorded cap with a payable bank and zero misses. Keep ordinary mature MCTS decisions with occupied hold, nonempty boards before and after the action, and 40 further recorded locks. The label asks whether the first empty board within 30 following locks begins a ten-lock segment with no intermediate empty board and at least 12 generated-plus-net-bank credits. The last 40 locks of each game are censored for these examples. The feature models read only the candidate afterboard, immediate outcome, elapsed locks since empty and supply already public at the root. The new preview entering after the lock is masked. The target is measured under the factual hybrid continuation, which can resume using its PC planner.

Train on eight 512-lock seeds. Evaluate on 16 distinct 192-lock seeds with the same checkpoint, planner assets and search settings. The seed weighting keeps a single long drought from dominating results. There are 2,342 training states and 1,173 evaluation states. The 409 training positives represent 22 distinct paid-cycle seams, and the 203 evaluation positives represent 11. Adjacent states often share a target seam.

| Target | Positive evaluation rows | Constant Brier | Stock, age and credit Brier | Public board and supply Brier | Public board and supply within-seed AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| First empty in the next 30 | 359 / 1,173 | .2203 | .2220 | .2288 | .463 |
| First empty followed by a ≥12 ten-lock cycle | 203 / 1,173 | .1653 | .1698 | .1784 | .380 |
| ≥12 ten-lock cycle given first empty within 30 | 203 / 359 | .2364 | .2494 | .2734 | .448 |

The paid-cycle geometry model's Brier loss relative to stock, age and credit increases by .0086 with a 95% seed bootstrap interval of [.0026, .0147]. Training only on the first 192 locks of the long seeds leaves 599 states. In that fit, the paid-cycle Brier losses are .1728, .1716 and .1947, respectively. The prefix fit with stock, age and credit reaches .563 within-seed AUC. The geometry and supply model reaches .508. The conditional outcome describes the quality of the *next* opportunity, so a miss can mean that the next empty led to a shorter PC, a lower score or an unfinished cycle. These single-action labels cannot establish that an alternative placement would improve the chance.

## Alternative action outcomes on common tails

Use the existing real-key fork archives. Scalar replay binds every proposed first key sequence to its actual source board, piece, hold and score. Ignore physically identical alternatives and one empty-board root. Within each remaining root the two arms see the same lawful sampled bags and use the same frozen guarded single-pass policy after the first move. That continuation has no book re-entry. Partition its independent bag tails into equal halves. Pick the alternative only when it strictly wins the mean label in one half, score that decision on the other half, then swap the halves. This measures replicate reliability of a sampled action label with hindsight over the first set of bags. It is an optimistic label test before learning from public features.

| Comparison | Distinct physical roots with all paired outcomes | Paired surviving tails | Tails with different PC counts |
| --- | ---: | ---: | ---: |
| 256-simulation ordinary MCTS vs highest prior, H32 | 54 | 216 | 1 |
| 640 vs ordinary MCTS, H32 | 50 | 200 | 0 |
| Eight-world teacher vs ordinary MCTS, H96 | 18 | 201 | 1 |

The eight-world panel began with 27 changed roots and had 11 control deaths and five teacher deaths across the 216 common tails. The H96 repeatability comparison keeps only roots with both arms surviving and preserving on all eight tails. The table counts comparison-tail pairs and the experiments reuse some roots and tails. Near-zero PC incidence differences under the weaker continuation leave almost no matched PC labels.

For the 50 changed 640-simulation roots, the realized attack plus net payable bank from locks 9–32 adds 0.3 credit per cell left at the endpoint and subtracts the same allowance at lock 8. With two independent tails in each half, the label orders the held-out late segment correctly for 52 of 76 decisive half predictions. It earns +0.672 late credits per changed root versus ordinary MCTS, 95% seed interval [+0.191, +1.168]. Always taking the 640-simulation move earns +0.671 late credits on the same windows. The first-eight-lock label orders only 22 of 66 decisive late comparisons. Selecting by late credits earns −0.053 total stock-adjusted credits at H32 relative to always taking 640, interval [−0.415, +0.415]. At H96 the late label for locks 33–96 agrees on 14 of 28 decisive half predictions among the fully surviving eight-world roots. [Fork generation](fallback_search_forks.py) · [Eight-world teacher](fallback-eight-world-teacher.md) · [Long-horizon fork results](continuation-and-search.md).

The current archives support learning experiments about delayed scoring under a simpler policy and provide weak labels for recovering a profitable PC cycle. Before fitting a new head, collect a small paired batch from fresh mature fallback roots using the deployed hybrid as the common continuation after each forced first move. Preserve terminal survival and bank ledgers, count the first actual paid PC cycle, and test repeatability across separate bags and seed groups before training. This diagnostic has no evidence that using its labels would raise whole-game APP or reach 1.2.

```sh
D=docs/diagnostics/2026-11-29-total-app
CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python "$D/fallback_recovery_targets.py" /tmp/qtris-recovery-targets.json
cmp "$D/fallback_recovery_targets01.json" /tmp/qtris-recovery-targets.json
```

[Runner](fallback_recovery_targets.py) · [Evidence and source hashes](fallback_recovery_targets01.json).
