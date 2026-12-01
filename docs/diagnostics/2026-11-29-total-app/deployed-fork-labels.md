# Live return labels for natural fallback actions

The pilot produced 64 matched H32 return comparisons, four per root.
All 128 continuations survived, completed their horizon and preserved
B2B. The frozen alternatives gained value at four roots and lost value
at eleven, with one tie after stock adjustment.

The 16 mature ordinary fallback roots come two per seed from the
selected arm of the sparse 192-lock panel. The eight seeds are training
scenes. They are disjoint from the original closed2649 16-seed panel,
the fresh 512-lock projection panel and the sparse 512-lock replication.
The selector froze the roots and two executable actions per root before
any continuation outcomes. [Selection method](deployed-fork-selector.md)

## Matched continuations

The harness independently reconstructs each game's original prefix with
the recorded keys and raw seed draws. Before the fork it checks the
entire board, occupied hold, active piece, five previews, B2B bank,
combo and residual bag. It verifies the factual action and the frozen
challenger against independent movement and scoring, then checks that
both appear in the live controller's safe preserving candidate set.
The held piece and first-lock effects need no newly revealed preview.

Each root gets four newly sampled lawful draw tapes conditional on its
public history. A tape finishes the visible bag remainder and fills
subsequent bags with permutations of all seven pieces. It is shared by
both arms. The first key is forced and the selected Sold checkpoint
chooses the remaining 31 moves through the ordinary closed2649 hybrid.
The original 192-lock cap governs planner admission. Live choices must
serialize within 100 ms. Arm order alternates over roots and trials.
The controller reconstructs its public bag and fallback history from the
prefix. It starts each fork with fresh planner memoization. The original
ordinary fallback had already left the book and finisher idle.

Endpoints at locks 8, 16 and 32 record generated attack, terminal bank,
payable bank change, remaining cells, death and censoring. Credit is
attack plus payable bank change from the root. Death forfeits bank and
an early controller stop censors credit. The stock-adjusted comparison
adds 0.3 credits per difference in ending occupied cells when both arms
survive. The receipt identifies physical perfect clears, first following
empty boards and fully observed ten-lock cycles paying at least 12
credits. The analysis groups repeated roots by seed for uncertainty and
reports tail differences by the exact root IDs.

## Return and label reliability

| Horizon | Actual credit | Alternative credit | Raw delta | Stock-adjusted delta |
| --- | ---: | ---: | ---: | ---: |
| 8 | 495 | 421 | −74 | −23 |
| 16 | 1,003 | 955 | −48 | −39 |
| 32 | 2,131 | 2,076 | −55 | −55 |

At H32 the factual arms generated 1,584 attack and grew their payable
bank by 547. The alternatives generated 1,527 and grew it by 549.
Ending material was equal in aggregate. The mean H32 credit difference
was −0.86 per pair. The exact paired seed interval was
[−1.6875, −0.0156] credits, or [−1.7188, −0.0781] after stock adjustment.

The alternatives won 17 stock-adjusted tails, lost 30 and tied 17.
The even and odd tail halves agreed in sign at nine of eleven roots
where both halves were decisive. That agreement also held for the
gain after lock 8. H16 root means agreed in sign with H32 at 13 of 15
decisive roots. H8 agreed at seven of 13. Only three frozen first moves
changed immediate scoring.

The factual branches made 31 physical perfect clears and the
alternatives made 41. A following empty followed by a paid ten-lock
cycle occurred in six and ten branches, respectively. Both labels
resolved for 56 of the 64 pairs. Five resolved pairs had different
paid-cycle outcomes.

The independent game replay checked 16,944 keys, including historical
prefixes. Scalar replay separately checked the 4,096 fork keys and
recomputed all endpoints. The worst serialized decision was 90.30 ms.
The original six-root H96 verification also passed, including all
24 shared H32 tape prefixes.

## Reproduction

[Harness](hybrid_recovery_forks.py) · [Frozen inputs](deployed_fork_candidates01.json) ·
[Live paired traces](deployed_fork_live32_01.json) ·
[Independent audit and paired labels](deployed_fork_live32_verified01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10/x86_64-e1158b6d734ca38e9569bf997221cb401789daf2ead27923108c78469513fd1a
H=1fe4847b5d08e3779dfd5715289382cbee905cd4069ad6164b5f4332b56f10e6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/sparse_projection_192_08.json" /tmp/qtris-deployed-live32.json \
  --frozen "$D/deployed_fork_candidates01.json" --run --horizon 32 \
  --limit 16 --tails 4 --guard-library "$B/visible_survival.so" --guard-sha256 "$H"
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/sparse_projection_192_08.json" "$D/deployed_fork_live32_01.json" \
  --frozen "$D/deployed_fork_candidates01.json" --verify
```
