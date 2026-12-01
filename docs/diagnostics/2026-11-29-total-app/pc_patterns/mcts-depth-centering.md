# Reward centering and mixed depths in public MCTS

Coherent average-income centering left the native winner unchanged on
all 134 sampled roots whose searches stayed at saturated B2B. Lowering
the synthetic leaf value changed ten of 192 first choices. Only two
deferred an immediate scoring clear. Both played the same clear one lock
later, converged at lock three on every sampled scalar continuation,
and tied at 32 locks. These measurements give little support for
reward centering as a source of additional APP.

## The translation and the real depth effect

The selected checkpoint's productive-attack critic uses a 14-step
bootstrapped target, discount 0.97, and edge weight 0.006. The live
controller pins return scale to 1 and credits generated attack plus
changes in payable B2B. Its risk-gated PUCT exploits a refreshed
continuation value weighted by admitted visits. Its min-max bounds
come from empirical backed-up edge Qs. First-play urgency reads
the parent value.

Let `b` be the constant per-move baseline in scaled reward units
and `c = b / (1 - gamma)`. For every backup depth `d`,

```text
sum(i=0..d-1, gamma^i * (r_i - b)) + gamma^d * (V_d - c)
  = sum(i=0..d-1, gamma^i * r_i) + gamma^d * V_d - c
```

A terminal with fixed value zero needs the same translation.
Subtracting `c` on its incoming edge preserves the identity, because
`b + gamma * c = c`. With a common translation, both forms of Q,
their normalization bounds and the FPU value shift together. Mixed
depths leave the ordering intact in exact arithmetic.

An offset `delta` to the leaf alone changes a depth-`d` return by
`gamma^d * delta`. A positive leaf offset favors shallower
paths all else equal. Subtracting income on live edges while leaving
the live leaf uncentered acts like adding `c` to the old leaf, after
accounting for the common translation and terminal correction. It
also favors shorter paths. On the original long panel, ordinary
fallback earned 738 payable credits over 2,821 locks. Adding that
stationary rate to a leaf would be about +0.052 in these scaled units.
The actual critic residual depends on the state and was outside
this CPU experiment.

## Native probe on archived public roots

The probe reconstructed all 192 fallback snapshots from the verified
eight-game 512-lock trace, retaining the archived attention logits
on 8,622 of 8,741 classes with matching native descriptors. It used
one common compatible hypothetical bag per root, drawn from public
data, and 192 to 256 completed simulations at each root's recorded
budget, in 16-leaf rounds. Inside the tree it used a fixed 0.15 value
and a scalar policy based on immediate credit, height, bumpiness,
and enclosed cells. The native admission gate used zero simulated
model hazards and its real immediate death and B2B flags.

The native B2B shaping term provides a convenient check of the
translation. The potential is constant at bank 45 and above.
Giving that capped potential a value of 0.20 subtracts 0.006 on
each live edge and 0.20 on a terminal edge. The coherent arm also
subtracts that potential from the root and leaf values. This used
the private C probe and kept the production configuration intact.
On 134 roots every live node in both the original and coherent
trees stayed at or above the cap. The two arms selected identical moves
on all 134, with identical visit vectors on 133. On those matching
vectors, both Q forms shifted by −0.20 to within 0.0000005.
The 58 other roots can have different state offsets feeding the
single tree-wide normalizer. Two of those roots changed winner.
The baseline probe saw zero terminal nodes.

The median within-root spread in mean backup depth was 2.32 locks
between visited admitted choices, or 3.00 under the refreshed
continuation weights. On the fixed original trees a 0.05 live leaf
offset implied median within-root return spreads of 0.00329 and
0.00413 respectively, equivalent to 0.55 and 0.69 immediate credits.

| Native rerun | Changed winners | Clear to nonclear | Nonclear to clear |
| --- | ---: | ---: | ---: |
| Coherent centering | 2 | 0 | 0 |
| Edge centering alone | 30 | 0 | 3 |
| Leaf +0.05 | 20 | 0 | 1 |
| Leaf −0.05 | 10 | 2 | 0 |

The constant-value baseline matched 113 archived root key sequences.
Its median maximum tree depth was six, compared with 12 in earlier
full attention search on these roots. The experiment isolates the
backup behavior and measures sensitivity. It does not reproduce
the learned leaf policy or estimate the live effect of a value shift.
[Prior logits](../fallback_eight_world_prior_logits01.json) · [Original search replay](../fallback-search-and-learning.md)

## Held-out continuations

The two clear-to-nonclear switches occurred at seed 266817941 lock 37
and seed 500198114 lock 133. Each received eight new common legal
tails starting with its public six and bag phase. The two arms
differed on the first physical move and then used the same scalar
preserving policy. The delayed arm performed the same scoring clear
at the second lock. Every pair reached the same exact board, hold,
B2B and combo by lock three and tied in generated attack, payable
growth and ending stock through lock 32. Independent movement,
scoring and game-core replay agreed on all 1,024 locks. The older
attention-based fork already covered the first root and also tied
on all four 32-lock tails. [Archived attention forks](../fallback_search_forks_long640_01.json)

[Runner](mcts_depth_audit.py) · [Native probe](mcts_depth_probe.c) · [Root and continuation receipt](mcts_depth_audit01.json.gz)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
gcc -O3 -std=c99 -fPIC -shared -Wno-unknown-pragmas "$P/mcts_depth_probe.c" \
  tetrisenv/TetrisEnv/pathfinder.c tetrisenv/TetrisEnv/hole_finder.c \
  -lgomp -lm -o "$B/mcts_depth_probe01.so"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$P/mcts_depth_audit.py" \
  "$D/public_finish_salvage_long512_08.json" "$D/fallback_eight_world_prior_logits01.json" \
  "$B/mcts_depth_probe01.so" /tmp/qtris-mcts-depth-audit.json \
  --archived-forks "$D/fallback_search_forks_long640_01.json"
```
