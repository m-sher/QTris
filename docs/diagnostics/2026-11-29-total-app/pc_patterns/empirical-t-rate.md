# Seven-bag T supply lowers the recorded cycle ceiling

The fresh selected-parent graph's exact sustained ceiling falls from
**6/5 to 79/70 APP** when the long-run rate of locked T pieces is limited
to 1/7. The drop is 1/14 APP. The bound covers all 9,794 observed edges
on 7,992 nonempty board nodes up to reflection. A matching pair of cycles
attains the bound under the T-rate relaxation.
[All-edge certificate](empirical_t_rate_selected01.json.gz),
[unconstrained graph and replay](empirical-scoring-cycles.md).

The graph uses the frozen 7,168-lock cohort and the fresh selected
parent's 4,096 locks from eight disjoint seeds. Every input lock was
checked with the source keys, independent scalar rules and QTris engine.
Each admitted edge joins two nonempty boards while preserving mature
B2B. Its credit is generated attack plus the change in payable bank.
The T label identifies the piece actually placed, including occupied
hold swaps. Reflection preserves that label. Seven-bag supplies one T
per seven draws, and the finite queue and single hold slot can change
that balance by only a bounded amount. The asymptotic locked-T rate
is therefore 1/7.

## Upper bound

Charge three credits per T. For an edge from `u` to `v` with credit `c`
and placed-T indicator `t`, the saved integer potential satisfies

`P[v] − P[u] ≥ 10(c − 3t) − 7`.

This gives weighted mean at most 7/10 after summing around any cycle.
An arbitrary walk carries only a bounded endpoint term. Restoring
three credits per T at the seven-bag rate gives
`7/10 + 3/7 = 79/70`. The same potential bounds walks in the refined
observed graphs that still carry combo, hold or orientation, since
their edges project to the certified graph with the same T labels.

## Matching graph mixture

| Cycle in the large component | Locks | Credits | Ts placed | Repetitions |
| --- | ---: | ---: | ---: | ---: |
| Higher T use | 20 | 23 | 3 | 13 |
| Lower T use | 20 | 17 | 1 | 1 |
| Combined | 280 | 316 | 40 | |

Both cycles attain the priced 7/10 mean. They belong to the same
5,906-node component. The receipt gives a seven-edge path from the
first cycle to the second and a 13-edge path back. By increasing repeat
counts in a 13:1 ratio, the finite connector overhead tends to zero
and the board-graph rate converges to 79/70 with 1/7 Ts.

The unconstrained 6/5 witness was a ten-lock return with two Ts in a
separate 10-node component. The optimum at 79/70 grants arbitrary hold,
combo and order at graph joins, enforces only the T rate, and can exceed
the T supply of individual bags. Its supporting mixture consumes only
30 I pieces per 280 cycle locks, where seven-bag requires 40 in the
long run. Thus this is an exact optimum for the stated rate relaxation
and an upper bound for seven-bag play confined to the recorded labeled
edges. New placements, different score contexts, or empty-board returns
are outside the bound.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$P/empirical_t_rate.py" \
    "$D/fork_projection_fresh512_08.json" "$P/empirical_cycle_selected01.json.gz" \
    "$P/empirical_t_rate_selected01.json.gz" --verify
```
