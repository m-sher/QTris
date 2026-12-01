# Alternating two charged bursts over 35 locks

The two expanded burst catalogs have an alternating cycle if the refills
can use arbitrary tetrominoes. The cycle disappears after imposing lawful
seven-bag inventory and occupied hold, even with the entire sequence
known. Native key search also ruled out the final refill for every
inventory class that could return to the same board and phase with a
different hold.

The proposed sequence was six difficult clears, ten nonclearing locks,
five difficult clears, and fourteen nonclearing locks. The six-lock burst
earns 19 generated attack and six payable bank credits. The five-lock
burst earns 15 generated and five payable. An equal-stock return would
give 34 generated plus 11 payable in 35 locks, or 1.286 APP. The two
bursts remove eight and six rows, respectively. In compatible catalog
pairs the six-lock burst reduces stock from 60 to 4 cells. Ten placements
bring it to 44, the five-lock burst restores the 4-cell stock, and
fourteen placements would bring it back to 60. Those fourteen locks
return the board to a mature bank with combo −1 if the geometry closes.

## Geometry and supply

The pinned catalogs contain 3,724 six-lock and 4,012 five-lock
native-verified routes, including rotations of the columns and horizontal
reflections where the resulting keys and scoring were valid. The graph
includes all 47 distinct family-tagged low exits. For each possible
exit-to-armed transition, the earlier occupied cells must be a subset of
the target, and the difference must tile exactly in four-cell shapes.
Since the bridge clears no lines, these are necessary conditions for
legal key paths. The geometry-only test admits any tetromino inventory.

| Transfer | Exit–armed pairs | Subset and stock | Component size divisible by four | Exactly tileable |
| --- | ---: | ---: | ---: | ---: |
| After six-lock burst to five-lock entry | 96,288 | 17,922 | 202 | 132 |
| After five-lock burst to six-lock entry | 85,606 | 45,672 | 149 | 45 |

Those bridges followed by their respective bursts give 93 distinct
low-to-low arcs and 177 route-labelled transitions. The only nontrivial
strongly connected component has 12 low exits, six from each family.
There are 11 reciprocal low-exit pairs with 56 distinct pairs of armed
routes that could close a 35-lock circuit by geometry alone.

For each possible starting bag mask and occupied hold, the inventory
test enumerates the outgoing mask and hold of each burst's fixed placed
word. For a bridge it enumerates the complete bag-consistent draw stock,
subtracts the outgoing held piece and checks exact static tiling. This
allows the accepted inventory to arrive in any legal order and postpones
checking whether that order can execute the geometry. An independent
one-draw recurrence matched all 381 starting mask and length cases for
the 10-, 14-, and 35-lock inventory calculations.

| Available information over the 56 possible geometric returns | Route-pair and start-state combinations remaining |
| --- | ---: |
| Can feed the six-lock burst | 1,280 |
| Also tile the first bridge | 154 |
| Also feed the five-lock burst | 7 |
| Return at the same phase, any bag mask and hold | 3 |
| Return with the same hold | 0 |

Thirty-five locks restore the count of raw draws within a bag. Starting
and ending on the same phase may still leave different pieces in that
bag. The state graph checks those pieces explicitly along with hold. Of
108 labelled transitions inside the cyclic geometry component, 28 have
any bridge-and-burst supply. They give 4,052 arcs over 1,375 distinct
states consisting of family, low board, remaining bag mask, and hold.
Every state forms a singleton strongly connected component. Thus an
alternation that changes hold and bag membership across individual
35-lock segments also cannot recur in these catalogs with the specified
nonclearing bridges. A separate topological pass confirms acyclicity and
finds that the longest path inside that component of the geometry graph
contains just two bridge-and-burst arcs.

## Targeted native search

The three phase-only start classes all begin at phase four and imply
160 distinct combinations of intermediate and final mask and hold.
Across those combinations there are 30 distinct ten-lock and 16
distinct fourteen-lock native searches. The native search co-designs
the raw order and the preserving moves one draw at a time, retaining
only exact remaining stock and target-subset effects. All 30 first
bridges gave keys. All 16 final bridges exhausted without a legal
target return. The largest final search visited 271 states, below the
5,000-state cap.

The receipt contains one independently replayed 21-lock prefix per
surviving phase-only route pair. Each earns 34 generated attack and 11
payable bank while spending 56 board cells. All 63 keys matched the
game core and independent placement, hold and scoring. Each fixture
starts on the catalog's armed board and selects a lawful raw order
offline. The proof does not establish arming from reset or a public
policy for the refill. The acyclic bound applies to these fixed
catalogs and no-clear bridges. Different burst geometries or a bridge
that can clear lines would require another graph.

## Reproduction

[Runner](charged_cycle35.py) · [Graph, boundary classes and verified keys](charged_cycle35_01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app/pc_patterns
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$D/transform_combo_boards.py" \
  "$D/single_t_triple_motifs01.json" /tmp/single_t_transformed01.json
uv run --no-sync python "$D/transform_combo_boards.py" \
  "$D/combo_refill_motifs01.json" /tmp/two_t_transformed01.json
uv run --no-sync python "$D/charged_cycle35.py" \
  /tmp/single_t_transformed01.json /tmp/two_t_transformed01.json \
  /tmp/qtris-charged-cycle35.json
```
