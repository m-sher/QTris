# Scoring cycles with continuous legal seven-bags

QTris can sustain the desired scoring pattern on a prescribed, legal
piece sequence. A 70-placement cycle generated **91 attack and 21
additional payable B2B** for 1.60 total APP. It made seven perfect
clears and returned to the identical empty board, occupied hold, combo
and bag boundary. Independent movement and scoring replay and the QTris
game core verified its actual keys. A constructed path from empty reset
earned **656 attack plus 152 payable B2B in 512 locks**, or **1.57813
total APP**, with zero deaths and zero breaks.

The ordinary live 512-lock evaluations average around 1.08 APP. On the
constructed sequence, the first 20 placements came from seed 465936900
and the remaining pieces came from the cycle. The six-piece preview
at that join differs from the seed's original continuation. It
is an offline witness with chosen future pieces. The second witness uses
30 recorded opening locks from seed 1956974593, with all six public
pieces at the join matching. Its later stream is also constructed.

## Results on the frozen repertoire

The three closed2649 panels supply 7,168 timed locks across 24 seeds.
The graph keeps 6,657 mature, B2B-preserving locks, including perfect
clears. Every edge consumes the active draw and has an occupied hold.
Joins match all 40 rows, held piece and combo. Each node additionally
stores the set of active draws seen since the last seven-bag boundary.
An active piece can appear only once in its bag. When the seventh is
consumed the set returns to empty. The second graph also admits
horizontally reflected placements. The reflected actions used in the
witness have legal keys from the native enumerator. [Scoring rules and
source panels](empirical-scoring-cycles.md)

| Source placements | Cyclic nodes / edges | Maximum cycle APP | Peak period, generated + bank | Required PC frequency at 1.2 | Constructed 512-lock APP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded orientations | 6,094 / 6,530 | 109/70 | 140 locks, 176 + 42 | ≥17/525, about one per 30.88 locks | (635 + 151)/512 = 1.53516 |
| Recorded or reflected | 15,653 / 18,649 | 8/5 | 70 locks, 91 + 21 | ≥1/34 | (656 + 152)/512 = 1.57813 |

The PC-frequency bounds apply to this transition repertoire. For each
bound the verifier checks an integer inequality on every cyclic edge.
Summing cancels the change in node potential around a cycle. Exact
rational flows attain the reported rates in the stationary-flow
relaxation. The two maximum-credit cycles also have separate
continuous physical witnesses. The calculation allows any lawful bag
order and makes no assumption that a controller can request it.

## How often can the peak play continue?

From the bag boundary chosen for each peak witness, count distinct
uniform bag words that permit some path to remain in the same
maximum-credit component. At each revealed piece, take the union of
every compatible next state. A word is counted once even if many
placement sequences realize it. This gives the benefit of hindsight
within the represented component.

| Starting witness | One bag out of 5,040 | Two bags out of 25,401,600 | Compatible eight-bag sequences out of 5,040⁸ |
| --- | ---: | ---: | ---: |
| Recorded orientations | 1 | 1 | 8 |
| Including reflections | 10 | 26 | 205,920 |

Leaving the component allows lower-scoring placements, later recovery
and unrecorded routes. These counts measure maintaining the maximum
cycle pattern from the specified boundary. They do not estimate the
probability that a live player can earn 1.2 APP.

## Reproduction

From the repository root, with the project environment and SciPy 1.17.1,
run the following. Verification rebuilds the graph from the inputs,
checks the exact flows and inequalities, and replays both infinite-cycle
periods and the two finite 512-lock witnesses.

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
uv run --with 'scipy==1.17.1' python "$P/empirical_bag_cycles.py" \
  "$P/empirical_bag_cycles_supply01.json.gz" --verify
```

[Machine-readable witnesses and certificates](empirical_bag_cycles_supply01.json.gz)
