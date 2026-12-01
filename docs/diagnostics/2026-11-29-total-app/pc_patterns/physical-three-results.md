# Physical movement in the final three placements

The six-row generator produced 16,879,753 possible starting boards. Native
movement with both hold-key budgets made 38,420,206 enumerations. It retained
1,780,327 boards and 2,471,908 ordered piece words. Each accepted search
still checks the actual hold order and replays its keys. Build with the
optional `--physical-three` argument in `build_terminal_index.py`.

On the 268 archived public six-lock queries, every status, score and set
of returned keys matched the original forward search. Results below
measure the candidate arm on each run. The original explored 3,530,311
nodes. It returned three qualifying witnesses within eight milliseconds
on the direct and 22-bit runs.

| Filter | Nodes | Median ms | Qualifying witnesses within 8 ms |
| --- | ---: | ---: | ---: |
| Two physical suffix moves, geometric third, 22 bits | 592,719 | 2.80 | 16/17 |
| Three physical suffix moves, direct search | 1,187,038 | 5.34 | 11/17 |
| Three physical suffix moves, 18 bits and fourth-move screen | 878,165 | 3.69 | 14/17 |
| Three physical suffix moves, 20 bits and fourth-move screen | 360,763 | 1.97 | 17/17 |
| Three physical suffix moves, 22 bits and fourth-move screen | 310,778 | 1.83 | 17/17 |

The ordinary finisher experiment replayed the eight guarded games from
`live_terminal_finisher512_08.json.gz`. Both 22-bit tables were tested
on each eligible position with the same eight-millisecond cutoff and
alternating order. Both recovered the exact keys at all 49 original
starts. At 1,737 ordinary roots, two-placement filtering released seven
routes and three-placement filtering released eight. The only added
release was at seed 1841666714, lock 160, in 4.27 ms. It returned to
empty after six locks with eight attack and two bank credits. The played
route earned eight total credits and left ten occupied cells and a
different hold. Across the 57 distinct releases, 338 continuation keys
replayed in core with the matching attack, bank, hold and combo ledgers.
This single additional release limits the case for evaluating this
variant in a whole-game arm.
[Public roots and keys](../terminal_three_finish_panel08.json.gz)

## MCTS leaf opportunities

We tested the original exact forward solver on 20,784 archived attention
inputs covering 192 public MCTS roots from eight seeds, using the active,
hold and preview in model order and the unscaled B2B and combo counters.
`mcts_fill_request` encodes the bottom 24 rows. In reconstruction the
upper 16 were empty. The tallest observed visible stack was 13 rows.
Inputs were sampled inside the search, which includes hypothetical piece
draws. Results count executable endings on reconstructed inputs.

Natural and risk-enriched samples were pooled. Occupied hold, mature
bank, zero queued garbage, nonempty boards and compatible cell counts
gave 12,711 queries at depths one through three. Every query resolved.
Seventeen revealed an unbroken perfect clear, across 14 root decisions:
two at depth two and fifteen at depth three. All seventeen came from
the natural sample and replayed in the QTris core with their captured
boards and visible pieces. Directly overriding these leaf values could reach
only a small fraction of the captured inputs. A different leaf
distribution or longer planning horizon could give a different result.
[Reconstruction and counts](leaf_terminal_opportunities01.json)
