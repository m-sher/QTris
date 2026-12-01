# Consecutive difficult-clear bursts ending in a ten-lock perfect clear

A wider terminal-clear family raises actual-tape hindsight coverage
from 7 to 21 of the first 32 mature empty seam observations. Eighteen
bursts beat the recorded ten-lock return. Only three positive windows
return to the same board, held piece, draw cursor and combo. The two
arms share 16 reset seeds and include 20 distinct seed, lock and supply
combinations.

| Arm | First seams | Earlier full-T-double family | Any burst ≥13 | Burst >13 | Beats recorded credit | Positive equal handoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected | 16 | 4 | 10 | 9 | 8 | 1 |
| Paired-fit | 16 | 3 | 11 | 9 | 10 | 2 |

The compiler splits four lines among consecutive difficult clears and
ends with a perfect clear. With mature B2B and combo reset by the build,
the compositions that can reach 13 credits are 2+2, 3+1, 1+1+2, 1+2+1,
2+1+1 and 1+1+1+1. Their scoring upper bounds are 13, 15, 16, 18, 18 and
22 credits respectively. The amounts allow a full T-spin wherever the
line count permits one, then charge the actual piece and spin on each
native edge. The pilot reached 16 credits at 14 roots, 14 at four and
13 at three. Four consecutive all-mini singles can reach 16 through
the combo-scaled perfect clear and four bank increments.

The geometry reverse starts at empty, reinserts the rows erased by
each lock and subtracts a legal footprint that touches every erased
row. It retains separate native spin classes when the same board and
piece land on the same resulting board. Native movement tracks the last
rotation and long kicks, so a full T-spin can survive deduplication
alongside the same footprint with a mini or no-spin key. Only actual
native keys enter the atlas. The compiler models the bottom four rows,
including the stack shrinking as the remaining row budget decreases.
The setup consists of no-clear locks within that band.

An independent scalar pass checked all 686,333 stored edges, including
key normalization, full-T classification, occupancy and successor
membership. The pilot replayed all 210 replacement keys in QTris from
their actual reset prefixes, for 1,175 total core locks. The largest
last-layer proposal pass enumerated 2,729,517 candidate states. The
first-only scan used the exact legal occupied-hold suffix words of the
registered tapes to filter the index. It took 30 seconds on one CPU at
548 MiB peak resident memory.

The search receives the entire real ten-piece tape, including four
draws hidden at the first public decision. Coverage counts give a
hindsight opportunity on those tapes. They do not establish a public
opening policy, repeated burst rate, or controller timing.
[Compiled atlas](terminal_clear_bursts01.json.gz) · [First-seam results](terminal_burst_tapes_first32_01.json) ·
[Physical verification](terminal_burst_tapes_first32_verified01.json)
