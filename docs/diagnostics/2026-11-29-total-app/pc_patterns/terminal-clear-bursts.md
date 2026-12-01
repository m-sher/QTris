# Consecutive difficult-clear bursts ending in a ten-lock perfect clear

A wider terminal-clear family raises actual-tape hindsight coverage
from 7 to 21 of the first 32 mature empty seam observations. Eighteen
bursts beat the recorded ten-lock return. Three retained positive
witnesses return to the same board, held piece, draw cursor and combo. The two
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

## All eligible seams in the held-out panel

The full scan includes the first-seam pilot. It used the same frozen
original reset tapes and audited any earlier T-spin-only support separately.

| Arm | Mature empty seams | Earlier family | Any burst ≥13 | Burst >13 | Beats recorded credit | Positive equal handoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected | 282 | 88 | 193 | 161 | 146 | 18 |
| Paired-fit | 315 | 88 | 224 | 191 | 176 | 15 |

The broader burst family finds 108 new selected and 139 new paired-fit
seams. Each arm also has three earlier-family-only seams that require
a no-clear lock between the two clears. Among the burst witnesses, 13
selected and 18 paired-fit seams earn 18 credits.

The core verified 115,060 keys, including repeated real source prefixes
and all 4,170 replacement keys. Every retained positive equal-handoff
window is disjoint within its game. Replacing them and replaying whole
games verifies another 11,264 keys. Both arms gain 36 generated attack and
lose 2 payable bank through their game ends, across 10 selected and 12
paired-fit game arms. This handoff result concerns the one retained
best-ranked witness per seam. It still chooses from the full known tape.
[All-seam receipt](terminal_burst_tapes_all597_01.json) ·
[All-seam verification](terminal_burst_tapes_all597_verified01.json)
