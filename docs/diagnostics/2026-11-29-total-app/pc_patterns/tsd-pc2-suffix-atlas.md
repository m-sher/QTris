# A four-timing suffix atlas for T-spin double into perfect clear

The atlas has 31,398 keyed full T-spin double edges and 33,049 no-clear
build edges leading to 65 keyed perfect-clear doubles. It extends the
ninth-lock control by allowing the T-spin at locks six through eight,
with the final perfect clear still at lock ten.

| T-spin lock | No-clear locks between clears | Cells before T | Keyed T-spin edges | Suffix paths |
| --- | ---: | ---: | ---: | ---: |
| 9 | 0 | 32 | 104 | 104 |
| 8 | 1 | 28 | 3,882 | 7,440 |
| 7 | 2 | 24 | 20,816 | 139,130 |
| 6 | 3 | 20 | 6,596 | 324,960 |

The push backward starts from the 65 legal final boards. Each build
predecessor subtracts one whole tetromino from a verified successor.
For each T-spin predecessor, the solver reinserts two full rows into
the four-row band and subtracts a T that touches both erased rows.
The corner filter counts actual side and floor boundaries. Rows above
the band are empty space. Native enumeration then checks that the
required piece can land and make the desired clear. All edges stay
within the bottom four rows, use the active piece and have no incoming
garbage. The 104 ninth-lock start, afterstate and key tuples match the
pinned control exactly, including the final PC keys they use.

Scalar landing checks and the genuine QTris core verified all 64,512
stored edges separately. Board occupancy, line count, spin, generated
attack, combo, bank and survival agree. The gzip receipt regenerated
byte-for-byte on one CPU. That run took 66 seconds and peaked at
220 MiB resident memory. The compiler batches native enumeration at
128 board/piece pairs, while keeping geometric candidate maps and
completed edge lists resident.

These are geometry and key suffixes. The counts grant the required
piece at each edge and include all ways to follow the stored graph.
They give neither the number of buildable openings from empty nor the
chance of selecting a legal prefix with public previews. The atlas
stores active-piece keys. A planner must supply the matching active or
held piece at each lock and track legal reveals and hold transitions.
[Ninth-lock control](terminal_tsd_pc2_01.json) · [Compressed suffix atlas](tsd_pc2_suffix_atlas01.json.gz)
