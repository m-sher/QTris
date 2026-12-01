# Perfect-clear frequency in the recorded placement graph

On the frozen closed2649 repertoire, sustaining 1.2 APP requires at
least **one perfect clear per 40 locks** when joins preserve the
40-row board, combo and held piece up to reflection. Joining by board
alone weakens the bound to one per 200 locks. Both graphs allow
arbitrary future piece supply, and the result covers the recorded
mature transitions, including those through empty boards.

The source is the same 7,168 independently replayed locks from 24
seeds used for the nonempty-cycle certificate. The expanded graph
admits 6,657 mature preserving transitions. These include 254
departures from empty and 249 actual perfect-clear locks. The
remaining 6,154 keep both boards nonempty. Each edge earns generated
attack plus its change in payable B2B. A perfect-clear lock must
clear at least one row and leave the board empty.

For each graph the receipt checks a Bellman inequality on every
recorded edge, including parallel edges. For a penalty of `k`
credits per perfect clear, the inequality bounds credit minus the
PC charge by `U` per lock plus a bounded change in potential.
Summing along a sustained walk divides out that endpoint term.
Reaching 1.2 then requires a PC fraction of at least `(1.2 − U) / k`.

| Joined state up to reflection | PC penalty `k` | Certified upper `U` | Minimum PC fraction at 1.2 |
| --- | ---: | ---: | ---: |
| Board, combo and held piece | 16/3 | 16/15 | 1/40 |
| Board | 20/3 | 7/6 | 1/200 |

## Cycles that meet the first penalty bound

The exact-state graph has tight cycles earning 16 credits with one
PC in 10 locks, and 64 credits with one PC in 55 locks. Both lie in
the same strongly connected component. One traversal of the first
per two of the second averages 144 credits and three PCs over
120 locks. Repeating each cycle in blocks makes the connecting
walks negligible, so the bound is sharp for this abstract graph.

The keys for both cycles replay continuously with their prescribed
piece tapes. The first closes its reflected state after ten locks
and its original orientation after twenty. Across those twenty
actual placements its I, J, L, O, S, T and Z counts are
`4, 2, 2, 2, 3, 4, 3`. For the 55-lock cycle they are
`7, 9, 7, 9, 7, 8, 8`. Neither repeating active word fits any
seven-bag phase. The Bellman requirement remains necessary on
lawful paths in the graph, and the tight cycles alone yield no
lawful strategy attaining it. Unrecorded placements are outside
this calculation. [Receipt](empirical_pc_frequency01.json.gz)

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/empirical_pc_frequency.py" \
  "$P/empirical_pc_frequency01.json.gz" --verify
```
