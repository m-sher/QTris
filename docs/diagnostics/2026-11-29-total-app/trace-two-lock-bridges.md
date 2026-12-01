# Two-lock bridges between archived layouts

The study uses the same 40 seed and horizon cases as the verified
one-lock native graph. All 1,038 origin states with at least two
distinct recorded physical successors were eligible. The topology
count was fixed before native enumeration.
[Timed archive envelope](timed_trace_envelope01.json) · [One-lock reference](trace_native_joins02.json)

The first placement must reach a board absent from the original
archive at that lock, irrespective of hold or draw position. The
second must reach an original archive state two locks after the
origin with identical 40 rows, held piece and draw cursor. Both
placements use legal public keys. The search uses the recorded tape
to find the archive joins.

The graph adds each verified first and second move separately.
Paths can recombine wherever the full intermediate state matches.
Dynamic programming carries the combo and bank activation state,
reprices the lock effects and excludes bank breaks. It allows
bridges to coexist and concatenate with the existing native
one-lock arcs. Scalar placement and score checks followed by
real game-core replay checked 30,720 locks across the original and
expanded optima.

## Results

| Cohort | Cases | Locks | One-lock credits | With bridges | Cases at 1.2 before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development 192 | 8 | 1,536 | 1,865 | 1,865 | 5 |
| Replication 192 | 8 | 1,536 | 1,776 | 1,778 | 1 |
| Original long 512 | 8 | 4,096 | 4,610 | 4,610 | 0 |
| Confirmation 512 | 16 | 8,192 | 9,067 | 9,067 | 0 |
| Total | 40 | 15,360 | 17,318 | 17,320 | 6 |

The native search visited 47,495 first placements and 2,040,477
second placements. It found 652 bridge routes through 579 distinct
intermediate states, including one intermediate shared by different
origins. The retained routes use 590 first arcs and 640 second arcs.
Aggregate hindsight APP moved from 1.12747 to 1.12760.

Only the 192-lock case for seed 1145745874 gained credit. Its optimum
rose from 165 realized attack plus 50 payable to 169 plus 48, for
an overall gain of two. The new route uses `5 10` at lock 36 to
place I on an empty board, then `1 5 10` to place the held L while
storing J. Neither clears a row. The first placement leaves the
archive and the second returns to an original three-row layout
with J held and draw cursor 38. The gain comes from the different
scoring route around that join. The two optimal paths already
differ at lock 21. At 217 credits, the expanded case is still
14 short of the 231 needed at that horizon.

These scores are exact optima for the reconstructed graph. The
archive used the later piece tape and limits the boards eligible
for re-entry. The outcome therefore measures the value of this
specific expansion under hindsight.
[Full native counts and optimal key paths](trace_two_lock_bridges01.json.gz)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
taskset -c 9 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/trace_two_lock_bridges.py" "$D/timed_trace_envelope01.json" "$D/trace_native_joins02.json" "$B/trace_two_lock_bridges_repeat.json"
```
