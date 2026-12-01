# Faster public six-lock repairs

On 268 natural clean positions after four placements from empty, the
six-lock solver found 17 finishes at the requested credit, 63 finishes
below it and 188 positions with no preserving finish. A reverse lookup
reproduced every status, score and first-witness key sequence. Filtering
on two physically checked final placements, then their possible
predecessors, reduced the median query from about 13 ms to 2.8 ms.
Sixteen of the seventeen qualifying witnesses were returned within
8 ms in that uncapped comparison. Independent timed tests use the
actual 8 ms cutoff and include certificate conversion.

## What the filter tests

A supported tetromino cannot create a wholly empty row under an
occupied row when the previous stack contains none. Filling and then
deleting complete rows preserves that property. To reach empty in
`n` remaining placements from `c` cells, the route must remove
`(c + 4n) / 10` rows. On compact stacks this count also bounds the
temporary height of a successful placement before its row deletions.
The filter bypasses cases outside its compiled material and height
domain, an empty hold and states with no active B2B at the query node.
The implementation uses the strict solver's fully known piece inputs.

Generate possible terminal shapes backward by inserting full rows into
the successor, subtracting a typed footprint and checking support.
A non-T clear that requires a spin must have blocked translations in
all four directions. For T the backward generator retains every supported
geometry, including those where a long kick would change the spin
classification. The forward search performs the actual movement,
rotation and score checks.

The six-row geometry table starts with 162 single-placement boards and
185,463 two-placement boards. Forward QTris admission, testing both
hold-key budgets, retains 100 and 13,626 boards. The latter allow 15,805
ordered piece words. Successor words are joined by actual board, so
some recorded words can still require unavailable swaps for a specific
root. Each search checks the current and held piece and the finite raw
supply. The normal forward solver validates each released sequence.

For three remaining placements, the streamed generator considers
19,932,083 geometric transitions into these physically admitted two-lock
boards. It maps possible ordered words into two 64-bit masks per
hash bucket. The six-row, depth-three file occupies 64 MiB plus
32 header bytes. The shorter layers add about one MiB using the
benchmark settings. Collisions retain extra candidate branches.
Independent movement of a fourth-last piece inside the remaining
rectangle can also rule out a branch before the forward pathfinder
runs. It tries both occupied-hold choices and permits every supported
orientation that fits and has any compatible three-piece continuation.

## Same 268 natural positions

Each row measures a distinct pair of native builds on the original
confirmation traces. Each pair alternates query order, with a 600 ms
limit and ten million allowed visits. All queries resolved. The left
time in a row is its own reference. Absolute wall times vary between
runs. The reference always made 3,530,311 visits.

| Index | Candidate visits | Median reference → candidate, ms | Target witnesses within 8 ms, reference → candidate |
| --- | ---: | ---: | ---: |
| Direct geometric table through three placements | 1,251,989 | 13.81 → 5.76 | 3 → 11 |
| Folded four-row geometry | 1,483,876 | 12.78 → 6.57 | 3 → 9 |
| Also screen the fourth-last piece | 870,242 | 12.99 → 3.80 | 2 → 12 |
| Six-row geometry in the same memory | 2,736,673 | 12.94 → 9.82 | 3 → 4 |
| Six rows with physically trimmed two-placement suffixes | 592,719 | 14.09 → 2.80 | 3 → 16 |

The untrimmed six-row generation folded 261,129,184 geometric
transitions. Including them in the same memory made the filter much
less selective. The later physical trim removed most of them.

The first timing experiment concerned mature states and predated
the cold-bank bypass. At bank −1 an ordinary non-difficult clear can
legally leave the bank at −1. That clear can matter on a route to a PC.
The filtered study retains this behavior by bypassing until the bank
is active. The frozen live experiment uses the earlier guarded exact
lookup only in the ordinary mature fallback finisher. Other repair
sites keep their original solver.
[Original exact timings](terminal_index_benchmark01.json) · [Folded](terminal_index_folded01.json) ·
[Four-placement screen](terminal_index_prefix01.json) · [Six-row geometry](terminal_index_stream01.json) ·
[Physically trimmed suffixes](terminal_index_physical01.json)

## Independent physical checks

Native and scalar replay agreed on 241,858 legal key sequences,
including 120,929 holds and 1,750 spins. The physical word masks were
exact on all 162 geometric one-placement boards and fixed samples of
288 retained and 288 discarded two-placement boards. The hold
inventory test covered all 2,793 occupied-hold combinations for one
through three placements, including 1,701 with repeated piece types.

On 120 additional natural states across 15 seeds disjoint from the
timing panel, H4 and H6 filtering matched the strict solver's status,
credit and first witness. Both filters retained the factual and
certified completions at every checked prefix and terminal step.
Rebuilding the tables reproduced their bytes and all 268 timing-panel
outcomes and visit counts. Median time was 14.52 → 2.99 ms on that
rebuild, with 3 → 15 target witnesses inside 8 ms.
[Independent receipt](terminal_physical_independent01.json)

## Reproduction

Use fresh paths for the build and evidence. The optional
`--exact-reference` build also produces the larger four-row table for
the direct-lookup experiment. The default build writes the physical
one- and two-placement tables and streams the six-row filter.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research/terminal-reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/build_terminal_index.py" "$B"
uv run --no-sync python "$P/terminal_index_benchmark.py" \
  "$B" "$D/live_fork_survival_confirm512_16.json" "$P/departure_visible_repair01.json" \
  "$B/physical_queries.json" --variant stream6 --fold-bits 22 --stream "$B/physical6-b22.bin" --physical
"$B/stream" "$B/physical2" "$B/physicalwords2" 4 22 "$B/physical4-b22.bin"
uv run --no-sync python "$P/verify_terminal_physical.py" "$B" "$B/audit" "$B/control.so" \
  "$D/live_fork_survival_confirm512_16.json" "$B/physical_audit.json" \
  "$D/live_fork_weighted_fresh512_08.json" "$D/fork_projection_fresh512_08.json"
```

The optional `--physical-three` build checks native moves one placement
earlier. Its mask scorer is covered by the independent check above. The
full third-placement census and its effect on search time are separate
experiments.
