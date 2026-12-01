# Public search timing with alternative inventory and suffix tables

Four local native builds were tested on the same 218,965-node graph.
Each compared 606 uncapped queries, at targets zero and twelve, from
16 reset positions, 32 mature empty entries and 255 later positions on
the recorded trajectories. All returned the original physical first
action and keys, completion and target counts, successful and attempted
credit, and attempted locks. Query times exclude graph construction and
index allocation. The 255 later positions are drawn from the original
traces wherever their depth and board occur in the expanded graph.

| Variant | Starting kernel | Median cold target-12 query, ms | Sum across 32 mature target-12 queries, ms | Computed states on those mature queries |
| --- | --- | ---: | ---: | ---: |
| Merge equivalent known suffix subgraphs | Ordinary | 396 → 371 | 1,067 → 1,073 | 4,435,267 → 4,033,280 |
| Also cache credit for short known tails | Ordinary | 355 → 349 | 1,064 → 993 | 4,435,267 → 3,787,870 |
| Precompute partial inventory compatibility | Indexed | 278 → 251 | 756 → 656 | 4,435,267 → 4,435,267 |
| Index the last unknown piece against the remaining bag | Indexed | 328 → 284 | 942 → 813 | 4,435,267 → 4,300,967 |

Each row alternates the order of its two builds. The starting kernel
varied across rows and its wall time varied between repeats. Mature
queries have a long right tail. For the partial inventory table, the
median moved from 8.88 to 8.75 ms. All four measurements concern exact
queries, and bounded decisions can change with elapsed time.

[Benchmark driver](suffix_class_benchmark.py) · [Known suffixes](suffix_class_benchmark01.json) ·
[Short tails](suffix_class_benchmark_tail01.json) · [Partial inventory](partial_supply_benchmark01.json) ·
[Last reveal](last_reveal_benchmark01.json)

## Reproduction

The first two patches each apply directly to the original native header.
The second already contains the suffix-class change. The last two each
apply on top of `retro_indexed_inventory.patch`. Give each patch its own
build directory and compile the main translation unit against its local
patched header. For example, the partial inventory comparison uses the
following commands from the checkout.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research/supply-reproduction
for variant in indexed partial; do
    mkdir -p "$B/$variant"
    cp "$P"/retro_bellman_{anytime,native_v2}.cpp "$B/$variant/"
    patch "$B/$variant/retro_bellman_native_v2.cpp" "$P/retro_indexed_inventory.patch"
done
patch "$B/partial/retro_bellman_native_v2.cpp" "$P/retro_partial_supply_index.patch"
for variant in indexed partial; do
    g++ -std=c++17 -O3 -shared -fPIC "$B/$variant/retro_bellman_anytime.cpp" -o "$B/$variant/solver.so"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$P/suffix_class_benchmark.py" "$D/live_fork_survival_confirm512_16.json" \
  "$B/indexed/solver.so" "$B/partial/solver.so" "$B/exact.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$D/partial_supply_anytime.py" "$B/bounded" "$B/paths.json"
```

## Bounded production continuations

The same graph, openings and 82 ms production planner were tested at 31
mature entries, alternating the two indexed builds on one CPU. Each
admitted its first move at all 31 roots. Precomputing partial inventory
reduced the median first decision from 36.66 to 27.88 ms and partial
first queries from six to four. Both made 20 ten-lock perfect clears,
17 worth at least 12, nine worth at least 13 and eight worth at least
14. Thirty of the 31 complete key trajectories matched. The remaining
pair handed off with zero credit in both arms. The longest decision
was 78.94 ms for the original index and 78.60 ms with precomputation.
This timing study supports a faster bounded query on these sampled
entries. It supplies no full-game APP evidence.
[Bounded replay](../partial_supply_anytime31_01.json)
