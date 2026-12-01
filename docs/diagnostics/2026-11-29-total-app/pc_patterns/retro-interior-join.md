# One-cell near matches to occupied PC10 states

## What the previous searches covered

The exact re-entry study takes recorded live fallback roots and tests both an existing interior board and any preserving first placement that lands on an interior node. It carries occupied hold, the ordered visible pieces, the seven-bag remainder and scoring counters into a causal continuation. In the expanded fallback sweep, 605 of 5,641 roots had exact nonempty indexed boards, and 901 roots offered an exact edge. Of those, 114 had some causal completion support and seven passed the guaranteed score and material hurdle. Three changed the first physical move. The sweep replayed interventions from live trajectories offline.

The later closed2649 drought study already allowed arbitrary opening bridges to exact occupied suffixes. It was exhaustive at two locks and used a 64-state beam at three and four. It found eight profitable roots among 2,299. The earliest seven improved the independently verified controller by two stock-adjusted credits. [Prior re-entry counts](../continuation-and-search.md), [prior bridge study](retro-drought-approach.md).

The present test uses a near match only to nominate exact descendant states, carries the same held piece and raw-piece cursor through the prospective bridge, and searches up to six visible placements. This changes the search pruning and tests whether a physically small discrepancy can be repaired into a reusable typed state.

## Geometry and proof

QTris zero-pressure board volume changes by four cells per lock and ten per cleared row. Every board and every graph node therefore has even volume. Two full board masks from this setting cannot differ in exactly one bit. The two tested relaxations are one relocated cell in the full board, and one differing bit in a projection onto the bottom four rows. The second class keeps every cell above the projection in the actual state. The proxy’s volume and the real volume must be congruent modulo ten to reach the same board after the same number of locks.

Follow real graph edges from each proxy using the current six known draws and occupied hold. This proposes interior target boards with an exact held piece and equal raw cursor. Keep only nonempty targets with at least two graph locks remaining. For a real board with volume `s` to reach a target of volume `v` in `k` placements, it must delete exactly `(s + 4k − v) / 10` full rows. Reverse those deletions by inserting full rows into the target. The real board must be contained in at least one such lifted mask. This is a necessary cell-alignment test. The independent source key replay also verifies it at factual interior transitions.

Run native legal placement enumeration from the full actual board with the known active piece at each depth. Preserve the bank. Every admitted bridge reaches the exact full target board and held piece without passing through empty. No approximate state answers a graph query. Pass the real joined board, held piece, preview and remaining bag into the exact public solver. Inventory compatibility permits arbitrary order as an upper bound. The causal solver restores hold order and reveals each hidden draw in turn. The paid certificate requires a PC within ten total locks and `ceil(1.2 × total locks + 0.3 × origin cells)` credits in every lawful world.

## Coverage on the eight 512-lock games

Closed2649 contains 98,787 nodes, 98,733 distinct occupied boards and 891,826 typed edges. Depths four and five contain 51,007 nodes. The 986 distinct mature interior contexts on recorded typed graph moves and 268 on fallback share 35 board shapes and 15 board-and-held-piece pairs. They share zero after adding the preview inventory and bag remainder, even when ignoring preview order. The probe verified the row-alignment condition at 8,934 recorded one-to-six-lock windows into exact interior boards, including 5,243 with a clear.

Scan every mature occupied fallback root with ten total locks left in the episode. Age is the number of locks since the last empty board.

| Minimum age | Fallback roots | Exact indexed board | Relocated-cell proxy | Cropped one-bit proxy after material check | Exact reached by proxy-guided search | Any public completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,483 | 252 | 676 | 35 | 33 | 3 |
| 10 | 2,299 | 157 | 639 | 32 | 30 | 3 |
| 40 | 1,398 | 89 | 381 | 17 | 22 | 2 |
| 100 | 502 | 41 | 145 | 7 | 11 | 2 |

The cropped one-bit search initially saw 117 mask matches. Thirty-five passed material congruence and none survived physical row alignment. The relocation search proposed 82 physically reachable states across 33 roots. One witness at each joined root passed independent rules replay and production key playback. Eight of these roots had any compatible inventory on a reached node and three had any causal PC possibility. None guaranteed a PC, even before requiring profitable attack and B2B credit.

The longest completed empty-board gap was 230 locks on seed 701979977. On that seed, the search reached an occupied depth-six board at drought age 202 using four visible moves. Inventory admitted a nominal continuation at that root. The public suffix solver found none playable in order. The receipt contains the exact bridge keys, reached hold, observed preview and bag remainder.

The initial search capped graph frontier and expanded physical parents at 2,500 per root. It exhausted the physical cap on 61 roots and completed every reached-state suffix query. Median time was 2.14 ms and p95 was 1,285 ms, measured standalone CPU. The mask layout can cheaply reject specific crop aliases.

The second pass discarded aligned ports without even an unordered inventory continuation before searching physical moves. It left candidate ports at 248 of the 711 near roots. Twenty exact joins at nine roots remained after the physical search. The tighter filter found an additional inventory-compatible join at age 143 on seed 1608695232. That join had no playable public continuation. The same three roots showed partial causal support. Both passes found zero guaranteed PCs or paid routes, including at the longest droughts. The prefilter reduced the physical cap hits from 61 to 39, median time to 0.16 ms and p95 to 1,154 ms. Independent and production replay rechecked all 42 saved witnesses across the two runs, totaling 123 locks. The zero-certificate result remains bounded by the explored states. The measured support and latency give no case for scaling this approach as a route to 1.2 APP.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
g++ -std=c++17 -O3 -shared -fPIC "$P/retro_bellman_native_v2.cpp" \
  -o /tmp/retro_bellman_native_v2.so
run_interior() {
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 13 uv run --no-sync python "$P/retro_interior_join.py" \
    "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
    "$P/retro_retile_closed2649_01.json.gz" /tmp/retro_bellman_native_v2.so \
    "$D/public_finish_retile_closed2649_long512_08.json" "$@"
}
run_interior /tmp/qtris-interior.json
run_interior /tmp/qtris-interior-prefilter.json --inventory-prefilter
```

[Exact geometry receipt](retro_interior_join_closed2649_01.json), [inventory-prefilter receipt](retro_interior_join_prefilter01.json), [runner](retro_interior_join.py), [verified source panel](../public_finish_retile_closed2649_long512_08_verified.json).
