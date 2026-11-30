# Approaching a PC10 graph suffix during an empty-board drought

The closed2649 512-lock panel yielded eight preserving bridges into an occupied PC10 suffix at 2,299 mature drought roots (0.35%). Seven were the first qualifying approach in an observed drought. Those seven earned two additional credits after charging for material on the independently verified controller’s recorded continuations. For scale, the panel was 497 credits below 1.2 APP. [Long-panel accounting](../closed2649-long-and-coupled-bags.md).

## What this covers

`retro_reentry.py` tests an existing node and a placement whose immediate afterboard exactly matches a graph node. `retro_variable_recovery.py` uses that same immediate board equality at an alternate depth. `retro_bridges.py` and `retro_suffix_bridge.py` allow an outside-book intermediate board over two locks starting at a graph node. The new test takes two to four arbitrary legal placements from ordinary fallback positions and requires that the earlier afterboards remain outside the graph. The target is an existing occupied suffix rather than an extension of graph geometry.

Reconstruct the physical board, bag remainder, occupied hold, B2B, combo and draw cursor from every recorded key. Include mature nonempty `anytime_mcts` and `anytime_prior` roots with at least 10 locks since the last empty board and at least 10 locks until the cap. Of 2,483 before the drought-age gate, 2,299 qualified. Keep the first qualifying approach per observed drought for paired follow-up. The elapsed-age gate uses history available at the decision.

Enumerate legal B2B-preserving first placements and every preserving second placement. Before depths three and four, keep 64 unique states ordered by the native board cost and accrued attack, bank and combo. Use exact board equality only at the intended join. The approach keys consume public draws and can be committed without learning the next reveal. Use the existing public graph evaluator to certify the suffix for every remaining bag reveal, adapting subsequent graph moves only after observing those reveals. The entire route must reach empty in no more than 10 locks and earn at least `ceil(1.2 × locks + 0.3 × initial occupied cells)` in every compatible world. This charges three credits per row of initial material.

## Recorded control

The one-lock control found zero qualifying joins. Geometry occurred at 553 roots at depth two, 892 at depth three, and 1,184 at depth four. At respectively 72, 122 and 184 roots, at least one of the inspected public conditional solves had completion support. The strict all-world score and public-continuation requirement reduced the field to two 2-lock, three 3-lock, and three 4-lock bridges. All eight source boards and their intermediate boards were outside the graph. The depth-two pass was exhaustive at all roots. Depth three and four results describe the bounded search.

| Seed | Lock | Locks since empty | Bridge / total locks | Certificate worlds | Expected headroom | Recorded extra credit | Recorded extra credit with stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 937950368 | 239 | 18 | 4 / 7 | 7 | 1 | 0 | 0 |
| 1608695232 | 480 | 74 | 4 / 6 | 1 | 1 | 0 | 0 |
| 266817941 | 174 | 153 | 2 / 7 | 2 | 1 | 0 | 0 |
| 266817941 | 224 | 43 | 3 / 7 | 1 | 1 | 7 | 1 |
| 470066858 | 375 | 39 | 3 / 6 | 1 | 0 | 3 | 0 |
| 500198114 | 188 | 42 | 3 / 8 | 2 | 0 | 1 | 1 |
| 500198114 | 390 | 104 | 2 / 6 | 1 | 0 | 3 | 0 |
| 500198114 | 394 | 108 | 4 / 7 | 6 | 0 | 0 | 0 |

The last row shares a drought with lock 390. Four of the other seven roots changed the first physical action. All eight alternatives reached empty and kept B2B in independent rules replay and the game core. The same-seed, same-horizon reference was the closed2649 controller whose full 4,096 locks passed independent and engine checks. The seven earliest earned 14 raw credits of improvement and used 40 more cells, leaving two extra after stock adjustment. In those two positive cases, the bridge generated one adjusted credit each. The standalone CPU scan took 23.49 ms median and 29.43 ms p95 per root. No query exhausted the research deadline. Live latency shares the clock with fallback and has not been measured. [Independent controller replay](../public_finish_retile_closed2649_long512_08_verified.json).

## Fresh matched continuations

Replay each earliest qualifying root on eight common randomly sampled legal bag tails. The bridge arm plays its fixed approach and adaptive suffix before following the scalar fallback. Control executes the archived first move and then uses the same scalar fallback. All 56 pairs preserve the bank to H24, and every certified bridge finishes. QTris key replay checked all 2,688 locks.

At the route horizon, the seed-weighted difference was +10.163 raw credits and +1.013 after charging for terminal stock. At H24 it was +10.275 raw and +1.313 stock-adjusted, with 29.875 fewer cells. Stock-adjusted H24 improved in 30 pairs, tied in 10 and declined in 16. The bridge arm registered one extra PC per pair. This continuation uses a weaker common scalar policy, while the recorded short comparison uses the actual controller. The low rate of certified roots limits the contribution either estimate could imply.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
PANEL=$D/public_finish_retile_closed2649_long512_08.json
g++ -std=c++17 -O3 -shared -fPIC "$P/retro_bellman_native_v2.cpp" \
  -o /tmp/retro_bellman_native_v2.so
run_approach() {
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 13 uv run --no-sync python "$P/retro_drought_approach.py" \
    "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
    "$P/retro_retile_closed2649_01.json.gz" /tmp/retro_bellman_native_v2.so "$PANEL" "$@"
}
run_approach /tmp/retro-drought-approach.json
run_approach /tmp/retro-drought-follow.json --paired-scan /tmp/retro-drought-approach.json
```

[Scan receipt](retro_drought_approach_closed2649_01.json), [paired follow-up](retro_drought_approach_follow01.json), [runner](retro_drought_approach.py), [reference trace](../public_finish_retile_closed2649_long512_08.json).
