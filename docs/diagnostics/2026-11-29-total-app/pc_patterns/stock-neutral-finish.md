# Can the last six placements repair a near-target 35-lock window?

Across the two frozen 192-lock panels and the 512-lock panel, 891 overlapping, mature, non-PC windows preserved cell count over 35 locks. The best earned 40 credits. Of these windows, 187 earned at least 38. For every one of the 187, the last six pieces could not reach 42 credits while clearing the required rows, even granting arbitrary geometry and a free ending hold. Credit here is generated attack plus the change in payable B2B since the beginning of the window.

A second test kept only the first 29 factual placements and allowed the six remaining moves to end on any nonempty board. Each starting position had mature B2B, nonempty stock, and enough recorded horizon for the full window. There were 2,762 overlapping prefixes without a perfect clear. Nine had already spent too many rows to return to the starting cell count. For 2,743 of the other 2,753 prefixes, the known six pieces, hold actions, score table and remaining row budget ruled out 42 credits before any placement search. Native B2B-preserving, non-PC placement search exhausted the remaining ten even with free ending hold. The largest ten-case search stayed below the 150,000-visit limit. Requiring the initial held piece back at the end admitted only one of those ten to geometry.

The six-lock bound gives a generous full spin on every scoring T and allows row counts up to each piece's B2B-preserving non-PC ceiling. O shares the same footprint through rotation and cannot enter a pose blocked in all four directions; it has no eligible clear. I can clear up to four rows and the remaining pieces up to three. The bound checks both hold decisions. Occupied hold consumes exactly one raw piece per lock, so all six raw pieces were publicly known. The native search also checks top-out, the actual 50-hole cap, and playable keys. A separate scalar implementation reproduced 220 bound values in the verifier and matched all 5,880 saved arm values in review. At the lower factual score threshold with the factual ending hold, seven of 20 positive controls returned a witness, verified across 1,747 full-prefix placements. The other 13 positive controls reached their 500,000-visit budget. The ten unrestricted target cases all returned a resolved result.

This excludes a final-six repair for these 29-lock histories. An improvement within the non-PC, equal-stock target must change at least one earlier placement on the audited windows. The finding does not establish a global limit for MCTS or for histories that include perfect clears.

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gcc -O3 -std=c99 -fPIC -shared -fopenmp "$P/stock_neutral_finish.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/stock_neutral_finish.so"
uv run --no-sync python "$P/stock_neutral_finish.py" /tmp/qtris-stock-targeted.json "$B/stock_neutral_finish.so" "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json
uv run --no-sync python "$P/stock_neutral_finish.py" /tmp/qtris-stock-broad.json "$B/stock_neutral_finish.so" "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json --all-prefixes
uv run --no-sync python "$P/verify_stock_neutral_finish.py" "$P/stock_neutral_any_prefix01.json" "$P/stock_neutral_finish01.json" "$B/stock_neutral_finish.so" /tmp/qtris-stock-check.json
```
