# Reserve-final seven-lock routes in the public book

From 244 mature empty seams on the original 24 development seeds, the exact reserve-final solver certified 96 finishes at cycle credit 12 and 36 at credit 14. Each run started after the three actual setup locks and subtracted their already-earned attack and bank credit from its threshold. The six visible pieces and known hold determined all seven remaining placements. The seventh reveal only changed the outgoing hold and, when it matched the reserve, omitted the hold key. No confirmation trace contributed to the graph.

Deduplicating the two targets at each root left 101 certificates. QTris core and independent scalar movement reproduced 2,884 continuation locks across all lawful seventh reveals and verified each actual reset prefix. Each source route also had legal reflected keys and supply. The 101 mirrors added 1,010 ten-lock key checks from reflected snapshots. Across both orientations, 1,466 distinct physical effects touched 166 depth-three boards. All 2,932 direct and held variants passed an independent scalar replay of the normalized keys, board and score class.

After existing wildcard197 aliases were retained, the graft added 212 keyed effects, covering 106 physical effects and 65 new depth and board states. The first three setup locks were already supported, and no depth-three anchor was new. The 212 edges started at depths 3 through 7, in counts 38, 58, 54, 46 and 16. All 1,938,982 original aliases and all 5,040 opening entries kept their keys and numeric IDs.

## Held-out public coverage

Both books used the same indexed native solver and exact allowances on the frozen 31 mature seams from 16 disjoint confirmation seeds. The baseline also agreed with the previous saved wildcard197 exact receipt for every shared seam and target. Both books received the same observed active, hold, preview, remaining bag and score counters. Continuations replanned as each next piece became visible on the recorded tape.

| Target | Wildcard197 public mass | Grafted public mass | Goal PCs on the actual tape | Credits along the played prefixes |
| --- | ---: | ---: | ---: | ---: |
| 12 | 3,776 / 6,354 | 3,783 / 6,354 | 17 → 17 | 227 → 227 |
| 14 | 1,970 / 6,354 | 1,970 / 6,354 | 13 → 13 | 187 → 187 |

All of the added target-12 mass came from seed 406558542 at lock 21, which gained seven of 210 legal futures. The earlier staggered-route attachment increased modeled coverage by the same amount at that seam on a different base graph. The initial keys stayed the same at all 31 seams for both targets. So did every continuation on the actual tapes. None of the 818 independently replayed policy locks used a new edge. The exact-root queries sometimes exceeded a live decision budget. The test measures extra graph coverage with exact search and gives no evidence of a timed gameplay improvement.

[Development certificates and normalized effects](h7_graft_catalog01.json.gz) · [Held-out exact coverage and real keys](h7_graft_public31_01.json.gz) · [Previous wildcard197 parity and timings](../burst_depth4_indexed31.json)

## Reproduction

Use the filtered library and physical tables from [wild-terminal-search.md](wild-terminal-search.md). Run both stages with single-threaded CPU settings and fresh output paths.

```bash
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research/wild-terminal
RT=build/pc10-research/reverse-terminal
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$D/wild_h7_book_graft.py" compile \
  "$RT" "$B/filtered.so" "$B/h7_graft_catalog01.json.gz"
uv run --no-sync python "$D/wild_h7_book_graft.py" evaluate \
  "$B/h7_graft_catalog01.json.gz" "$B/indexed-h7-graft" "$B/h7_graft_public31_01.json.gz"
```
