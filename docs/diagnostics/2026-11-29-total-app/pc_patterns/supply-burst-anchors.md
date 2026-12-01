# Public supply for missing six-lock finishes

This study revisits depth-four boards using legal piece supplies. The earlier wildcard catalog compiled 393 orientations of boards that the development controller actually played. The geometry-ranked pilot then selected unobserved boards by terminal-shape counts. Here the selection criterion is a verified six-lock finish on a public supply where the existing wildcard197 graph offers less than 12 credits.

## Development experiment

All 244 mature empty seams came from the original 24 development games. Each seam supplied the active piece, five previews, occupied hold and the tracked bag remainder. The search proposed several distinct first moves from the existing graph and used a width-12, no-clear setup beam for each. It ranked prefixes by surface height, covered volume and roughness, without reading pieces beyond the initial preview. It retained one new distinct depth-four state per chosen first move and excluded the 393 previously observed oriented anchors. All 244 seams produced at least two first effects. There were 1,413 keyed prefixes reaching 387 unobserved oriented anchors.

Each prefix was tested against the original four next reveals and two further four-piece sequences sampled from the lawful bag remainder after the known six. The sampler used a fixed discovery namespace and excluded any duplicate sequence at the seam. After four no-clear locks, all six remaining pieces were visible. The exact indexed book checked target 12, followed by indexed repair on graph misses. Credit is generated attack plus payable bank gain. The four no-clear setup moves earned zero.

| Six-visible outcome | Real next reveals | First sampled tail | Second sampled tail | Total |
| --- | ---: | ---: | ---: | ---: |
| Existing book reaches 12 | 20 | 18 | 22 | 60 |
| New indexed repair reaches 12 | 9 | 16 | 9 | 34 |
| A completion below 12 | 119 | 133 | 128 | 380 |
| No completion | 1,265 | 1,246 | 1,254 | 3,765 |

All 4,239 cases resolved. Independent checks replayed 5,652 setup locks and checked all 732 actual and sampled tapes against their starting bag remainders. The 34 new witnesses cover 22 mature seams and 19 anchors. Selection ranked the anchors by distinct development seeds and seams with new witnesses, then by the fraction of tested supplies with a new witness. All 19 fit within the cap of 24. Deduplicating routes and allowing at most four per anchor left 28 ten-lock certificates. QTris core verified every certificate and verified the actual-world routes from their original reset prefixes. There were 214 physical effects after deduplication, and both the direct and hold key forms passed independent scalar replay. The three discovery source hashes, all sampled worlds and their public setup keys are saved independently of the holdout.

## Frozen public comparison

The loaded overlay added 130 keyed effects and 40 depth and board states. Every new effect starts at depth four through eight. The four-lock setup keys in the certificates were already present in the graph. All 1,938,982 baseline keyed effects and 5,040 opening entries kept their keys and numeric IDs. The confirmation report used for testing is disjoint from every discovery seed.

| Measurement | Wildcard197 | Supply addition |
| --- | ---: | ---: |
| Exact 12-credit mass on 31 seams | 3,776 / 6,354 | 3,782 / 6,354 |
| Exact 13-credit mass on first 16 seams | 1,585 / 3,606 | 1,586 / 3,606 |
| Bounded first keys admitted | 31 / 31 | 31 / 31 |
| Bounded ten-lock PC returns | 20 | 20 |
| Bounded ten-lock returns earning ≥12 | 17 | 17 |
| Bounded played prefix credit | 278 | 278 |

The exact target-12 gain of six legal futures occurred at seed 674634441 lock 261. The exact target-13 gain of one occurred at seed 393347703 lock 21. Each gain changed the modeled first keys at its threshold. Both books used the same indexed solver, and the baseline reproduced every available archived exact result. The timed comparison used the production 82 ms planner, with the same node cap and alternating arm order. It admitted all first moves, with peak decision times of 78.92 and 79.05 ms, and both arms had zero decisions over 100 ms. An independent replay checked all 513 executed keys in QTris core. No timed path visited a selected anchor or used an added edge. This small increase in modeled coverage did not change the timed payouts.

[Frozen discovery and sampled supplies](supply_discovery01.json.gz) · [Typed certificates](supply_catalog01.json.gz) · [Held-out coverage and actual paths](supply_public31_01.json.gz) · [Independent edge and path replay](supply_edges31_01.json.gz)

## Reproduction

Use the physical tables and filtered library described in [wild-terminal-search.md](wild-terminal-search.md). Discovery reads only the fixed development traces. Use fresh output filenames in the Linux build directory.

```bash
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research/supply-burst-anchors
W=build/pc10-research/wild-terminal
RT=build/pc10-research/reverse-terminal
mkdir -p "$B"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$D/supply_burst_anchors.py" discover \
  "$W/filtered.so" "$RT" "$B/indexed-cache" \
  "$B/supply_discovery01.json.gz" "$B/supply_catalog01.json.gz"
uv run --no-sync python "$D/supply_burst_anchors.py" evaluate \
  "$B/supply_discovery01.json.gz" "$B/supply_catalog01.json.gz" \
  "$B/indexed-cache" "$B/supply_public31_01.json.gz"
uv run --no-sync python "$D/supply_burst_anchors.py" audit \
  "$B/supply_catalog01.json.gz" "$B/supply_public31_01.json.gz" \
  "$B/supply_edges31_01.json.gz"
```
