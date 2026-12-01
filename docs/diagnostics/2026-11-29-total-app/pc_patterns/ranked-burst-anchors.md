# Scored burst suffixes from unobserved four-lock boards

Wildcard197 originally chose origins from the first four actual moves in its development traces. This pilot starts with the existing book and asks which other four-lock boards could lead to scoring bursts. It uses the previous terminal atlas and native tetromino cover table. The selected-board ranking never reads a confirmation trajectory or its seeds.

## Geometry before compilation

The existing graph has 50,089 bottom-four-row depth-four boards reachable by no-clear edges. A subset of 49,773 has a keyed direct path whose four played pieces form a legal sequence across at most one seven-bag boundary. Excluding the 393 previously observed oriented origins leaves 49,380 candidates. There are 31,094 with more than one four-piece inventory reachable by direct paths. Direct play gives a conservative measure of physical inventory diversity because hold can reach some additional orders.

For each candidate the census joins terminal boards at depths six, seven and eight. A matching terminal board must contain the candidate and admit an exact tetromino cover of the missing cells. Scoring follows the atlas's actual difficult-clear arcs from a mature bank with no initial combo, maximizing over its piece and spin classes. The result is a geometric opportunity count before applying build movement, hold and queue constraints.

| Threshold | Candidates matching a terminal board | Candidates matching a board outside their existing no-clear branches |
| --- | ---: | ---: |
| 12 | 47,279 | 39,124 |
| 13 | 44,275 | 32,905 |

The rank weights the two outside counts by `1 + log2(distinct lawful direct inventories)`. It takes the first 16 reflection classes by rank, retaining either orientation already reachable in the book. This yielded 31 orientations. Each selected board has 6–31 direct inventories and 268–504 matched terminal boards for credit 12 outside its current build branches. A keyed direct prefix for each selected anchor replayed in QTris under a compatible seven-bag phase.

## Native pilot

The existing depth-four compiler retained physically reachable no-clear moves from all 31 selected anchors. The union includes 4,318 terminal start boards, with 204, 4,082 and 32 at depths six, seven and eight. It compiles to 29,929 build effects and 7,339 score effects before matching the existing graph. Independent scalar replay verified all 37,268 normalized direct effects and all 37,268 hold variants. The ranked census took about 68 seconds. The native compile took 17.46 seconds and peaked at 445 MiB.

Adding these routes preserved 1,938,982 original keyed effects and all 5,040 opening entries and their IDs. The graph gained 36,750 keyed effects, including 2,018 leaving depth four, and 6,299 depth and board states. The added routes connect at the existing anchors.

## Disjoint public comparison

The two books used the same indexed native solver on the same 31 frozen seams from 16 disjoint confirmation seeds. The exact baseline reproduced the previous indexed wildcard197 receipt at both targets. A separate timed comparison used the actual 82 ms planner with the usual node cap, public admission, finish and repair behavior, alternating arm order at each seam. It replayed every chosen lock on the actual game tape. This test excludes neural fallback after the planner abstains.

| Measurement | Wildcard197 | Ranked addition |
| --- | ---: | ---: |
| Exact 12-credit mass, all 31 seams | 3,776 / 6,354 | 3,814 / 6,354 |
| Exact 13-credit mass, first seam of each seed | 1,585 / 3,606 | 1,585 / 3,606 |
| First keys admitted in the timed sample | 31 / 31 | 31 / 31 |
| Timed ten-lock PC returns | 20 | 20 |
| Timed ten-lock returns for ≥12 credits | 17 | 17 |
| Timed played prefix credit | 278 | 285 |

The 38 extra target-12 futures were spread across four seams, with two exact first-key changes. No target-13 first decision changed. The timed runs verified 520 placement keys in QTris core. Their slowest admitted decisions were 81.88 and 78.79 ms, and none exceeded 100 ms. The seven extra prefix credits came from two capped roots on the same seed, 674634441. The first seam earned six fewer credits and the later seam earned 13 more. The test measures coverage and bounded planning behavior on recorded roots. The unchanged number of target-grade returns gives no measured from-reset improvement.

None of the 520 initial timed locks visited a selected anchor or used a new edge. A follow-up solved the five seams where exact mass or the bounded keys changed, and replayed two bounded repeats in reversed order. At seed 674634441 lock 261, the extra graph changed the public choices onto an existing 13-credit return. The baseline stopped after three keys. Exact replay and both bounded orders reproduced that difference. At the same seed's first seam, both exact paths made 12 credits. One bounded repeat tied at 12 and the opposite order tied at six, so the initial loss did not isolate an effect of the graph. The other three follow-up roots kept the same credit and completion results.

[Census and frozen rank](ranked_census01.json.gz) · [Compiled suffixes](ranked_catalog01.json.gz) · [Paired public receipt](ranked_public31_01.json.gz) · [Replay and bounded repeats](ranked_diagnose31_01.json.gz)

## Reproduction

Create a fresh output directory in the checkout's Linux build area. The cover library is built from the existing `terminal_burst_covers.c` source.

```bash
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
B=build/pc10-research/ranked-burst-anchors
mkdir -p "$B"
cc -O3 -shared -fPIC "$P/terminal_burst_covers.c" -o "$B/cover.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$D/ranked_burst_anchors.py" rank \
  "$B/cover.so" "$B/ranked_census01.json.gz"
uv run --no-sync python "$D/ranked_burst_anchors.py" compile \
  "$B/ranked_census01.json.gz" "$B/ranked_catalog01.json.gz"
uv run --no-sync python "$D/ranked_burst_anchors.py" evaluate \
  "$B/ranked_census01.json.gz" "$B/ranked_catalog01.json.gz" \
  "$B/indexed-cache" "$B/ranked_public31_01.json.gz"
uv run --no-sync python "$D/ranked_burst_anchors.py" diagnose \
  "$B/ranked_catalog01.json.gz" "$B/ranked_public31_01.json.gz" \
  "$B/indexed-cache" "$B/ranked_diagnose31_01.json.gz"
```
