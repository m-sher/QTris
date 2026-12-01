# A seven-lock finish before the last reveal

The wildcard repair searches from a mature depth-three state with occupied hold. It plays the six visible pieces and the known reserve over seven locks. The last lock places the reserve, leaving the newly revealed active piece in hold. If the final active piece and reserve have the same type, the controller can omit the hold key. The certificate fixes the first six locks and all final movement keys before the seventh piece is revealed.

The new native index reuses the physically verified six-row terminal tables. At the indexed last one to three locks it allows only words whose final piece comes from hold. The fourth-last optimistic footprint screen uses the same restricted word mask. The query checks the length of the real preview before reading any slot, including the final sentinel. The filter bypasses a cold bank, an uninitialized wildcard mask and nodes outside the table's material range. Folded collisions only retain extra work. The ordinary forward solver still verifies movement, score and hold, with the same witness ordering.

## Bounded native results

The 18 oracle sites were frozen by an earlier exhaustive first-move and reveal search. Each has at least one first move that allows credit 12 in every lawful seventh-piece world, and the factual first move fails in at least one. Repeated arms with the same seed, lock, physical inputs and winning first effect count once. The independent cohort contains every eligible mature depth-three state on the closed arm of eight fresh 512-lock reset games. None of its seeds occurs in the oracle source. Each query subtracts the credit already earned during the first three locks from target 12.

| Cohort | Sites | 8 ms ordinary → indexed | 40 ms | 75 ms | 600 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen oracle opportunities | 18 | 0 → 3 | 5 → 15 | 8 → 17 | 17 → 17 |
| Disjoint natural depth-three states | 127 | 8 → 28 | 30 → 55 | 41 → 58 | 58 → 58 |

The two builds agree on exact status, credit and first-witness keys at every one of the 145 sites. At the 600 ms cap, medians fell from 78.38 to 17.24 ms on the oracle sites and from 44.52 to 11.15 ms on the disjoint states. Indexed maxima were 54.63 and 63.45 ms. The index visited 201,785 vs 1,169,381 nodes on the oracle sites and 1,123,883 vs 5,856,283 on the disjoint sites. The timed arms alternated order. A short preflight found the same 17 oracle witnesses, with one more certification for each build under the tight 8 ms budget. These times include native certificate conversion and cover the repair query alone.
[Full query and replay receipt](wild_terminal_benchmark01.json.gz) · [Oracle preflight](wild_terminal_oracle01.json.gz)

The unrestricted wildcard optimum was 12–16 across the 17 oracle certificates. It agreed across builds and did not improve on their first target-grade witnesses. All 17 indexed witnesses choose the same first physical effect as the exhaustive all-reveal oracle and differ from the factual first effect. Thirteen of the published oracle witnesses directly exposed a reserve-only sequence after normalizing played pieces and keys. Commanding the same known first six locks can also certify four sites whose original oracle witness happened to vary by reveal. The one remaining oracle site, seed 1196208256 at lock 224, resolves without a reserve-only completion.

## What transfers to new play

In the eight disjoint games, seven sites on three seeds admitted an indexed all-reveal certificate while the factual first move failed in at least one lawful reveal even with optimal six-lock continuation. Six also failed to reach target on the actual reveal after the factual first move. The other indexed certificates include 42 with the same first effect as factual. Both arms of the query comparison use the same seven-lock repair, so the index changes deadline availability and leaves solved decisions intact.

| Seed | Lock | Factual first reveal coverage | Actual ten-lock attack + bank | Indexed attack + bank |
| --- | ---: | ---: | ---: | ---: |
| 1115583158 | 209 | 0/2 | 4 + 2 | 9 + 3 |
| 1115583158 | 374 | 2/5 | 7 + 2 | 10 + 3 |
| 1115583158 | 404 | 2/3 | 10 + 3 | 9 + 3 |
| 200372217 | 179 | 1/4 | 7 + 2 | 9 + 3 |
| 200372217 | 499 | 1/6 | 7 + 2 | 9 + 3 |
| 773622058 | 24 | 1/5 | 2 + 1 | 10 + 3 |
| 773622058 | 439 | 0/3 | 8 + 2 | 9 + 3 |

These snapshots total 45 attack and 14 bank credits on the actual ten locks and 65 attack plus 21 bank credits on the seven certified alternatives with their shared prefixes. The factual boards at locks 209 and 24 were still occupied at the end of the window. New ending hold or combo can also change the subsequent trajectory, so the 27-credit difference is conditional on these played roots. The broad census includes roots where the book already has a successful policy. It gives no coverage estimate for a particular planner intervention or measured from-reset gain.

All 305 lawful world continuations from the 75 main witnesses and one boundary witness independently replayed in QTris core and the scalar move checker, covering 2,135 tested continuation keys. The actual world's keys also replayed from the original reset for each certificate. Fifteen world replays used the same-type rule that omits the hold key. Seven additional public input checks agreed with the strict search at 30–70 total material cells, including two cold-bank queries. The index's admitted word masks matched an independent hold-transition enumeration over all 399 reserve-only terminal input combinations. All 18 oracle queries also resolved with address and undefined-behavior sanitizers enabled. An uninitialized filtered library reproduced the ordinary visit counts and exact outputs at these 18 sites.

## Reproduction

Use the physical tables generated in [terminal-index-search.md](terminal-index-search.md). Build the ordinary and filtered wildcard kernels against the same source.

```bash
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
B=build/pc10-research/wild-terminal
RT=build/pc10-research/reverse-terminal
mkdir -p "$B"
patch --batch -o "$B/column_pc_wild_index.c" \
  "$P/column_pc_repair.c" "$P/column_pc_wild_index.patch"
cc -std=c11 -O3 -shared -fPIC -fopenmp "$P/column_pc_repair.c" \
  tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/control.so"
cc -std=c11 -O3 -shared -fPIC -fopenmp -I "$P" \
  "$B/column_pc_wild_index.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/filtered.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/wild_terminal_benchmark.py" \
  "$D/live_fork_survival_confirm512_16.json" "$P/partial_root_certificates_all01.json.gz" \
  "$D/live_burst_wildcard197_512_08.json.gz" "$RT" "$B/control.so" "$B/filtered.so" \
  "$B/wild_full.json.gz"
```
