# Staggered difficult clears in ten-lock returns

A staggered return includes a build between its first clear and its final perfect clear. This study starts at a natural empty board with an occupied hold and a bank of at least four. Credit is generated attack plus the change in the payable B2B bank.

## Recorded routes

The 24 development games and the 16 confirmation seeds are disjoint. The confirmation seeds have two played arms. Within each arm, each mature empty seam with ten recorded locks remaining contributes once. The first empty board after the seam must fall on lock ten for a ten-lock return.

| Cohort | Mature empty seams | Ten-lock returns | Credit ≥12 | Staggered among ≥12 | Missing a graph effect |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 244 | 169 | 137 | 47 | 1 |
| Confirmation selected | 282 | 192 | 157 | 49 | 0 |
| Confirmation paired fit | 315 | 215 | 178 | 69 | 1 |

Every post-lock board in the 165 staggered target-grade returns fits in the bottom four rows. One uses four separated difficult singles. Most use two difficult singles and a PC double, or a difficult single, double and PC single. Wildcard197 already contains all the placement effects of 163 of the 165 staggered paths. Adding the complete consecutive four-single graph and the mixed terminal atlas recovers neither missing path. The effect check includes the board before and after the lock, depth, played piece, clear count, score class and hold use. A scalar replay checks every counted route against the seven-bag tape and observed trajectory. A QTris core replay checks one target-grade staggered route per observed timing in each arm, including its real prefix, for 5,680 locks.

Four difficult singles ending in PC would earn at least 13 credits on every staggered timing with positive intermediate cell stock, even if each nonterminal single is a mini. There are 18 such timings over ten locks. With the same scoring assumptions, the 10 staggered `1+2+1` timings and four `2+1+1` timings each earn at least 12. The 17 `1+1+2` timings can earn 11 with minis and need a stronger clear to reach 12. These are cell-stock and score calculations. Physical reachability, hold and seven-bag availability may reduce the feasible set. The single observed staggered four-single return already appeared in the graph, so the theoretical score floor motivated a search without establishing a large missing family.

## Six fully visible locks

The public check starts after four actual no-clear builds in the bottom four rows. At that point the active piece, five previews and occupied hold suffice for the full six-lock solve. It uses a preserving native repair that requires a clear, a later no-clear build and then a final PC, with every intermediate board nonempty and within four rows. It accepts any tetromino for a no-clear build. Starts with a clear among their first four locks are outside this repair census.

| Cohort | Eligible setups | Graph already offers ≥12 | Repair searched | Staggered repair ≥12 |
| --- | ---: | ---: | ---: | ---: |
| Development | 241 | 141 | 100 | 0 |
| Confirmation selected | 279 | 159 | 120 | 1 |
| Confirmation paired fit | 310 | 179 | 131 | 3 |

Wildcard197 and the full graph have identical target-12 coverage in this census. Of 351 roots searched, 278 had no eligible staggered completion, 69 had a completion below target and four had a target-grade completion. The initial native budget was 40 ms with a 220 ms retry for capped cases. All 351 resolved within the stated node and wall allowances. The independent positive controls started from one known route for each of the ten factual gapped timing patterns with first four builds and verified 10/10 returned plans in core. The slowest control used 67.81 ms of the 500 ms allowance. This gives a correctness check for the census, with separate budgets from the live controller.

The four certifications represent three distinct confirmation sites. Seed 945928515 at cycle lock 21 produced 12 attack and three bank credits instead of seven total in both factual arms. Seed 739068403 at cycle lock 56 in the fit arm produced 10 attack and three bank credits instead of ten total. Seed 1196208256 at cycle lock 266 in the fit arm matched the factual 12 credits with nine attack and three bank. Each verified route returns to empty and keeps B2B. These are short alternatives from played depth-four states. Changed exit hold or combo can affect downstream play. No confirmation route was used to seed a graph.

There were also five starts with a difficult single on lock four and a remaining board inside the bottom four rows. The six-visible search accounted for the two credits already paid in each case. Two finishes reached target at 13 and 15 total credit, both in the fit arm and already in the graph. Two finished below target and one had no staggered completion. The remaining six seams excluded by the initial depth-four criteria had taller boards.

## Development-only overlay

The only missing staggered target-grade route in development occurred at seed 937950368, lock 211. The real keys cleared `0000001012` for 10 attack and three bank credits. Its lock-eight build was absent. The route and its physically valid mirror contributed four new keyed effects after deduplication, allowing existing aliases and all original numeric board IDs to stay intact.

The exact public native solver compared the expanded graph against the full graph on the pre-existing 31 held-out sampled seams. The sum of legal futures in which the policy can reach 12 credits rose from 3,809 to 3,816 of 6,354. All seven new futures were at seed 406558542, lock 21, with 134→141 of 210. The exact first action stayed the same at all 31. On the real tape at the changed seam, the exact overlay policy ran out of target-grade options after four keys that replayed in core. The original game earned nine attack and three bank credits with a ten-lock PC at that seam. The solver used an offline completion budget, so the extra public coverage gives no measured decision-time or gameplay gain.

## Reproduction

Run from the checkout root with the project environment installed. All three studies run without TensorFlow.

```bash
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
B=build/pc10-research/staggered-burst
mkdir -p "$B"
patch --batch -o "$B/staggered_column_repair.c" \
  "$P/column_pc_repair_strict.c" "$P/staggered_column_repair.patch"
cc -std=c11 -O3 -shared -fPIC -fopenmp -I "$P" \
  "$B/staggered_column_repair.c" tetrisenv/TetrisEnv/pathfinder.c \
  -lm -o "$B/staggered_column_repair.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/staggered_burst_facts.py" \
  "$D/live_fork_survival_confirm512_16.json" "$B/facts.json" \
  "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json
uv run --no-sync python "$P/staggered_visible_bursts.py" \
  "$D/live_fork_survival_confirm512_16.json" "$B/staggered_column_repair.so" \
  "$B/visible.json" "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json
uv run --no-sync python "$P/staggered_visible_bursts.py" \
  "$D/live_fork_survival_confirm512_16.json" "$B/staggered_column_repair.so" \
  "$B/controls.json" "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json \
  --positive-controls "$B/facts.json"
uv run --no-sync python "$D/staggered_burst_overlay_audit.py" \
  "$B/facts.json" "$D/live_single_burst_union_cpu31_clean_01.json" "$B/overlay31.json"
```
