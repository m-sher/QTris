# What completing every partial warm-root query would change

Across the two 192-lock closed2649 panels and the eight 512-lock games, every partial native query was a mature empty-board entry with a 12-credit target. Each returned a timely key and had already solved the selected root action over all compatible public reveals. We re-solved every competing action using the same public observation, closed graph, and native planner with an eight-second limit and 40 million nodes per call. All 35 searches completed.

| Panel | Partial entries | Different physical first move | Extra expected target-grade cycles | Extra expected attempt credit | Extra expected attempted locks |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 8 × 192 | 12 | 6 | 0.283 | 4.148 | 2.090 |
| Second 8 × 192 | 6 | 4 | 0.132 | 1.494 | 0.896 |
| 8 × 512 | 17 | 10 | 1.007 | 10.970 | 4.980 |

Each expectation uses the native planner’s uniform distribution over that entry’s compatible hidden bag completions. We sum the changes in those probabilities or credits over the fixed observed entries. The 512-lock panel needs 497 additional credits. Charging 1.2 for each extra attempted lock leaves 4.99 credits of extra expected attempt surplus on these recorded entries. A different first move could affect the length and value of a later fallback, so this is a local opportunity estimate. The test gives little reason to prioritize a universal warm-root cache over recovering from long nonempty droughts.

Reproduce from the checkout root with

```bash
d=docs/diagnostics/2026-11-29-total-app
p="$d/pc_patterns"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python "$p/warm_deadline_headroom.py" build/pc10-research/retro_bellman_anytime.so "$p/warm_deadline_headroom24.json" "$d/public_finish_retile_closed2649_dev08.json" "$d/public_finish_retile_closed2649_rep08.json" "$d/public_finish_retile_closed2649_long512_08.json"
```
