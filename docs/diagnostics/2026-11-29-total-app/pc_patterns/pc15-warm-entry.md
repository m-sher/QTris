# Starting a fifteen-lock PC plan from empty

Earlier PC15 experiments searched for a route after committing to a ten-lock start. This test gives the fifteen-lock plan its own first move on a mature empty board. It asks whether the current layout corpus contains enough alternatives to justify a public fifteen-lock planner.

Discovery supplied 17 distinct six-row tilings mined from other games. We compiled each tiling and its reflection against native legal moves. The graph joins retained edges only at equal depth and occupancy. The merged graph had 119,304 board, depth, piece and hold-branch keys. The hindsight solver knew all 15 upcoming raw pieces, started with the actual held piece and combo, preserved B2B, and required its first empty return at lock 15. It maximized generated attack plus the increase in payable B2B. The sixteen evaluation seeds were explicitly excluded from layout discovery, and every discovery route names its original seed and report in the frozen census.

At 109 mature PC10 entries with at least 15 locks left, 24 had a fifteen-lock route in this graph. One reached 18 credits (1.2 APP). It exactly tied the recorded continuation after valuing its 20 remaining cells at 0.3 credit per cell. Among the 72 entries where the actual PC10 action forecast less than 70% completion, 19 had a fifteen-lock route and none reached 18 credits. One scored a one-credit improvement over the factual continuation after the material adjustment. Its own cycle earned 15 credits, or 1.0 APP. The exact comparison covers the compiled graph and the factual piece orders. Other tilings and longer combos remain open.

The receipt contains every selected key sequence and the full matched observation count. Each witness and its original prefix are replayed from a real reset with the native gameplay environment and independent scalar movement and scoring. Together they cover 2,480 locks with repeated prefixes. No lookup using the future piece order is used by the live player.

Build the native TetrisEnv extensions, then run from the repository root.

```bash
d=docs/diagnostics/2026-11-29-total-app
p="$d/pc_patterns"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python "$p/pc15_warm_entry.py" "$p/long_cycle_census01.json" "$p/pc15_warm_entry16.json" "$d/public_finish_retile_closed2649_dev08.json" "$d/public_finish_retile_closed2649_rep08.json"
```
