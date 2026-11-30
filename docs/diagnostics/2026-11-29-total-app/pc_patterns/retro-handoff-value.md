# Measuring the PC10 fallback handoff

The original stopping-value solver assigns zero excess value to every fallback handoff. The earlier board-material arm charged a constant per cleared row. The prior warm-exit and fallback studies used fixed planner prefixes, material scores, or separate fallback ranking experiments. None measured the continuation payoff at the possible stopping states and then used it to select a PC10 route. [Stopping utility](retro-utility.md), [live opening comparisons](../public-opening-return-experiments.md), [existing continuation tests](../continuation-and-search.md).

The direct measurement changes choices at recorded failed cycles. The added raw attack and payable credits came with a loss of terminal stock equivalent to roughly two cleared rows. At the project’s 0.3-credit-per-cell adjustment, the advantage reverses on both seed panels.

## Matched design

Use the closed2649 graph, original opening, zero incoming garbage and its two separate eight-game panels. Independently reconstruct the exact board, occupied hold, public queue, B2B, combo, seven-bag remainder and raw cursor at every source lock. Test two cohorts.

- The prospective late-cycle scan finds 283 mature roots at depths six through nine with 32 locks before the cap. Hash sampling selects up to three per seed, yielding 42 roots across 14 seeds. All happened to have a completion path on the fully visible pieces.
- Include all 26 mature starts of the salvage test with an exact zero-completion graph receipt and 32 locks before the cap, 13 in each panel. These are depths two through four. Enumerate prefixes through up to six displayed pieces. A sixth piece can be used with occupied hold and no unseen draw. The exact 1.0-credit constant rule reproduced all 26 recorded salvage prefixes, including the 17 immediate handoffs.

Enumerate relevant graph actions in the known order and admit an immediate stop at each reachable state. Merge identical depth, board, hold and scoring counters by retaining the highest earned prefix credit. Compare completion first, constant excess at 1.2 per lock, constant plus a four-credit completion bonus, and a material baseline paying 0.3 per stocked cell at handoff. An additional 1.0-credit constant baseline matches the live salvage rate.

For the measured value, play every candidate graph prefix and then the same preserving scalar fallback to a total of 16 locks on four common hypothetical bag streams. This estimates generated attack and the net payable bank delta at a fixed horizon. It reads only current previews and samples lawful unseen bags. Select the highest mean among equally surviving choices, breaking ties by flat utility. Freeze the selected route and replay it and each baseline on the actual tape and eight separately seeded holdout tapes. Both arms observe new pieces normally after the handoff. They use the same fallback without further graph re-entry. Replay graph and fallback keys through independent geometry/scoring and through the production game core.

## Results

All compared forks completed. The 42 late-cycle roots supplied 223 candidate stopping states and 1,017 verified arm and tape pairs, totaling 32,544 locks. The 26 misses supplied 1,261 stopping states and 891 pairs, totaling 28,512 locks. Credit estimates weight seeds equally. Terminal stock adjustment adds 0.3 credit per occupied cell at the endpoint.

| Cohort and comparator | Different first decisions | Held-out H16 credit | Held-out H16 stock-adjusted | Held-out H32 credit | Held-out H32 stock-adjusted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Late cycles vs exact completion and both constant rules | 1 / 42 | +0.069 | −0.021 | +0.196 | −0.098 |
| Late cycles vs stock-only handoff | 9 / 42 | +0.851 | +0.074 | +0.884 | +0.080 |
| Misses vs archived-equivalent 1.0 constant | 17 / 26 | +3.221 | −1.225 | +3.846 | −1.732 |
| Misses vs 1.2 constant | 19 / 26 | +3.743 | −1.359 | +4.475 | −1.973 |

At the late-cycle roots, measured payoff changed three routes but found no additional completed graph PC. Its actual-tape H32 difference from exact completion was −0.286 raw and +0.286 stock-adjusted per root.

At the misses, measured payoff played a partial route at 25 of 26 roots. The archived-equivalent constant continued at nine, and the 1.2 constant continued at seven. The measured policy’s held-out H32 difference from the archived-equivalent constant was +3.009 raw and −0.714 adjusted on development, and +4.683 raw and −2.750 adjusted on replication. It edged the comparator on 135 of 208 tails in raw credit, tied 48 and lost 25. It left 18.59 fewer cells at H32. The raw credit gains disappear above 0.207 credit per retained cell. The same comparator on the actual tapes gave +4.750 raw and −2.589 adjusted.

As a geometry control, choose the higher and lower measured continuation of distinct stop boards after matching prefix length, earned credit, exit cell count, hold, bank and combo. At 13 late-cycle roots the higher-ranked board earned +6.169 raw and +2.513 stock-adjusted credits at H32 on the reserved tapes. This often led the common fallback to a PC from the favorable shape, and exact graph completion already selected a route at these roots. At 25 misses, the matching geometry contrast gave +6.629 raw and −3.125 stock-adjusted. A cashing preference remains even after matching starting material.

Selecting miss prefixes with the same 0.3-credit stock adjustment at fit H16 reversed the trade-off. This arm continued at 23 of 26 roots and changed 21 first decisions relative to the archived-equivalent 1.0 constant. On the same reserved H32 tapes, it earned −3.105 raw and +1.509 stock-adjusted credits. The adjusted gains were +2.375 on development and +0.643 on replication. On the actual tapes it earned −1.375 raw and −0.143 stock-adjusted. Repeated branches under the unchanged choices matched their earlier receipts exactly. The measured score can change the timing of attack and stock use. Neither objective established a durable gain in both.

The raw measured query was 54.5 ms median and 139.6 ms p95 at warm exits, and 337.7 ms median and 1,197.4 ms p95 at misses on a single CPU core. Enumerating exact stopping states alone took 0.030 and 0.183 ms median, respectively. The continuation scorer is too slow for the 82 ms planner budget. The tests cover the observed mature warm decisions and already failed PC10 cycles. They provide no measurement of selecting an opening from empty or continuing after handoff with the deployed neural MCTS.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
DEV=$D/public_finish_retile_closed2649_dev08.json
REP=$D/public_finish_retile_closed2649_rep08.json
run_handoff() {
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 13 uv run --no-sync python "$P/retro_handoff_value.py" \
    "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
    "$P/retro_retile_closed2649_01.json.gz" "$@"
}
run_handoff /tmp/retro-handoff-warm.json "$DEV" "$REP"
run_handoff /tmp/retro-handoff-miss.json "$DEV" "$REP" --closed-miss
run_handoff /tmp/retro-handoff-miss-stock.json "$DEV" "$REP" --closed-miss --stock-valued
```

[Warm-exit receipt](retro_handoff_value_closed2649_01.json), [closed-miss receipt](retro_handoff_value_closed2649_miss01.json), [stock-adjusted selection receipt](retro_handoff_value_closed2649_miss_adjusted01.json), [runner](retro_handoff_value.py).
