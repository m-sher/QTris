# Staged public openings for scored PC10

Generating new opening candidates directly from legal placements found scored continuations that agree before the next reveal. The two novel policies added nine executable graph edges. They changed neither the optimal public path counts on their discovery roots nor a first decision or completion count across 71 independent warm roots.

## What limits current public closure

On 39 previously held-out warm roots, the full closed2649 atlas could earn at least 12 credits in 7,108 of 8,190 lawful worlds with all ten pieces known. Its real six-piece observation supported 3,798 worlds. On the older depth-five graph, seeing one extra piece at every decision raised the root-equal target rate from 48.04% to 64.53%. The known-order rate was 86.53%. [Full-atlas joins](retro-vertical-joins.md), [information bounds](retro-information-bounds.md).

The current test measured when the exact public target policy first had no continuation as hidden pieces were revealed. It used one independently selected warm root per seed from the two evaluation panels. Of 2,384 target misses across 4,530 worlds, 28 became impossible after the first reveal, 76 after the second, 836 after the third and 1,444 after the fourth. The last two reveals account for 95.6% of detected misses. These counts mark when the available graph first proves failure along the selected public policy. Earlier actions can cause a failure that becomes detectable later.

Depth-four and depth-five retile searches created new paths to existing unscored boards. Reverse suffix extensions generated new ways out of later boards. The shared-prefix search instead kept one existing first action and produced two known-order witnesses with no causal gain. Vertical joins added 38,688 independently checked effects and only two causal target worlds out of 8,190, with zero gain at the incumbent first action. The earlier contingent repair searched preserving fourth moves from already stopped depth-three positions. These results motivated generating the first three physical placements from scratch and selecting alternatives explicitly by their agree-before-reveal support. [Shared prefixes](retro-shared-prefix.md), [contingent repair](retro-contingent-repair.md).

## Discovery and independent evaluation

Pick one mature empty seam with occupied hold per seed by a frozen hash. Eight seeds in the development panel supply discovery. Sixteen separate seeds in the replication and long panels supply evaluation. All seams follow their real seeded preserving key paths. The first and second searches keep native placements within four rows, preserve B2B, and rank unique afterstates by native board cost and earned credit. Breadth is allocated across distinct physical first outcomes. The third layer retains up to three times the 128-state forward width. A four-row static cover with the hypothesized remaining inventory prioritizes setup states and fourth moves. A miss in this bounded search leaves the world unresolved.

At the fourth decision, the planner has seen three extra pieces. Once the fourth placement is made and another piece is revealed, all six remaining plays are visible. The existing preserving ColumnPC gets 10 ms and 100,000 nodes per six-lock candidate. Two discovery rules test how the earlier decisions can be shared.

| Discovery rule | Legal sampled worlds | Worlds already won by baseline policy | Six-lock calls | ≥12 certificates | New grouped policies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fix three moves, require one fourth move to work for multiple last reveals | 75 | 39 | 419 | 16 | 0 |
| One first move, adapt later choices after each actual reveal | 125 | 78 | 2,063 | 48 | 2 |

The second rule groups certified paths by their exact keys and public reveal history. It keeps one move at each shared observation and chooses a candidate that covers at least two worlds missed by the baseline policy. Three discovery roots met that requirement. One policy’s edges were already present. The other two contributed six new boards and nine new effects, all at locks five through eight. The first four placements were already available in closed2649. Independent rules and production replay checked all six full discovery paths and every novel typed edge. The bounded adaptive discovery took 2.53 seconds median per root.

For seed 915569661 at lock 161, fixing the discovered first keys `[2,10]` improved coverage from 43 to 45 worlds out of 210. The incumbent first action still covered 83. For seed 1961993348 at lock 31, the alternate first action still covered 33 out of 120, compared with 47 for the incumbent. Two local repairs can therefore coexist causally while leaving the best root policy unchanged.

Freeze the graft before evaluation. Exact graph queries separately maximize any PC and the 12-credit target. The fixed-first check keeps the baseline physical opening and re-solves after each reveal. There is also factual key replay on the seeded continuation. The second holdout sample uses up to four additional hash-ranked seams per seed, excluding all roots from the first comparison.

| Cohort | Roots | Compatible worlds | Any PC old / new | ≥12 old / new | Factual ≥12 PCs old / new |
| --- | ---: | ---: | ---: | ---: | ---: |
| Discovery | 8 | 1,212 | 924 / 924 | 662 / 662 | 4 / 4 |
| Independent first sample | 16 | 4,530 | 2,902 / 2,902 | 2,146 / 2,146 | 7 / 7 |
| Additional frozen-graft sample | 55 | 13,302 | 8,724 / 8,724 | 6,380 / 6,380 | 28 / 28 |

All target counts also match with the incumbent first action fixed. No physical first action changed. The two independent samples cover 71 positions across 16 held-out seeds. The exact comparison covers warm entries from empty with an occupied hold. It does not measure reset with empty hold or whole-game APP.

The measured gap argues for selecting additions by their possible increase in exact root coverage. In this run a new first-action family needed at least 40 or 14 more worlds to catch its incumbent before replacing it. A library that ranks by independent witness quality or shared geometry can spend search on an action that cannot overtake the existing policy. An exact incumbent-first improvement or a measurable reduction of the root-action coverage deficit gives a stronger screen for another generator.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
B=build/pc10-research
run_staged() {
  OUTPUT=$1
  shift
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 13 uv run --no-sync python "$P/retro_staged_prefix.py" \
    "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
    "$P/retro_retile_closed2649_01.json.gz" "$B/retro_bellman_native_v2.so" \
    "$B/column_pc_repair.so" "$D/public_finish_retile_closed2649_dev08.json" \
    "$OUTPUT" "$D/public_finish_retile_closed2649_rep08.json" \
    "$D/public_finish_retile_closed2649_long512_08.json" "$@"
}
run_staged /tmp/qtris-staged-fixed.json
run_staged /tmp/qtris-staged-adaptive.json \
  --adaptive-prefix --groups 5 --prefixes 24 --stage-audit
run_staged /tmp/qtris-staged-transfer.json \
  --frozen-graft "$P/retro_staged_prefix_adaptive_closed2649_01.json" \
  --holdout-per-seed 5
```

The finite discovery search can vary with the child deadline. The frozen evaluation reuses the saved typed edges exactly and hashes all graph, binary and trace inputs.

[Fixed discovery](retro_staged_prefix_closed2649_01.json), [adaptive discovery and first evaluation](retro_staged_prefix_adaptive_closed2649_01.json), [frozen transfer](retro_staged_prefix_transfer_closed2649_01.json), [runner](retro_staged_prefix.py).
