# Public FIFO packet search at 15% pressure

The two controllers use closed 2,649, the original reset table, identical exogenous pressure draws, the same checkpoint and native libraries, one search world, 256 simulations and 16 leaves. The pressure law sends a uniform one-to-four-row packet on 15% of locks. The experimental tail samples hidden hole columns for the known FIFO packet lengths. Its exact public root admission still applies before publishing a key. The cap is 192 locks, the fallback budget is 88 ms, and the hard deadline is 100 ms.

| Arm | Survivors | Played locks | Realized attack | Payable bank | APP per played lock | Credit per scheduled lock | PCs | B2B breaks | Max key ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev08 reference | 2 / 8 | 915 | 663 | 104 | 0.83825 | 0.49935 | 1 | 6 | 83.71 |
| Dev08 packet search | 4 / 8 | 1,322 | 1,315 | 163 | 1.11800 | 0.96224 | 2 | 4 | 83.94 |

The dev08 gain is +0.46289 credit per scheduled lock, with exact paired seed bootstrap 95% interval [+0.22135, +0.72201]. All eight seeds gained total credit. A death forfeits the payable bank, and the scheduled rate divides by the full horizon for all eight seeds. Independent pressure replay verified all 2,237 locks, FIFO cancellation and pushes, and no deadline misses. Of 230 packet-bearing decisions, 222 completed simulations. Search selected 219 keys and the prior supplied three keys after positive simulation work. These 222 played keys caused no immediate deaths or B2B breaks.

All eight first physical differences occurred at a pending-packet decision. The first divergence locks in original seed order were 5, 11, 2, 5, 4, 2, 7 and 3. Each changed from the ordinary `inactive` or `keep` fallback to `anytime_mcts`. Across all no-pending locks, key p95 was 82.66 ms in the reference and 82.77 ms in the treatment. On the 30 no-pending decisions before the first physical difference, the p95 was 11.73 and 12.31 ms respectively.

Seed 1193463149 completed 192 locks at 1.27604 APP with B2B preserved. It earned the verified pressure gallery replay `src/qtris/demo/best_replays/4beb35b8a6f240b5c27155bf.json.gz`. Seed 1928213415 completed at 1.24479 APP with B2B preserved. Two other treatment games reached the cap. The paired receipt is `docs/diagnostics/2026-11-29-total-app/public_finish_retile_closed2649_pressure15_packets_dev08_paired_verified.json`.

### Replication and pooled pressure results

| Arm | Survivors | Played locks | Realized attack | Payable bank | APP per played lock | Credit per scheduled lock | PCs | B2B breaks | Max key ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rep08 reference | 1 / 8 | 846 | 643 | 53 | 0.82270 | 0.45313 | 6 | 10 | 84.19 |
| Rep08 packet search | 7 / 8 | 1,495 | 1,402 | 328 | 1.15719 | 1.12630 | 5 | 3 | 84.39 |
| Pooled reference | 3 / 16 | 1,761 | 1,306 | 157 | 0.83078 | 0.47624 | 7 | 16 | 84.19 |
| Pooled packet search | 11 / 16 | 2,817 | 2,717 | 491 | 1.13880 | 1.04427 | 7 | 7 | 84.39 |

The replication gain is +0.67318 credit per scheduled lock [+0.39453, +0.96354]. The pooled gain is +0.56803 [+0.37565, +0.76986], and all 16 seeds gained credit. Both replication arms use the same controller revision with the opt-in flag switched off and on. Independent replay verified all 4,578 pressure keys. There were zero deadline misses. All 16 first physical differences occurred with an outstanding packet. The 467 positive-simulation packet decisions selected 464 keys from search and three from the prior. Four searched decisions carried two packets. These 467 keys caused no immediate deaths or B2B breaks.

Pooled p95 key timing across all decisions was 82.60 and 82.70 ms. With no pending garbage it was 82.68 and 82.70 ms. On the 119 no-pending decisions in matched prefixes it was 78.68 and 80.51 ms. The perfect-clear count stayed at seven, and full book PC10 completions stayed at five. The 7 PCs in the treatment generated 43 attack, or 1.6% of total generated attack.

The best pressure replay is `src/qtris/demo/best_replays/4739f539fb6b1612709960e5.json.gz`. Seed 949150041 generated 201 attack and ended with 56 payable credit in 192 locks, for 1.33854 APP with no PCs or B2B breaks.

Build the checkout's native TetrisEnv extensions before rerunning the key audit. Run `uv run python setup.py build_ext --inplace` from `tetrisenv/`, then return to the repository root.

```sh
D=docs/diagnostics/2026-11-29-total-app
CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python "$D/pc_patterns/public_pressure_pending_search_audit.py" \
  "$D/public_finish_retile_closed2649_pressure15_certain_dev08.json" \
  "$D/public_finish_retile_closed2649_pressure15_packets_dev08.json" \
  build/pressure-paired-recheck.json \
  --also "$D/public_finish_retile_closed2649_pressure15_certain_rep08.json" \
  "$D/public_finish_retile_closed2649_pressure15_packets_rep08.json"
```

Compare the result with `public_finish_retile_closed2649_pressure15_packets_pooled16_verified.json` in the diagnostic directory. The additional matched-exposure reports give PC counts over identical placement intervals. `pc_attack_share_closed2649_pressure_pooled16.json` gives the independent attack and scoring attribution.
