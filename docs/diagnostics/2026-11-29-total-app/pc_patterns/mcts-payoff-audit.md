# Native MCTS score and root T-spin reachability

Native search matched the scalar score ledger and the game core on 11,521 archived locks and 2,037 additional locks in sampled lawful worlds. The score audit found one action-space omission. The legacy root enumerator drops eligible T-spin clears when it first reaches their landing pose without the scoring rotation. The experimental root supplement restores those placements without changing existing slots.

## Score and survival

The archived sample covers the closed2649 development, replication and 512-lock panels, the surplus panel with a zero-garbage death, and both pending-packet pressure panels. Replay checks the actual keys, footprint, score, B2B, combo, hold, visible queue and future draw order. It includes 357 PCs, 176 generated combo-uplift lines on 157 locks, seven B2B breaks, six deaths and 479 roots with queued garbage. The pressure comparison passes the native simulator the pending packets already present and compares the transition before adding the next external arrival. The independent core subsequently applies the archived arrival.

For the additional 128 worlds, infer the seven-bag remainder from the actual public reveals, shuffle it and seed the next bag independently. The original keys remain legal while the six original pieces are still in use. After that prefix, a scalar enumerator supplies ordinary legal keys on the new sequence. The simulator agreed with game-core score and survival on all 768 locks using the six known pieces and all 1,269 locks using sampled pieces. Native lazy bag generation and the core's eager refill can retain different internal representations at the boundary. Their future draw order matched.

The probe forces 128 archived multi-lock paths through the real native tree's descent and backup. It compares every reward to generated attack plus the change in payable B2B, including a zero ending bank on death. Using gamma 1 and zero leaf value, the rewards telescope to the exact ledger. With the deployed gamma .97 and a fixed nonzero leaf, every historical mean, continuation value and visit counter matched the independently calculated discounted return. The starting critic value does not add a root reward. Cashing a bank earns the generated surge and removes the same bank credit on that lock. A later death has a discounted effect under gamma .97. These checks exercise the payoff formula and definite death flags, while the learned value and hazard predictions remain separate estimates.

## Missing scoring placements

Compare the capped legacy root candidates, its uncapped candidates and the provenance-aware physical enumerator on 4,147 mature nonempty MCTS roots. All 570 missing bank-building classes were absent even with the legacy 64-per-branch limit removed. All were recovered by the experimental supplement. Each uses a T-spin. Eight roots lacked an equally good native move clearing the same number of rows. In each case the missing move was a T-mini single worth one generated attack and one bank increment. Seven lacked any native B2B-building clear. Five of the eight are consecutive observations from one seed and can spend the same held T, so they are overlapping opportunities.

| Panel | Mature roots | Roots with omitted score class | Roots with higher same-row score | Candidates restored |
| --- | ---: | ---: | ---: | ---: |
| Closed2649 development | 763 | 97 | 0 | 97 |
| Closed2649 replication | 847 | 106 | 0 | 106 |
| Closed2649 long | 2,537 | 367 | 8 | 367 |

The omitted moves retain a different sequence of taps, rotations and kick provenance to the same relative placement. Replaying all eight alternative key sequences from their natural prefixes verified the exact clear, hold, generated attack and bank growth. The fixed-stock opportunity is smaller than the direct raw score. The mini single consumes a row and can delay a higher-paying use of T. The newly admitted geometry is the reason to evaluate it in longer continuations.

Use `--complete-root-t-spins` in `public_mcts_closed_book.py` for an experimental live arm. The mode supplements only standard risk-gated root requests with known surviving T-spin clears. It leaves existing indices, capacity, child enumeration, risk tests, payoff and default play intact. Across the three CPU samples the largest p95 cost of the additional root query was 63 microseconds. The C regression covers the real held-T move at seed 470066858 lock 29, exact bank growth and stable legacy slots. Whole-game strength and the 100 ms end-to-end budget still need a matched live run.

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
B=build/pc10-research
gcc -O3 -std=c99 -fPIC -shared -fopenmp "$P/mcts_payoff_probe.c" \
  tetrisenv/TetrisEnv/pathfinder.c tetrisenv/TetrisEnv/hole_finder.c -lm -o "$B/mcts_payoff_probe.so"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  "$P/mcts_payoff_parity.py" "$B/mcts_payoff_probe.so" "$B/mcts_payoff_repeat.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  "$P/mcts_spin_coverage.py" "$B/mcts_payoff_probe.so" "$B/mcts_spin_repeat.json"
```

[Score and backup receipt](mcts_payoff_parity01.json) · [Root coverage and real-key witnesses](mcts_spin_coverage01.json).
