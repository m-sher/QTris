# Public one- and two-lock bridges in the nonempty placement graph

The search added 843 distinct one-lock edges and 134 two-lock paths to
the frozen plus fresh-selected graph. The expanded geometry graph's
exact T-rate-constrained maximum is **17/15 APP**, an improvement of
just 1/210 over the original 79/70. Matching hold and combo reduces
even the unpriced maximum to 72/65.
[Added routes](empirical_cycle_bridges01.json.gz),
[all-edge certificates](empirical_cycle_bridges01_proof.json.gz).

## Search and public evidence

The 11,264 frozen and fresh-selected source locks supply 9,794 mature,
preserving nonempty roots with occupied hold. Of these, 376 are the
first three ordinary fallback locks after a non-fallback decision.
Enumerate every one-lock native action at all roots. For two-lock
search, take up to two post-exit roots per seed with the greatest old
Bellman slack and one root on that seed's most frequently observed
board, hold and combo. Include seed 1160623388 at locks 185–196 around
the known scoring return. The combined two-lock sample is 107 roots.
[Source graph](empirical-scoring-cycles.md),
[old price certificate](empirical-t-rate.md).

A route remains nonempty on every lock and must reach an observed full
40-row board with its hold and combo, allowing horizontal reflection.
The occupied hold and first two raw pieces suffice to choose the keys.
Subsequent draws from the recorded tape only check the destination's
bag phase, remainder and visible queue. Full queue matches were
measured after the keys were found. In this zero-garbage cohort there
are no pending packets. Two-lock routes made of two archived edges
were excluded. Deduplication retains the strongest public match when
several occurrences represent the same source and destination,
credit, T use and duration.

| Retained distinct routes | One lock | Two locks |
| --- | ---: | ---: |
| All verified | 843 | 134 |
| Violates the old Bellman potential | 113 | 17 |
| Same bag phase | 225 | 58 |
| Same set of remaining bag pieces | 40 | 34 |
| Same remainder and full public queue | 0 | 28 |
| Within three locks of recorded handoff | 63 | 57 |
| Stock-adjusted local gain near handoff | 2 | 2 |

Independent scalar and QTris replay checked every retained route, 1,111
added locks. The four local improvements gave up a factual two-credit
clear and retained ten more cells, worth one net credit after valuing
stock at 0.3 per cell. Each used a different root. None also matched
the exact public endpoint. All 28 exact endpoint matches had adjusted
local difference at most zero. The local comparison ends with the
rejoin keys and charges the difference in terminal material.

## Sustained score in the expanded graph

Two-lock additions use a private intermediate node so a walk must take
both steps and pay for both locks. The old 1/7 long-run T constraint
and price of three are applied without changing the original edges.
A direct check verifies the potential on every expanded edge, with an
attaining witness for each priced mean. A topological order proves
acyclic variants. Each narrower filter constrains the new bridges;
original edges still grant the source graph's relaxed joins.

| Graph and allowed added paths | Unpriced maximum | T-rate upper at price 3 |
| --- | ---: | ---: |
| Geometry, all | 6/5 | 122/105 |
| Geometry, hold and combo, all | 72/65 | 719/665 |
| Geometry, hold and combo, same bag phase | 101/95 | 719/665 |
| Geometry, hold and combo, same exact remainder | Acyclic | Acyclic |
| Geometry, hold and combo, same full public endpoint | Acyclic | Acyclic |

Repricing T at 7/3 gives a tight bound for geometry. For credit `c`
and placed-T count `t`, the saved potential bounds the scaled reward
`3c − 7t` at 12/5 per lock. Restoring the T supply at 1/7 gives
`(12/5)/3 + (7/3)/7 = 17/15`. The two supporting cycles share a
component. Nine traversals of the old 20-lock, 23-credit, three-T
cycle and one traversal of the 30-lock, 31-credit, three-T cycle
yield 238 credits and 30 Ts in 210 locks as connection costs vanish.
The proof uses only new one-lock edges, including its connectors.
The sampled two-lock additions therefore leave the exact relaxed
maximum unchanged.

The 30-lock cycle uses five new bridges, each earning zero immediate
credit. All five shortcut endpoints match hold and combo in their
paired occurrence, and zero have a full public queue match. The best
priced hold-and-combo cycle uses one new one-lock bridge, from seed
684084007 at lock 366, with zero immediate payout and equal bag phase.
Its 95 locks earn 101 raw credits and place 13 Ts. These are graph
cycles under relaxed order. The bound studies the recorded repertoire
with these added routes and leaves longer routes and unobserved
destination boards open.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 \
  uv run --no-sync python "$P/empirical_cycle_bridges.py" \
    "$P/empirical_cycle_bridges01.json.gz" --verify
```

Run without `--verify` and with a fresh output path to regenerate both
receipts. [Runner](empirical_cycle_bridges.py).
