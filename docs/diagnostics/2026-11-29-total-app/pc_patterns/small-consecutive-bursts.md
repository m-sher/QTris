# Exactly 12 credits from a consecutive-clear ten-lock return

Two difficult single clears and a perfect-clear double can earn exactly 12
credits after seven builds. At a mature bank the singles generate one
attack each unless they are full T-spins, which generate three. The third
consecutive clear sends seven from its combo-scaled perfect-clear base of
six. Each clear increments payable bank by one. An exact-12 route therefore
earns nine attack and three bank credits. One full single raises the total
to 14, and two raise it to 16.

| Clear sizes | Possible total credits from the scoring rule |
| --- | --- |
| 1+1+1+1 | 16, 18, 20, 22 |
| 1+1+2 | 12, 14, 16 |
| 1+2+1 or 2+1+1 | 13, 15, 16, 18 |
| 2+2 | 10, 13 |
| 3+1 | 11, 15 |
| 1+3 | 9, 11 |
| 4 | 7 |

These arithmetic values assume difficult clears from a reset combo and a
mature bank. The table allows spin classes and orders whose geometry or
seven-bag inventory may be infeasible. Only 1+1+2 can contribute a newly
compiled exact-12 consecutive-clear family. The other sequences that can
meet 12 were already among the existing higher-credit terminal searches.
[Terminal atlas](terminal-clear-bursts.md) · [Static covers](terminal-burst-covers.md)

## Physically shared seven-build paths

The reverse native atlas contains 180,404 distinct oriented 1+1+2 startup
boards. Exactly 45,160 have typed geometric covers and 38,414 match some
legal seven-bag phase and occupied hold. Within the latter set, the highest
compatible value is exactly 12 on 36,842 boards, 14 on 1,566 and 16 on six.
The typed-cover check independently agreed with a direct Python construction
on 24 masks. The counts still grant hindsight over order and reserve when
finding compatible bare tilings.

The new compiler attaches these suffixes to the 6,220 qualifying depth-seven
boards already in the wildcard graph. It finds 1,599 additional depth-seven
boards reachable in one legal no-clear placement from a depth-six wildcard
board, through 2,117 native setup edges. Every one of the 13,548 active-only
placement and scoring records passed independent scalar key replay before
packing. Hold variants respect the live 15-key limit. The merge adds 8,418
distinct typed graph edges and expands 218,965 nodes to 220,791. All 5,040
opening-table results survived remapping with the same keys and effects.
The compiler uses only the frozen geometry and wildcard assets. It does not
generate paths from the held-out seeds. [Compiled overlay](small_burst_overlay01.json.gz)

## Public outcomes on 32 disjoint observations

The two archived zero-garbage cohorts each contribute eight games of the
selected checkpoint. Each game supplies its first mature empty entry and
its first one at or after lock 257. The pilot alternates arm order within
each group. Both arms use production anytime search, the 12-credit warm
target, an 82 ms planner budget, 750,000 nodes and exact physical admission.
Continuations replan from public draws and stop after ten locks or at a
book handoff. Each chosen path was replayed in the actual game core.

| Measure | Wildcard | Add 1+1+2 starts and finishes |
| --- | ---: | ---: |
| First recommendations admitted within 100 ms | 32/32 | 32/32 |
| Partial first queries | 7 | 7 |
| Median collect, plan and serialization | 53.28 ms | 50.23 ms |
| Maximum collect, plan and serialization | 78.81 ms | 78.94 ms |
| Exact mean root probability of at least 12 | 63.136% | 63.154% |
| Timed first-edge probability of at least 12 | 61.905% | 62.102% |
| Empty returns on the recorded continuations | 21 | 21 |
| Recorded returns at least 12 / 13 / 14 | 19 / 14 / 7 | 19 / 14 / 7 |
| Credits earned up to return or handoff | 291 | 291 |

The exact search added a single winning future out of 180 at seed 482121706,
lock 261. The only timed target-probability increase occurred at another
root with a partial search. None of the played book routes used an added
physical edge. The measured timings vary between calls, and the sampled
outcomes offer no evidence of a return or credit gain from this overlay.
[Production anytime and exact root receipt](../small_burst_public32.json)

## Full-family hindsight on the same tapes

An offline exact search uses all ten actual raw pieces to test the full
physical 1+1+2 atlas, including starting geometry beyond the shared-prefix
overlay. It found 27 preserving returns, 16 at 12 credits and 11 at 14.
Eight witnesses occur where the bounded wildcard continuation earned less
than 12 or failed to return empty. When it also sees the complete tape, the
original wildcard graph can already complete at least 12 on seven of those
eight. Across the full cohort, the wildcard supports 28 tapes, the full
1+1+2 family supports 27 and their union supports 29. All 570 alternative
locks across the two hindsight searches passed real QTris replay.

The one new covered tape is seed 1355269698 at lock 321. The wildcard has
no perfect clear on that tape and the full family yields 12. At seed
1029339148, lock 276, the full family raises the best known-tape return
from 13 to 14. The principal measured gap on these tapes is between
already available wildcard routes and the choices made with public
previews. A wider graph could still improve the set of futures reachable
after one public choice. The shared-prefix expansion measured here added
little coverage of that kind. [Matched hindsight](small_burst_tapes32.json.gz)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research/small-burst
mkdir -p "$B"
cc -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared "$P/terminal_burst_covers.c" \
  -o "$B/terminal_burst_covers.so"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
taskset -c 9 uv run --no-sync python "$P/small_burst_overlay.py" \
  "$B/terminal_burst_covers.so" "$B/overlay.json.gz"
taskset -c 9 uv run --no-sync python "$D/small_burst_public.py" \
  "$B/public.json" --overlay "$B/overlay.json.gz"
taskset -c 9 uv run --no-sync python "$P/small_burst_tapes.py" "$B/tapes.json.gz"
```
