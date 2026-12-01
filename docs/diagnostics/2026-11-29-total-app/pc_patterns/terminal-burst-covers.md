# Static startup feasibility for the terminal-burst atlas

The complete terminal atlas has 626,378 distinct four-row startup
targets across six clearing patterns. Exactly 98,944 targets can be
covered by their six to eight tetrominoes. Of those, 75,732 have a
typed cover compatible with some lawful seven-bag phase, occupied
hold and ordered native burst. The same filters leave 29,182 boards
at 16 credits, with 260 in the three patterns that include a double.

Each cell gives native suffix targets / exact tiled targets /
bag-and-hold-compatible targets. Row totals count each board once
across all qualifying terminal words within the pattern. The union
also merges identical boards across patterns.

| Consecutive cleared rows | Startup pieces | All | At least 14 credits | At least 16 credits |
| --- | ---: | ---: | ---: | ---: |
| 1+1+1+1 | 6 | 418,860 / 44,190 / 28,922 | 418,860 / 44,190 / 28,922 | 418,860 / 44,190 / 28,922 |
| 1+1+2 | 7 | 180,404 / 45,160 / 38,414 | 8,559 / 1,756 / 1,572 | 59 / 6 / 6 |
| 1+2+1 | 7 | 18,949 / 6,356 / 5,378 | 1,230 / 316 / 306 | 790 / 158 / 154 |
| 2+1+1 | 7 | 9,158 / 2,988 / 2,708 | 304 / 106 / 106 | 304 / 106 / 106 |
| 2+2 | 8 | 2,946 / 1,186 / 1,174 | 0 / 0 / 0 | 0 / 0 / 0 |
| 3+1 | 8 | 12 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Union | 6–8 | 626,378 / 98,944 / 75,732 | 428,031 / 46,158 / 30,706 | 419,993 / 44,454 / 29,182 |

The native exact cover places a typed tetromino on the lowest
uncovered bit and explores every available footprint contained in the
remaining mask. It counts each unordered typed tiling once. Suffix
scoring uses the atlas's exact native piece, clear and spin, starting
from a bank of four and a reset combo. The board-word lookup keeps
the best reachable score for that ordered burst.

The supply test enumerates all initial residual bag masks. The startup
inventory includes the raw startup draws and the initial hold, less the
held piece at the start of the terminal word. The terminal search
consumes actual legal bag draws through the hold transitions. A board qualifies when
one of its exact-cover stock vectors occurs in this supply set. The
startup geometric cover leaves placement order and executable motion
unproved. The bag test also permits complete future draw knowledge.
It supplies an upper bound for the mature public opening problem.

The CPU audit matched native cover counts and typed stocks against
Python on 172 fixed masks. An independent bag-subset calculation
matched every distinct raw prefix multiset and residual mask at
lengths six, seven and eight. Exhaustive forward held-piece play
matched 19,208 independent terminal-word queries. The six pattern
scans took about 6.2 seconds on one core after loading the atlas.

The compact non-four-single export contains all 260 oriented boards,
288 board-pattern-word combinations and 6,374 associated typed stock
vectors in `IJLOSTZ` order. It carries one best terminal key sequence
per combination, including each after-mask and spin. All 864 keys
were replayed against the scalar movement rules. There are 130
reflection classes in this subset and 14,591 across the entire
16-credit set. Both orientations remain in the export so a graph can
test native movement and kicks in each direction. The older standalone
two-double family is the 2+2 row in the broader census.
[Receipt](terminal_burst_covers01.json) ·
[260-board export](terminal_burst_covers_non_singles16_01.json.gz) ·
[Source atlas](terminal-clear-bursts.md) · [Earlier two-double study](terminal-tsd-inventory.md)

## Reproduction

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
B=build/pc10-research
cc -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared "$P/terminal_burst_covers.c" \
  -o "$B/terminal_burst_covers.so"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 taskset -c 13 \
  uv run --no-sync python "$P/terminal_burst_covers.py" \
  "$P/terminal_clear_bursts01.json.gz" "$B/terminal_burst_covers.so" \
  "$P/terminal_burst_covers01.json" --export "$P/terminal_burst_covers_non_singles16_01.json.gz"
```
