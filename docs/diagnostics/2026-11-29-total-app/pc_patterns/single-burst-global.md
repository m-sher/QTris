# Four consecutive singles ending in a perfect clear

The complete bottom-four-row graph for this family contains 8,698
physical scoring starts reachable from empty in six no-clear locks.
It retains 874,899 setup effects and 12,563 difficult single-clear
effects. The four clears include the final single-line PC. A mature
bank earns at least 16 total credits on any complete route within
the graph, even when the first three singles are all minis.

The upstream statically legal set contains 28,922 start boards.
The census reproduces that set from the terminal atlas, native
exact covers, and lawful occupied-hold piece inventories. Of those
boards, 22,500 have every occupied component connected to the floor.
That is necessary for a sequence of no-clear drops from empty.
Each new resting piece touches the floor or material below it.
Removing a footprint backward keeps a predecessor only when it
is grounded and has an exact tetromino cover. The forward pass
then certifies physical movement and ignores piece inventory.
The public planner applies the bag and hold constraints.

| Setup depth | Grounded cover candidates | Physically useful boards |
| ---: | ---: | ---: |
| 0 | 1 | 1 |
| 1 | 156 | 152 |
| 2 | 10,039 | 6,540 |
| 3 | 143,220 | 52,706 |
| 4 | 357,545 | 95,664 |
| 5 | 208,107 | 53,028 |
| 6 | 22,500 | 8,698 |

The physical pass prefilters each board/piece pair for a matching
footprint in the next region. It enumerates every remaining pair
with the standard pathfinder from the actual spawn, retaining the
shortest key sequence per physical effect. A reverse trim removes
edges that cannot reach a complete burst. Four rounds of scored
arcs then come from the original terminal atlas. The complete
graph is scoped to this atlas, the bottom-four-row band and the
native key space.

The census took eight seconds and 484 MiB. The physical pass took
43 seconds at 388 MiB and wrote a 5.7 MiB numeric archive. All
887,462 stored effects pass structural and connectivity checks.
A comparison against the standard rollout matched all 10,730
effects of 3,367 sampled board/piece pairs. The QTris core checked
1,756 active and occupied-hold trials on 439 sampled effects,
including counter and attack checks for the scoring arcs.
[Grounded regions](single_burst_regions01.json.gz) · [Physical graph](single_burst_full01.npz) ·
[Verification](single_burst_verified01.json)

## Reproduction

The two diagnostic C libraries use the checkout's existing native
movement build. Use fresh output paths in the Linux build directory.

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
B=build/pc10-research
cc -O3 -shared -fPIC "$P/terminal_burst_covers.c" -o "$B/terminal_burst_covers.so"
cc -O3 -shared -fPIC "$P/single_burst_regions.c" -o "$B/single_burst_regions.so"
cc -O3 -shared -fPIC -I tetrisenv/TetrisEnv "$P/single_burst_expand.c" -o "$B/single_burst_expand.so"
uv run --no-sync python "$P/single_burst_regions.py" "$P/terminal_clear_bursts01.json.gz" "$B/terminal_burst_covers.so" "$B/single_burst_regions.so" "$B/single_regions.json.gz"
uv run --no-sync python "$P/single_burst_expand.py" "$B/single_regions.json.gz" "$P/terminal_clear_bursts01.json.gz" "$B/single_burst_expand.so" tetrisenv/TetrisEnv/b2b_search*.so "$B/single_graph.npz"
uv run --no-sync python "$P/verify_single_burst.py" "$B/single_regions.json.gz" "$B/single_graph.npz" "$B/single_verified.json"
```
