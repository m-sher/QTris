# Earlier and ninth-lock T-spin doubles in the live book

The expanded book combines the ninth-lock full T-spin double and two-line
perfect-clear atlas with executable plans for doubles at locks six through eight.
The new plans enter through the standard closed2649 transform step before the
controller packs the graph and remaps the reset opening table. Both trial arms
use the selected `survival_sold_pc18_distill_01` checkpoint, a 12-credit warm
target, a 750,000-node cap, an 82 ms planner budget, and the same 100 ms
decision deadline and fallback. The plan alternates arm order across eight
hash-derived reset seeds with zero garbage and a 512-lock cap. The seeds
are disjoint from the 96 archived evaluation and discovery seeds checked
during registration. [Frozen plan](live_tsd_union512_08_plan.json)

The preflight checked all 5,040 canonical openings against the original
packed graph. The union preserves all 891,826 original edges and their keys.
It expands 98,787 nodes to 166,526. After resolving overlapping edges,
687,816 new edges came from the ninth-lock atlas and 11,056 came from the
earlier-lock overlay. The score check independently agrees with QTris scoring
at seven incoming bank levels. At a mature bank, the two clears yield 11
realized attack and two payable bank credits. At lower banks the gain depends
on whether the two clears cross the payable threshold.

On the same 16 archived mature entries as the exact-or-abstain timing pilot,
the production anytime planner admitted a physically replayed first move on
all 16 entries in both arms. The expanded action's exact probability of
meeting the 12-credit target rose on eight and tied on eight. The mean rose
from 51.73% to 53.11%. The original returned two partial roots and the union
returned four. Every returned action had an exact score within its graph.
Median collect, plan and serialization time increased from 40.22 to 55.92 ms,
with maxima of 78.65 and 80.06 ms. These entries followed the opening and
none qualified for a prefetched action. The pilot receipt predates added
live-result verification fields in the wrapper. [Anytime pilot](live_tsd_union_anytime16.json)

## Fresh games

| Arm | Completed games | Realized attack | Payable terminal bank | Total APP |
| --- | ---: | ---: | ---: | ---: |
| Closed2649 | 8/8 | 3,303 | 1,077 | 1.06934 |
| Closed2649 plus both atlases | 8/8 | 3,342 | 1,074 | 1.07813 |

Across all 8,192 locks, independent scalar and QTris replay reproduced the
key effects, held pieces, boards, terminal banks and survival. Both arms had
zero deaths, bank breaks, censors and 100 ms deadline misses. The union earned
36 additional credits (39 realized minus three payable terminal credits).
Six of eight seeds improved. The paired APP change was +0.00879 with a
95% seed bootstrap interval of [−0.00732, +0.02173]. This panel leaves both
the sustained improvement and its survival effect uncertain.

| Measure | Closed2649 | Union |
| --- | ---: | ---: |
| Book starts | 139 | 154 |
| Completed routes with original graph edges | 91 | 92 |
| Completed routes with added graph edges | 0 | 13 |
| Warm completed routes, all kinds | 80 | 94 |
| Total perfect clears | 134 | 148 |
| Mature first book queries with a partial answer | 10/125 | 25/138 |
| Median mature first book query | 23.87 ms | 30.36 ms |
| End-to-end decision time, 95th percentile | 82.64 ms | 82.59 ms |
| End-to-end decision time, maximum | 96.83 ms | 94.42 ms |

The union played 50 added edges on seven seeds, comprising 49 distinct
depth, board, placement-type and clear-effect transitions. All 50 belonged
solely to the ninth-lock atlas. Eleven of the 13 completed new routes were
warm. Every completed physical sequence was distinct within its arm. The
same controller can also change its choice among existing edges when the
expanded graph changes the downstream forecast. All seven games with an
added edge diverged physically before using their first added edge. The
remaining game diverged and used only original edges. Six first divergences
occurred on book decisions and two on timed MCTS. Those paths limit direct
attribution of the episode gain to the added edges or their clearing attack.

The checkpoint and default graph selection remained unchanged. The diagnostic
runner uses `--prepare` to check and freeze a plan, `--pilot` for the CPU
anytime comparison, and `--live OUTPUT` for the GPU panel. Each takes the plan
path as its positional argument, with `--pilot` using that path for its output.
To verify the stored panel, decompress the trace and pass it to `--verify RAW
OUTPUT` with the frozen plan. `summarize_tsd_union.py RAW VERIFIED OUTPUT`
accepts the compressed trace and adds independent terminal, timing and
graph-edge checks. The raw trace SHA-256 is
`2b69076b1614bb3243cace2bb46f794a85ace365f9a47c88cffb0636379aebad`.

[Runner](live_tsd_union.py) · [Full trace](live_tsd_union512_08.json.gz) ·
[Independent replay](live_tsd_union512_08_verified.json) ·
[Timing and route breakdown](live_tsd_union512_08_summary.json)
