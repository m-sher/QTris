# Public perfect-clear bursts from recorded four-lock setups

The compiler starts from actual four-lock setups on 24 development
games, then builds the remainder with every tetromino available to
the geometry search. The player must still supply each chosen piece
from the active piece and existing hold. All six remaining raw pieces
are visible at lock four. The evaluation uses 16 disjoint 512-lock
confirmation seeds, with selected and paired-fit played states.

The development logs contain 241 bottom-four-row setups with 16 cells
and no clear in their first four locks. Ranking their 197 mirror
classes gives 39 occurrences to the first ten classes. The full
catalog has 393 oriented origin boards, of which 389 can reach a
scored suffix. The compiler keeps the original and mirrored typed
four-piece setups within the development split.

For each origin it finds every terminal-burst start at depth six,
seven or eight containing that origin and checks an exact tetromino
cover of the gap. Every possible intermediate remainder of a tiling
is eligible for native rollout. The generator keeps every distinct
physically reachable no-clear effect leading to a verified scored
suffix and retains the shortest keys for identical effects. It
carries line count and mature unscaled attack on scored edges.
This is complete within the given origin boards, terminal atlas,
bottom-four-row restriction and native enumerator. The later public
query applies the bag, hold, combo and payable-bank rules.

| Catalog | Origin boards | No-clear suffix edges | Scored suffix edges | Build time | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ten most frequent mirror classes | 20 | 27,882 | 4,013 | 11.25 s | 378 MiB |
| All development mirror classes | 393 | 190,712 | 12,841 | 85.97 s | 498 MiB |

The fixed comparison book contains closed2649, the lock-nine T-spin
atlas and the earlier disjoint burst overlay. All 20 pilot boards
already exist at depth four. In the full catalog, 25 boards are
absent from that baseline. The extension admits 1,154 hold-expanded
prefix edges leading to those boards from the registered development
setups. The graph grows from 169,273 to 218,965 nodes.

An independent scalar audit replayed all 208,695 full-catalog
actions and checked forward and backward graph connectivity. Every
action can accommodate a leading hold key in the 15-key limit.
For each scored effect class the QTris core tested selected active
and occupied-hold keys under three bank and combo settings, totaling
600 trials. It also checked 931 keys reaching chosen origins on
real development tapes.

On the first eligible empty seam per game, the ten-class pilot
increased mean public 13-credit success probability by 2.26
percentage points in selected and 2.34 in paired-fit. Successful
continuations changed from 4 to 5 and 7 to 8. At target 14 the
probability gains were 1.88 and 1.93 points, while actual
successes stayed at 4 and 5.

## Full public comparison

The planner chooses a first move from the public six pieces and bag
remainder. Each following decision observes one new piece. The
forecast averages each seam's fraction of viable lawful tails. The
continuation count uses the actual recorded draw sequence and
replays every chosen key from the real game prefix.

| Target and scope | Arm | Seams | Mean public success | Actual successful continuations |
| --- | --- | ---: | ---: | ---: |
| 13, every natural empty seam | Selected | 282 | 45.58% → 48.03% | 132 → 145 |
| 13, every natural empty seam | Paired-fit | 315 | 47.26% → 49.66% | 153 → 167 |
| 14, first eligible seam per game | Selected | 16 | 29.93% → 32.45% | 4 → 4 |
| 14, first eligible seam per game | Paired-fit | 16 | 30.22% → 32.67% | 5 → 5 |

At target 13, the selected arm gains 16 actual successful routes
and loses three. The paired-fit arm gains 20 and loses six. All
629 queries resolved. Of the 597 target-13 queries, 177 exceeded
82 ms and 154 exceeded 100 ms. Their slowest root took 454 ms.
The full offline run took 3m 24s and peaked at 3.06 GiB. The
previous graph logged 158 target-13 queries over 82 ms in its
separate run. These are offline lookups with larger search limits
than the live controller.

The six-lock comparison starts at factual depth four, using the
exact public hand. There are 98 selected and 107 paired-fit
observations matching a registered origin. Across those 205
observations the number with any finish rises from 145 to 148,
with 13-credit finishes from 77 to 80 and with 14-credit finishes
from 34 to 38. Eleven retained tails increase the theoretical
payout. None both beats the recorded payout and rejoins the
recorded handoff with the same board, hold and combo. The larger
gain from the empty seam comes with permission to choose a
different setup in its first four locks.

A separate receipt check reconstructed the public tail denominator
and independently scored all 4,191 continuation keys and the 66
improved depth-four keys. Its 32 sampled core paths checked 5,744
keys including original prefixes. No live controller change or
training evaluation was made.
[Top-ten catalog](burst_depth4_catalog10_01.json.gz) · [Top-ten outcomes](burst_depth4_public10_01.json) ·
[Full catalog](burst_depth4_catalog197_01.json.gz) · [Catalog verification](burst_depth4_verified197_01.json) ·
[Full public outcomes](burst_depth4_public197_01.json)

## Reproduction

Use a fresh output in the Linux build area for each command.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
uv run --no-sync python "$P/burst_depth4_catalog.py" "$P/terminal_clear_bursts01.json.gz" "$B/burst_depth4_full.json.gz" "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json --limit 197
uv run --no-sync python "$P/verify_burst_depth4.py" "$B/burst_depth4_full.json.gz" "$P/terminal_clear_bursts01.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/burst_depth4_verified.json"
uv run --no-sync python "$P/burst_depth4_public.py" "$B/burst_depth4_full.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/burst_depth4_public.json" --all
```
