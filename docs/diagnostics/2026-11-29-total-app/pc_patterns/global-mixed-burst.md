# All legal high-credit mixed clear setups in the four-row family

The inventory census identified 260 disjoint board masks with a compatible
sixteen-credit terminal burst containing a double. This study begins with
an empty board and explores all no-clear build orders for the 6,374 typed
board/word/inventory options in that catalog. Native QTris movement can
build 3,860 options on 222 different boards. Every one of the resulting
179,504 active-piece edges passed independent scalar replay. Each node keeps
the physical depth and board, so public play can combine legal edges from
different routes. The geometry generator uses no discovery or confirmation
seeds.

Adding these edges to the original and lock-nine graphs gave 188,606 nodes.
On the 282 selected and 315 credit-fit mature empty entries, the exact
probability of returning empty at 13 credits rose from 43.96% to 45.16%
and from 45.73% to 46.69%. On the recorded reveals, public replanning
completed 125 and 142 such routes, versus 128 and 143. The one capped
credit-fit root resolved with the larger node budget.

At a target of 16 credits on the first entry per game, public success
probability rose from 11.16% to 13.17% on selected and from 10.23% to
13.16% on credit-fit. The higher-credit graph reached three actual
16-credit returns in each group of 16, versus two and one. No 18-credit
route completed on those actual reveals. Timed live trials remain separate
from these geometry and offline reachability results.
[Geometry](global_burst_prefix01.json.gz) · [All public entries](global_burst_public02.json) · [Higher targets](global_burst_value01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
uv run --no-sync python "$P/global_burst_prefix.py" "$P/terminal_burst_covers_non_singles16_01.json.gz" "$B/mixed_graph.json.gz"
uv run --no-sync python "$P/tsd_discovery_public.py" "$P/terminal_tsd_pc2_prefix_atlas01.json.gz" "$B/mixed_graph.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/mixed_public.json"
uv run --no-sync python "$P/tsd_discovery_public.py" "$P/terminal_tsd_pc2_prefix_atlas01.json.gz" "$B/mixed_graph.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/mixed_resolved.json" --retry "$B/mixed_public.json"
uv run --no-sync python "$P/burst_public_value.py" "$P/terminal_tsd_pc2_prefix_atlas01.json.gz" "$B/mixed_graph.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/mixed_targets.json"
```
