# A floor pocket before the zero-garbage death on seed 426611062

The physical finisher's last perfect clear was at lock 105. A salvage
route left two adjacent gaps in each of the bottom two rows at lock 114.
By lock 132 the bottom row had two gaps, with three consecutive rows
above it missing only the leftmost cell. At decision 133 the held I
could clear an ordinary triple with `[1,6,4,10]`, paying 35 attack
from bank 32. That alternative replayed on the actual tape. The floor stayed in
place through the eventual death at lock 228. Its upper shaft grew
to 13 such rows. The held I was used during the episode. The player
finally spent bank 44 on a one-row clear at lock 222, survived the
next five locks and died on the seventh. The two other planners on
this seed survived to 512 without a break.
[Matched from-reset games](../live_terminal_finisher512_16.json.gz)

The scan identifies a specific floor with more than one empty cell,
one of which continues vertically through at least three nine-cell
rows immediately above it. All columns and their reflections count.
The independent key interpreter reconstructs each row removal, so a
replacement bottom row with an identical mask counts as a turnover.
The condition was absent from all 96 completed 512-lock traces in five
earlier cohorts, including paired controller arms on shared seeds.
Eight shallower pockets, with two consecutive nine-cell rows, all
cleared their floor after 1 to 21 locks. Independent recurrence in
earlier deaths and further complete panels is measured separately.
[Census](floor_well_census01.json.gz) · [Independent recurrence scan](floor-well-recurrence.md)

## Searching the visible pieces

A width-24 beam restricted to living, bank-preserving placements
attempted to clear the starting floor in up to six visible locks at
92 positions (decisions 115 through 206). It found no witness. The
beam prioritizes native board cost, the occupancy above missing floor
cells, the filled floor cells and generated attack. It can miss a
legal route. On eight positive controls with a factual floor removal
within six locks, it recovered six. Every recovered key sequence was
checked against scalar movement and the environment, including the
identity of the removed bottom row. The native descriptor and scalar
floor-contact calculations agreed on all 382 enumerated control moves.
[Death trace queries](floor_well_repair01.json) · [Positive controls](floor_well_controls01.json)

The existing greedy public fallback exhausted its living preserving
choices at all ten restored starts on the actual remaining piece
stream. Its earliest start was lock 115, and it made 42 more placements
there. The latest was lock 222 and it made two. These are policy stops,
with no earned terminal-bank claim. Each actual key sequence replayed
from the original reset prefix. [Greedy continuation](floor_well_follow01.json.gz)

## Matched first moves

The avoidance treatment applies when the recorded first move creates
a three-deep floor pocket and there is a living replacement with the
same attack, bank, combo, lines and hold, equal or lower final height
and hole count, and a shallower pocket. The spending treatment starts
at a pocket at least four deep and a stack at least twelve high. When
an I is available, it selects a bank-breaking clear of at least three
rows which changes the floor mask and adds at most two enclosed
cells. Both use native board cost followed by keys to choose among
eligible alternatives. These comparisons sample factual opportunities
and cannot estimate the frequency or benefit of live deployment.

Three avoidance and five spending comparisons came from four seeds.
Identical first states across archives were deduplicated. Each compared
the factual and alternative first keys on the same real future. The
following greedy policy prioritized living moves and then preserving
moves. Its score combined board cost, attack and combo, and it could
spend again when the only living choices spent. All sixteen branches
died by H96. Avoidance changed remaining survival by −2, 0 and −3
placements. Earlier cashing bought 14, 19, 41, 33 and 22 placements
on those futures. An independent replay checked all 724 continuation
keys and their hold and score changes. Death forfeited the ending bank
in every branch.
[Independent key playback and ledgers](floor_well_pairs01.json.gz)

The from-prefix attention-MCTS comparison freezes these eight pairs
and follows the guarded wildcard197 planner through absolute lock 512
or the first death or 100 ms stop. Selecting these starts from known
exposures makes it an intervention test. A controller promoted for
zero-pressure gameplay also needs survival and intact B2B on fresh
games from an empty board. [Matched attention plan](../floor_well_live_forks512_plan01.json)

## Recreating the discovery input

The small discovery file is a lossless extraction from the full
confirmation report. Run this from the repository root into an empty
Linux build directory before running the CPU scripts.

```python
import gzip
import json
from pathlib import Path

directory = Path("docs/diagnostics/2026-11-29-total-app")
source = directory / "live_terminal_finisher512_16.json.gz"
report = json.loads(gzip.decompress(source.read_bytes()))
games = {
    arm: [game for game in report[arm] if game["seed"] == 426611062]
    for arm in ("archived", "guarded", "physical")
}
with Path("build/pc10-research/terminal-index-audit/well_discovery_seed.json.gz").open("xb") as f:
    f.write(gzip.compress(json.dumps(games, separators=(",", ":")).encode(), mtime=0))
```
