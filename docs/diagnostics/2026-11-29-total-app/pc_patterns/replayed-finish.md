# Reusing recorded placements on new public piece orders

Among 8,098 mature, occupied-board ordinary MCTS fallback decisions in
32 independent games, the recorded placement library supplied zero
short, preserving perfect clears that earned three credits per row
spent. The check allowed either hold decision, updated scoring for the
actual combo, and tried the full native first move space in the extended
search. The same search recovered 1,154 qualifying routes at decisions
already handled by the controller's other planners. All 1,154 factual
continuations also reached empty at the same lock.

## Placement library and eligibility

The three frozen closed2649 panels contribute 6,657 mature transitions
verified against scalar movement, scoring and the game core. Their 11,556
distinct recorded or reflected actions are indexed by exact board and
the piece actually placed. Each mirror was checked through native
enumeration. Applying an action only requires the needed piece to be
active or held. Remove or add the hold input, enforce the 15-key limit,
carry the actual next hold and recompute the combo, attack and bank
increment. This permits different move orders and holds from the
original trajectory. The [exact peak-cycle scan](empirical-bag-cycles.md)
instead required a continuing route in a maximum-mean component.

The evaluation uses only the selected checkpoint arm of each frozen
paired report. Its 32 reset seeds are disjoint from the 24 seeds used to
build the library. Roots have an occupied hold, a nonempty board, a
payable bank and six remaining executed locks. This excludes late
windows at caps and deaths. No route uses a B2B break. A route returning
empty after N locks has to earn at least 1.2N credits plus 0.3 credits per
starting occupied cell, equivalently three credits per cleared row.
Ranking prefers more credit above this threshold, then more bank growth.

The recorded-only scan uses the active piece and five previews. The
extended scan tries any native first placement, then recorded moves.
It permits a seventh lock only when the next piece follows uniquely from
the public bag history and seven executed locks remain. A separate
positive-control stratum includes decisions taken by the book and
finishers. The extra first-move space and seventh draw were tested
together.

| Cohort | Eligible ordinary roots | All eligible roots | Certificates | Ordinary fallback certificates | First physical move changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| First fresh 512 | 2,463 | 3,741 | 374 | 0 | 10 |
| Sparse 192 | 906 | 1,285 | 93 | 0 | 2 |
| Sparse 512 | 2,513 | 3,736 | 375 | 0 | 16 |
| Credit-weighted fresh 512 | 2,216 | 3,373 | 312 | 0 | 7 |

Only one qualifying result used the seventh draw. The selector's chosen
route improved credit in four windows, each by three. Two windows
overlap on seed 109279617. The other two are on 1291355251 and
927604299. All three distinct sites were already inside committed
short perfect-clear finishes. This identifies an opportunity to seek a
better route after a finish is certified. The broad lookup did not
identify a new qualifying empty return among the ordinary fallback
positions. Unrecorded routes and longer horizons remain open.

[Recorded-only receipt](replayed_finish01.json) · [Extended search and
keys](replayed_finish_bridge01.json)
