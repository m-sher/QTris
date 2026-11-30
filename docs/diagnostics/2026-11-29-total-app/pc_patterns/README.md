# Four-line construction patterns

Two initialized empty-board contexts produce **1.30 attack plus payable bank per lock**
over ten locks. Each builds a full T-spin double, clears its remaining two lines for a
perfect clear, and returns empty without a B2B break. Attack is 5 + 6 = 11, and the
payable bank grows from 4 to 6. Both the static planner's keys and native key sequences
passed through the real `MatchedEnv.play` path with matching board, clears, attack,
combo and B2B on every lock. The TetrioRNG matches the raw draws in each fixture.
The starting empty board, hold and bank are initialized, so these scores establish
local reachability and leave entry from reset open. [Replay results](replayed.json) ·
[Verified moves and boards](verified.json)

| Fixture | Real RNG seed | Draws consumed in first bag before start | Initial hold | Raw draws | TSD lock | Final hold |
| --- | ---: | ---: | --- | --- | ---: | --- |
| A | 5743535 | 1 | Z | `LIZSJT / TZIJ` | 6 | J |
| B | 565976 | 6 | I | `S / LJSIOTZ / IT` | 7 | O |

The planner covers the bottom two rows around a downward T slot, enumerates placements
for the roof and remaining cells, then checks whether the tiles can be stacked in a
legal direct-drop order. The T path rotates vertically, soft-drops and rotates into the
slot with the QTris kick order. An occupied-hold dynamic program verifies seven-bag
supply. The exact-cover scan is bounded to this family and leaves out other T poses,
pre-clear rows and tucked setup placements. [Static search](tsd_pc2.py)

## Preview coverage

Fixture A's six opening draws are visible from the first lock. At its TSD exit, hold
contains J and four unknown draws from a fresh bag remain in the ten-lock cycle.
Eight of 840 ordered four-piece prefixes admit a direct-drop PC2, including hold swaps.
Ignoring reachability leaves 72 statically feasible bottom-two-row prefixes. Fixture B's
opening reveals six pieces and implies a final T/Z pair in the current bag. The fixed route
requires T first. After that TSD, only one of 42 next-bag two-piece prefixes fits the
direct-drop and static cover checks. The conditional completion rates from the matching
first observation are 0.95% and 1.19% for these fixed setups under the uniform independent
seven-bag model. This measures the tested residual boards and action family.
[Suffix enumeration](suffix_supply.py) · [Coverage counts](suffix_supply.json)

Two compatible TSD+PC2 cycles would clear eight lines and score 26 credited attack over
20 locks. The first fixture exits with J held and L/O/S remaining in the current bag.
The second exits with O held and J/L/O/S/Z remaining. The bounded search found no matching
second fixture for either exit. Those outcomes leave other geometries and key paths open.
Returning to an identical bag phase and board volume takes a multiple of 35 locks
with occupied hold. A 20-lock episode can connect different states in a family.
[Endpoint compatibility search](chains.json)

## Planner boundary

The current checkout has an executable five-lock solver, `CPublicPC`. It can solve a
PC2 suffix after a TSD when all involved pieces fit within the visible draws. Discovering
the ten-lock sequence from an empty board calls for a separate setup planner. A reusable
offline library could memoize candidate boards and use keys for exact expansion.
The online recurrence would choose an action at the observed board, held piece, five
previews and inferred remaining bag, then branch over each supported reveal. Empty hold
reveals an extra piece. A branch that reaches the PC requires a preserving continuation
if its later draw cannot complete the pattern. The two fixtures do not certify those
continuations or a sustained rate.
[Existing PC solver](../../../../tetrisenv/TetrisEnv/CPublicPC.py) ·
[Public observation design](../../../../reports/Survival-first%20neural%20player.md)
