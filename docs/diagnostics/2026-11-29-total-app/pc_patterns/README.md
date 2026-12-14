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

## From-reset trajectory and public perfect-clear controller

On seed 32000, a search with access to the future piece stream found a 100-lock
route from empty reset with 92 generated attack and 30 payable bank. It survived
with zero B2B breaks and 1.22 total APP. The ten perfect clears included two with
one extra line from the combo multiplier. Productive APP was 0.92. A separate
key and score audit checked movement, hold, cell conservation and all 100 locks.
See `chain100_joint01.jsonl` and `chain100_joint01_audit.json`.

The public controller uses the existing Sold PC18 proposal and an exact search
for a perfect clear in six locks with occupied hold. It can also search seven
locks when the seventh piece is uniquely implied by the observed bag. It admits
a complete route if the generated attack plus the increase in the bank is at
least three per cleared row. Every later lock checks the planned key, score
and board against the public state before execution. The reverse table
proposes finishes and full native key searches verify them.

| Matched games | Player | Survived | Generated | Payable bank | Total APP | PCs | Combo uplift | Misses over 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four development seeds, 512 locks | Sold PC18 | 4/4 | 1,411 | 568 | 0.9663 | 28 | 4 | 1 |
| Same development seeds | Public PC search + Sold PC18 | 4/4 | 1,456 | 563 | 0.9858 | 36 | 11 | 1 |
| Six fresh seeds, 384 locks | Sold PC18 | 6/6 | 1,618 | 635 | 0.9779 | 45 | 11 | 1 |
| Same fresh seeds | Public PC search + Sold PC18 | 6/6 | 1,647 | 643 | 0.9939 | 59 | 15 | 2 |

Every game preserved B2B and replayed through real keys. The intervention
completed 19/19 admitted plans in development and 34/34 on fresh seeds.
On the fresh seeds it improved four of six games. Its second halves averaged
1.0078 total APP after subtracting the opening bank, compared with 0.9913 for
Sold alone. Fresh productive APP was 0.7144 and the longest decision exceeded
100 ms. Results are in `public_pc_keyplay01.json` and `public_pc_keyplay_fresh01.json`.

Run the fresh comparison with the pinned Sold lab and WASM paths given in
`../external-teacher.md`. The two local reverse tables supply compatible
three-piece suffixes. Each paired game uses the same raw seven-bag stream.

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
uv run --no-sync python "$P/public_pc_keyplay.py" \
  "$P/near_pc4_recipes_table.bin" "$P/near_pc4_recipes.bin" /tmp/public-pc-fresh.json \
  --lab "$lab_dir" --wasm "$wasm_path" --paired --sample-seeds \
  --seed 76159 --count 6 --steps 384
```

### Rewarding efficient clears inside Sold search

A native build from the pinned Sold checkout accepts an optional clear reward
in `../sold_surplus.patch`. For a difficult clear the reward is proportional
to generated attack plus one mature bank increment less twice the rows spent.
`../sold_surplus_audit.py` checks the combo index and the difference between
this mature-bank reward and the exact payable transition during activation.
Gameplay scores always use the real payable bank. For a comparison, apply the
patch at the pinned lab root, build `bot/cold-clear-2-s2/Cargo.toml` in release
mode, and pass the same binary with `--native-sold` and `--surplus-weight 0`
or `--surplus-weight 2` to the PC6 command above.

| Seeds and cap | Weight | Generated | Terminal payable | Total APP | Perfect clears | Decisions over 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32000–32003, 192 | 0 | 492 | 223 | .9310 | 12 | 4 |
| Same four | 2 | 560 | 211 | 1.0039 | 4 | 1 |
| Six from 76159, 384 | 0 | 1595 | 638 | .9692 | 47 | 4 |
| Same six | 2 | 1663 | 635 | .9974 | 18 | 2 |

All 20 games survived and preserved B2B. Weight 2 improved five of six
individual games in the replication. Full T-spin conversion rose from 59% of
the locked T pieces to 82% in that cohort. Mean stack height rose from 3.90 to
5.34 and the maximum went from 9 to 13. The six-game runs share raw streams
with the public WASM PC6 result of .9939. They were independent of the four
seeds used to select the native reward. Timing in the replication included
other machine load. Reports are `native_surplus_{dev,six}_w{0,2}_01.json`.

The optional `../sold_pc_leaf.patch` applies after the surplus patch. It looks
up real post-clear boards up to four rows high in the existing reverse table.
A warm credit estimate less two per cleared row is weighted by the observed
frequency of reaching the PC in one, two or three locks. The table supplies
candidate geometry. Public inputs and actual key replay decide the game.
`pc_leaf_opportunity.py` measures its correlation with recorded outcomes.

On four 192-lock seeds, weight 3 raised PCs from 4 to 13 and lowered full T
spins from 96 to 82. Both arms ended with 211 payable bank. Generated attack
fell from 560 to 552, so total APP fell from 1.0039 to .9935. The weight-zero
control reproduced all four totals from the preceding binary. Development
reports are `native_leaf_dev_w{0,3}_01.json`.

Extending the same public terminal search to the intervening 3-, 4- and
5-lock horizons added three total credits on four 192-lock games (1.0078).
The six 384-lock replication games scored exactly the prior .9974 across
2,304 locks, with ten timing misses instead of two. The flag is `--short-pc`.
Choosing the geometry proposer only when T was absent from active, hold and
the next preview produced 1.0000 on the four development games. Every arm
survived and preserved B2B. See `native_short_dev01.json`,
`native_short_six01.json` and `native_leaf_gate_dev01.json`.

On the four 512-lock development games, the native weight-2 controller scored
(1,528 generated + 577 terminal payable)/2,048 = 1.027832 total APP. Every
game survived and preserved B2B. Productive APP was .7461 and there were nine
lines of combo uplift. The first halves averaged 1.0049 and the second halves
1.0508 with their starting banks subtracted. Five decisions exceeded 100 ms.
Seed 32001 generated 394 and ended with 146 payable, for 1.054688.
The report is `native_surplus_long01.json`. The replay gallery entry for
November 30 at 02:09:27 PST includes its inputs and all 513 board frames.

### Perfect-clear finishes that include a full T-spin

Pass `--require-full-t` to `reverse_pc.cpp` to keep geometric recipes with
a full T-spin line clear followed by a separate perfect clear. At height four
the table has 23,214 two-lock boards and 4,332,935 three-lock boards. On the
saved four long games only 4 of 22 matching windows fit the public piece
order with hold. Three of those four played the full spin and PC. On the six
384-lock games, seven of 22 had a compatible order and all seven converted.
The recorded windows overlap. `spin_pc_opportunity.py` checks all recipe bits
and the played windows; the table proposes geometry before search checks keys.

With surplus weight 2 and leaf weight 3, restricting the native heuristic to
this table yielded (571+215)/768 = 1.0234 on four 192-lock games and
(1718+643)/2304 = 1.0247 on six 384-lock games. Relative to no leaf on the
six games, perfect clears rose from 18 to 29 and paid combo uplift from 7 to
14, while full T-spin clears fell from 269 to 263. All six survived with zero
breaks. Two decisions exceeded 100 ms. The heuristic used board geometry;
the public-order analysis above describes observed feasibility.
