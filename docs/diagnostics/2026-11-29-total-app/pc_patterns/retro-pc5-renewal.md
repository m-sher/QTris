# Public bag phase after a five-lock perfect clear

Starting with a certified five-lock perfect clear gave two empty returns and
at least 18 credits within 15 locks on 174 of 240 paired piece tapes. The
fifteen-lock alternative was available at 10 of 244 mature empty entries
in the verified closed2649 traces. The short-first route gives a new way
to reach two perfect clears. Its low entry frequency limits the effect on
sustained attack.

## Which choices can change the phase

Without garbage, starting and ending empty requires `4 × locks = 10 × rows`.
The possible return lengths are multiples of five. With occupied hold, a
lock consumes exactly one raw piece regardless of using hold. Every
ten-lock route from the same observation therefore ends at the same bag
phase. Hold, bank, and combo can vary. The earlier [boundary hold study](retro-boundary-hold-value.md)
measured +0.056 exact next-cycle credits from choosing among witnessed
same-counter holds at that fixed phase, with a seed interval of −0.147 to
+0.224. The fifteen-lock direct-entry study, which requires the first
return at lock 15, found just one ≥18 path in 109 mature roots, even with the
entire actual order given to its solver. [Direct PC15 entry](pc15-warm-entry.md)

The [complete PC5 recipe check](empty_pc5_check.py) already showed that two
consecutive preserving PC5s are impossible. All two-row cover inventories
use only I, J, L, and O. Ten consecutive seven-bag draws contain at most
eight pieces of those types. Adding an occupied hold leaves at most nine,
one short of what two PC5s need. The check here found no second PC5 even
with known order in all 990 compatible four-draw extensions from the 10
natural PC5 observations, and all 80,640 extensions from 336 separate
phase-stratified observations already filtered to permit the first PC5.
Independent placement and scoring checked all 216 original recipe variants.

## How much complete first-PC data would help

With occupied hold, the seven phases span 1,120,140 combinations of phase,
visible six, and held type. They span 139,285,440 combinations of phase,
ordered first ten, and held type. The bag mask follows from the visible
six and phase. These are combinatorial input counts before restricting to
reachable play histories. A mature preserving root can use a single
score convention. The first lock from empty cannot clear a line, so it
resets combo before any attack is earned. While preserving a mature
bank, the increment in payable credits is independent of its starting
value. Every tested exact root ledger and first key matched with the
bank set to 4 and combo to −1. A public root-action table could therefore
cache the existing exact opening decisions without indexing those two
counters. Constructing that table requires one consistent choice at
each observation, with later actions branching on newly observed pieces.
A hindsight route table supplies no such policy. A root cache would save
opening query time while retaining the existing graph coverage.

An exact-cover dynamic program counted 796,558 static placements of ten
named tetrominoes in the four-row rectangle, using 2,615 distinct piece
inventories. Reflection is counted separately. A static cover assumes all
ten placements can be represented in a single rectangle without deleting
rows during the sequence. An actual legal route can clear a row and then
place a piece spanning the rows that became adjacent through that clear.

| Raw phase | Distinct 11-piece supplies including hold | Supports a flat static cover | Supports an unordered typed atlas path |
| --- | ---: | ---: | ---: |
| 0 | 140 | 98 | 140 |
| 1 | 602 | 484 | 602 |
| 2 | 707 | 589 | 707 |
| 3 | 602 | 484 | 602 |
| 4 | 140 | 98 | 140 |
| 5 | 203 | 145 | 203 |
| 6 | 203 | 145 | 203 |

Supplies include each allowed draw multiset and held type, with any one
piece left over. The unordered atlas test removes actual draw order and
does not impose a credit target. It covers all 2,597 phase-tagged supplies.
Full flat-cover enumeration would exclude 554 supported supplies. New atlas
geometry would need to improve executable order and contingent credit,
since adding more unordered inventories cannot increase this coverage.
Existing experiments also show a large gap after restoring draw order and
public revelation. [Information bounds](retro-information-bounds.md) ·
[Full-atlas staged prefixes](retro-staged-prefix.md)

## Matched public paths

The natural sample contains every empty observation in the prior verified
restart census with occupied hold, payable B2B, and at least ten locks
remaining. The exact PC5 book and the independent native search in that
census agreed on all 244 roots. Ten have a short certificate. At nine of
those the full set of short recipes has a single outgoing hold, bank, and
combo tuple. The tenth permits two counter tuples with the same hold.
The short-first policy takes the best immediate PC5, then observes its
actual successor bag and plans a ten-lock return for the credits needed
to reach 18. The control attempts the existing target-12 ten-lock plan and
tries a five-lock certificate after an empty return. Both paths stop on a
graph miss or when they lack the next short certificate. No fallback
moves are included in either arm.

Each root got 24 independently sampled legal piece tails consistent with its
six pieces and inferred bag, shared by both arms. By construction these are
new future tapes, starting from the verified factual public state. The
graph actions observe only the current six and bag at each lock. The game
core and independent geometry and scoring checked all 5,307 executed keys.

| Sources | Natural eligible roots | PC5 roots | Paired tails | PC5 then PC10, two returns | PC5 then PC10, two returns with ≥18 | PC10 then PC5, two returns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development 8 × 192 | 60 | 2 | 48 | 37 | 35 | 0 |
| Replication 8 × 192 | 51 | 2 | 48 | 41 | 38 | 0 |
| Independent 8 × 512 | 133 | 6 | 144 | 110 | 101 | 0 |

Across all partial paths, short-first used 13.65 locks and generated
13.60 attack plus 3.34 in net payable bank on average. The control used
8.46 locks and generated 7.66 attack plus 2.23 in net payable bank. The
proof arms stop at different lengths, so these quantities describe the
certified prefix before a controller would resume play.

The exact target-12 forecast fell from 70.74% at the initial observations
to 60.71% after the short clear. The mean change was −10.03 percentage
points, with a 95% interval of −27.72 to +6.55 resampling the eight source
seeds. The exact expected attempted surplus at 1.2 per lock fell by
0.37 credits, with a corresponding interval of −1.65 to +0.73. Four
roots improved their target-12 mass after the short clear and all four
were already selected by the earlier immediate surplus rule. The
residual target `18 − first PC5 credit` lifts the successor forecast
to 72.28%. It includes the seven or nine credits already earned. This
experiment changes the bag phase, preview, and held piece together. It
measures the successor offered by the actual short move.

Winning within this graph comparison says that beginning with a full
available PC5 can make the two-return route executable. A continuous
controller still plays the remaining locks after the stops above. In the
earlier [matched fallback continuation](empty-pc5-restart.md), the four
short switches on the independent 512-lock cohort gained +2.31 raw and
+1.66 stock-adjusted credits at 40 locks per triggered position. At the
observed frequency that raw gain is about +0.0023 APP, against a 497-credit
gap for the 4,096-lock cohort to reach 1.2.

## Reproduction

[Runner](retro_pc5_renewal.py) · [Exact counts and paired keys](retro_pc5_renewal01.json) ·
[Source census](empty_pc5_restart01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
g++ -O3 -std=c++17 -fPIC -shared "$B/retro_bellman_indexed.cpp" \
  -o /tmp/qtris-retro-bellman-indexed.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/retro_pc5_renewal.py" \
  "$P/empty_pc5_restart01.json" "$P/empty_pc5_book01.json" \
  "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
  "$P/retro_retile_closed2649_01.json.gz" \
  /tmp/qtris-retro-bellman-indexed.so /tmp/qtris-retro-pc5-renewal.json
```
