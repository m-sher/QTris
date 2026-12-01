# Spending the bank in a deep single-gap well

At five zero-garbage positions across four seeds, an early I-piece triple
saved all five games to lock 512. Playing the recorded preserving move
first led to death in all five. Each pair restored its own real prefix.
After the first move both arms handed control back to the same guarded
wildcard197 planner with the selected QTris attention checkpoint.
All five early spends broke B2B once, then rebuilt payable banks from
99 to 123. One control spent later and still died. The zero-garbage
intervention concerns positions selected for an observed floor pattern
in a collection containing known failures.

| Seed | Decision lock | Recorded-first death lock | Early-spend outcome | Attack generated after the fork | Payable bank at lock 512 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 426611062 | 140 | 225 | Survived | 338 | 99 |
| 1975973 | 54 | 201 | Survived | 383 | 123 |
| 465936900 | 150 | 188 | Survived | 368 | 103 |
| 626294333 | 76 | 158 | Survived | 391 | 117 |
| 626294333 | 128 | 174 | Survived | 347 | 107 |

The bank was payable, the stack at least 12 rows high, and there were
at least four consecutive rows sharing a single missing cell above a
base row missing that cell and at least one more. The spending move
reached that gap with an I, changed the bottom row and cleared three
rows. The matched keys and timing are in the [plan](floor_well_live_forks512_plan01.json)
and [live results](floor_well_live_forks512_01.json.gz). The earlier
[census and scalar comparisons](pc_patterns/floor-well-decisions.md)
describe how the eight pairs were selected. [Independent recurrence
and terminal checks](pc_patterns/floor-well-recurrence.md) cover the
fatal root and earlier controls.

A separate avoidance comparison changed a bank-preserving move that
created a three-row pocket to a matched move that left a shallower
pocket. Both arms died on all three seeds. The changed move shifted
death from lock 180 to 251 on seed 426611062, from 108 to 96 on seed
1975973, and from 188 to 212 on seed 465936900. Retrospective survival
at an isolated forced move is insufficient to license a spend in ordinary
clean play. The eight pairs had no timeouts or censors. Each first
move was matched by actual public placement, and every subsequent
board, hold and score was independently replayed from the original
reset prefix. The independent verifier checked 4,541 locks, including the
restored prefixes, and confirmed that terminal banks were payable only
for survivors at the cap. [Verification receipt](floor_well_live_forks512_verified01.json)

A prospective conditional comparison screened every historical arm in
the frozen [public risk plan](floor_well_risk96_plan01.json). The
trigger uses the observed board, supply, counters and the full legal
move set before the current decision. It selected nine distinct
positions across seven seeds in 260 traces. Eight newly sampled lawful
futures per position keep the entire observation identical and vary
only hidden bag order. Each pair compares the ordinary autonomous
guarded MCTS decision with one early triple followed by that same
controller. The horizon of 96 further locks allows the new bank and
risk to be measured. CPU preflight replayed 971 archived prefix locks
and checked the first spending move in each of the 72 worlds. This
study still conditions on archived positions and cannot estimate the
frequency of a live trigger from reset. [Preflight receipt](floor_well_risk96_smoke02.json)

## Matched hidden-bag continuations through 96 locks

All 72 early-spend continuations reached 96 locks, compared with 18
under usual play. Both arms survived every pair through 24 locks. The
matched survival gain was 54 of 72 worlds at 96 locks, with no pair
surviving only under usual play. Equal-weighting the seven original
seed groups gives a gain of 67.9 percentage points (paired seed
bootstrap 95% interval 37.5 to 96.4). Five seeds benefited and two tied.
Seed 626294333 supplies three positions, so the 72 sampled continuations
do not represent 72 independent seed groups.

| Further locks | Usual survivors | Spend survivors | Usual generated | Usual payable | Spend generated | Spend payable |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 72 | 72 | 689 | 1,930 | 3,150 | 361 |
| 48 | 52 | 72 | 1,493 | 1,458 | 4,520 | 827 |
| 96 | 18 | 72 | 2,484 | 699 | 7,383 | 1,752 |

The first triples generated 1,864 attack, including 1,648 credits drawn
from the starting banks. Every spending continuation broke B2B once,
at entry. Usual play spent no bank at entry, used none of the prescribed
physical first moves, and broke 19 times later. Payable values reflect
the bank at each horizon for survivors. At 96 locks, among the 18 pairs
where both arms survived, the spending arm earned 224 additional
generated-plus-payable credits (12.4 per pair). The all-world attack
totals also reflect the additional locks played after survival diverged.

Usual play survived all eight worlds at the 111650951 and 2087594791
positions. Six of the nine positions came from archived games that
eventually died. The other three historical arms completed a 192-lock
cap. This follow-up estimates risk at the sampled positions and cannot
establish the effect of a trigger across fresh games from reset.

The independent scalar and core replay checked 971 archived prefix
locks across the nine positions (15,536 with repeated restores) and
11,641 continuation locks. It regenerated every hidden bag, verified
the same public observation before and after each substitution, and
reconciled exact keys, attack, breaks, the bank and death. Both arms were
free of censors and 100 ms deadline misses. Their largest measured
decision times were 90.30 and 94.17 ms. [Live receipt](floor_well_risk96_01.json.gz) ·
[Independent verification](floor_well_risk96_verified01.json)
