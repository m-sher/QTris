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
