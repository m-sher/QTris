# Recurring single-gap wells before zero-garbage topouts

The physical-finisher arm on seed 426611062 last emptied at lock 105 and last cleared the bottom row at lock 114. Lock 132 left a seven-row stack with bottom mask `1020`, missing columns 0 and 1, and three rows immediately above it with mask `1022`, missing only column 0. The pattern was still visible before the terminal move at lock 228. Its run eventually reached 13 single-gap rows. The two other arms on the same seed reached lock 512 and never formed the pattern. Both first diverged physically from the fatal arm at lock 35, when all three recorded `anytime_mcts`. The trace cannot attribute the later pocket to the finisher index itself.

## Recurrence across complete panels

The detector accepts a nonempty base row missing at least two cells and at least three immediately higher rows all missing only one cell, in the same column that is absent from the base. The floor version requires the base at the bottom. The elevated version allows any base height. Geometry results were identical under left-to-right reflection over all 102,945 post-lock boards. Three shared-gap rows describe a board shape. They do not certify that a vertical I can reach it under the actual movement and supply rules.

Each panel contributed all its recorded arms and seeds. A case started when the pattern appeared with a payable bank and could remain counted after that bank was spent. The final 16-seed three-arm trial used the hashed seed domain from its frozen plan, disjoint from its 136 declared exclusions and the earlier comparison seeds. The historic comparison combines controller traces with differing horizons and includes repeated draws. Counts describe traces, with selected failure repeats shown separately.

| Panel | Deaths with floor or elevated pattern | Deaths with floor pattern | Completed with elevated or floor pattern | Completed with floor pattern |
| --- | ---: | ---: | ---: | ---: |
| Prior matched trials | 3/3 | 3/3 | 1/53 | 1/53 |
| Additional complete comparison panels | 0/0 | 0/0 | 2/120 | 0/120 |
| Fresh finisher confirmation | 1/1 | 1/1 | 0/47 | 0/47 |
| Earlier small-search profiles | 5/5 | 1/5 | 11/18 | 2/18 |
| Repeat challenges on known seeds | 4/4 | 3/4 | 1/8 | 0/8 |

In the prior matched group, the three fatal floor runs started after locks 47, 141 and 45 and persisted through deaths at 150, 192 and 133. The completed floor case reused seed 465936900 in an earlier PUCT arm. Its run started after 141, ended after 186 and reached cap 192. No modern completion had a floor run lasting 48 consecutive observations. The earlier search panels, which include one censored game outside the table, contain two completed floor runs lasting at least 48. Requiring the base at the floor excludes a later failure on seed 626294333 where the run began one row above it. Older failures also show right-wall columns and one interior column. The elevated rule broadens coverage at the cost of many more flagged completions in those older profiles.

All 13 fatal traces in this study had a mature floor or elevated segment persisting to death. The analysis replayed all 2,254 unique fatal-trace keys from reset in QTris core and found spawn overflow in every case. The sample is retrospective and the repeated failure challenges share seeds. It measures recurrence and how often the same geometry appears in the selected complete cohorts. It gives no prospective error rates for a controller guard.

## The recorded late rescue

Before lock 222 on seed 426611062, the bank was 44, the active piece was T and the reserve was S. The independent six-visible search examined 2,510 footprint and spin classes and found no surviving sequence that preserved B2B on its first lock. Spending at once with held S and keys `[1,2,8,6,6,10]` paid 45 attack, including 44 from the bank. The rebuilt production solver exactly reproduced the recorded six-lock certificate at 2,455 visits. All six locks also replayed from the original reset, including the changes to hold, bank and combo. The rescue cleared two rows above the floor during its six locks and left the bottom pocket in place.

The live check at lock 220 reached its 22 ms cutoff. The larger offline budget found a route that preserves its first action at that root, using 114,273 visits. The live response at lock 221 also had a preserving-first six-lock witness. Those local witnesses constrain six locks on their own observed supplies.

At lock 228, the active I and held Z had six reachable footprint and spin classes. All six filled the spawn box after locking. The chosen held-Z keys `[1,6,10]` spun out one line and left a height-26 board with 39 enclosed holes. The observed death was caused by occupied spawn cells. The fatal arm realized 183 attack over 228 locks and had no payable terminal bank. The paired archived and guarded arms realized 425 and 420 and finished with banks 133 and 131. No counterfactual rollout or controller promotion is inferred from those paired scores.

[Frozen confirmation seeds and arm order](../live_terminal_finisher512_16_plan.json) · [Raw confirmation](../live_terminal_finisher512_16.json.gz) · [Recurrence and replay receipt](floor_well_recurrence01.json.gz)
