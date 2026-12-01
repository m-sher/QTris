# Do consistently better recorded choices transfer to a new bag?

One alternate first move outscored the selected controller across two distinct
recorded continuations per action. On eight new lawful piece tapes from the same
position, the alternate lost credit in all eight pairs, by 30 credits total
through 32 locks. Both actions kept B2B and survived every continuation.

The frozen development, replication and long panels contain 24 reset seeds. Each
root matches a nonempty board, its raw draw cursor, active and held pieces, five
previews, exact mature bank and combo. The recorded controller and an alternate
both used an anytime decision. The screen distinguishes first outcomes by board,
held piece, bank, combo, generated attack and death. It deduplicates identical
32-lock sequences of those outcomes. Different timing runs at one root can
still share subsequent actions and their original piece tape. Source filenames
and hashes are pinned to the original envelope.

| Panel | Roots with different first outcomes | Alternatives with two distinct continuations per arm | Passing alternatives |
| --- | ---: | ---: | ---: |
| Development, 8 × 192 | 50 | 22 | 1 |
| Replication, 8 × 192 | 44 | 12 | 0 |
| Long, 8 × 512 | 11 | 0 | 0 |

A passing alternate exceeds the highest original return by at least two credits
even on its lowest recorded return. It must also exceed the original by at least
one credit after adding 0.3 per ending occupied cell. The 32-lock window excludes
deaths, B2B breaks and untimely keys. Only seed 915569661, lock 67 passed.
Its first placements land on different boards with the same held piece and
immediate score. The original returned 32 and 34 credits, the alternate 36 and
41. At six locks the original led 6 to 3 credits with equal ending stock on
this tape.

The matched test changes the first keys, then follows the selected live controller.
Both branches see the same active, hold and previews. Subsequent pieces come from
eight independently drawn legal bag tails and enter the observation on reveal.
The experiment checks hard public admission and native placement matching at the
root. The forced first move measures a counterfactual. Full live decision timing
applies to the following moves.

| Horizon | Original generated + net payable | Alternate generated + net payable | Alternate minus original stock-adjusted credits |
| --- | ---: | ---: | ---: |
| 8 locks × 8 worlds | 37 + 19 | 38 + 14 | −19 |
| 16 locks × 8 worlds | 99 + 35 | 86 + 28 | −17 |
| 32 locks × 8 worlds | 206 + 72 | 186 + 62 | −27 |

Net payable subtracts the bank already held at the root. The independent
replay checked 512 fork keys and 1,568 game-core keys including the repeated
reset prefixes. All 496 controller decisions after the forced first locks
returned on time, with a maximum of 85.80 ms. The eight pairs measure
transfer at one selected position.
[Archive screen](trace_consensus_forks01.json) · [Frozen keys](trace_consensus_dev_frozen01.json) ·
[Matched gameplay](trace_consensus_live32_01.json) · [Independent key replay](trace_consensus_live32_verified01.json)
