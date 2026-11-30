# Archived runs and setup roots

The ten-preview oracle sustained **0.93269 attack plus ending-bank credit per lock** over
9,999 zero-pressure locks from an empty board. It generated 5,670 attack, finished with
a bank of 3,656, and never broke B2B. It left 16 occupied cells and made 32 perfect clears.
The longest break-free stretch at or above 1.2 was **65 locks** when the board had to
retain its starting cell count, or **72 locks** with a charge for cells spent.
The longest unadjusted stretch cleared 36 extra starting cells and fell from 1.208 to
1.109 after the charge.
[Transition audit](archives.json) · [Verified full segment](archive_prefixes.json)

| Fixed window | Best oracle with no net cells spent | Best saved zero-garbage MCTS with no net cells spent |
| --- | ---: | ---: |
| 24 locks | 1.45833 | 1.20833 |
| 48 locks | 1.22917 | 1.14583 |
| 96 locks | 1.12500 | 1.09375 |
| 192 locks | 1.04688 | 1.06250 |
| 1,024 locks | 0.96484 | 1.00781 |

Each rolling window adds payable ending bank and subtracts payable starting bank,
using the threshold of four at both endpoints. Death forfeits ending credit. A rolling
window excludes a break or death. Net board cells spent are the excess of starting
over ending occupied cells. The
table admits only windows that maintained or increased cell count. The JSON also reports
the highest score without that constraint and the result of charging one equivalent lock
for every four net cells spent. This charge accounts for material and leaves geometry and
future piece requirements open. Windows overlap, and the logged MCTS arms reuse seeds and
share many moves. Their longest 1.2 stretches lasted 35 locks without spending net cells
or 37 locks after charging for the cells spent. Window counts are descriptive.
[Audit script](archives.py) ·
[Window results](archives.json)

The strongest no-debt 48-lock oracle window, archive rows 36417 through 36464,
generated 41 attack and added 18 bank levels. It cleared via 11 mini singles, five
full T singles, one full T double and one one-line perfect clear. The combo multiplier
contributed four extra attack lines, three of them on the perfect clear. It started at
10 occupied cells and ended at 12. Among 9,964 eligible 48-lock windows across the
reconstructed archive, 15 reached 1.2 without spending net cells. The best saved MCTS
48-lock window used seven full T doubles and five mini singles, with zero combo uplift.
It earned 40 attack and passed from bank three to bank 15, so the payable-bank increase
was 15. It reached 1.14583.
[Per-clear geometry and scores](archives.json)

In the long zero-pressure segment, 125 runs with at least two non-clears ended in three or
more difficult clears with positive combo uplift and no perfect clear. Another 23 such
setup prefixes ended in a difficult-clear run containing a perfect clear, including runs
of one or two clears. For example, archive rows 31325 through 31331 use three non-clears
followed by three mini singles and a one-line perfect clear. That burst generated 12
attack and four bank levels, spent 12 starting cells, and scored 1.6 after the material
charge. The live policy needs to construct similar payoffs repeatedly under five-preview
play before any of these local rates describe the full episode.
[Archive examples](archives.json) · [Motif definition and selected roots](archive_prefixes.json)

Rows 37067 through 37071 contain the single five-lock perfect-clear cycle in the long
archive. With an empty board and S in hold, the visible O O I J L pieces lock in this
order without hold. Columns below refer to zero-based left edges.

| Lock | Placement | Result |
| --- | --- | --- |
| O | Unrotated at column 8 | No clear |
| O | Unrotated at column 0 | No clear |
| I | Horizontal at column 3 | No clear |
| J | Rotated 180° at column 5 | No clear |
| L | Rotated 180° at column 2 | Two-line perfect clear |

The cycle ends empty and earns six attack plus one bank level, or 1.4 attack plus bank
credit per lock. All five pieces needed for its construction are visible at the start.
Three other empty-to-empty cycles took ten locks, with credited rates of 1.30, 1.40 and
1.10. This documents a buildable option for compatible draws and leaves the frequency
of such options under a dedicated player open. [Complete cycle geometries](archives.json)

## Reconstruction and branch probes

The audit reads the uncompressed TensorProto records without loading TensorFlow or a
network. It accepts a transition only when both pending totals are zero and a saved
placement descriptor reproduces the next board, active piece, hold, queue, chain and
combo using the native lock scorer. It drops a transition if matching descriptors disagree
on attack. The audit reconstructed 30,519 transitions, excluded 9,466 adjacent pairs with
pending pressure at either end, and found six unmatched zero-pending adjacencies. For
14,672 reconstructed transitions the matching action ranked below the maximum saved
candidate score. A zero-pending stretch can contain previously pushed garbage on its
starting board. The 9,999-lock segment starts empty, which removes that ambiguity.
The historical generator had ten previews. [Archive reader](archives.py) ·
[Generator](../../../src/qtris/data/gen_placement.py)

The companion bundle contains 72 roots across 24 disjoint motif groups. Each group
has two successive positive setup roots and one nearby ordinary control with similar cell
count, height and bank and no perfect clear or combo uplift in the following eight
archived locks. Twelve positive roots have another immediately surviving, preserving
clear, including five first-prefix roots. The suggested descriptor and keys reproduce
the archived move's board, hold use, score, bank and combo in the current native rules.
The key sequence can differ from the historical sequence. [Bundle](archive_prefixes.npz) ·
[Manifest](archive_prefixes.json)

The `boards` array is `uint16[N,40]`, top row first, bit 0 left. The arrays `active`,
`hold`, `preview`, `b2b` and `combo` hold public state. `preview` has five columns,
`hold=0` means empty and pending is zero. `remainder_mask` records which pieces remain
after the five previews, with bit `piece_id-1` and zero at a bag boundary. The mask is
inferred from public reveals since reset, including the second reveal from empty hold.
`suggested` and `alternative_clear` use `[hold, rotation, left column, absolute landing
row, spin]`. All minus ones indicate no qualifying alternative. Matching key arrays
use 15 entries with 11 as padding. `kind` marks ordinary (0), perfect clear (1) or paid
combo (2) roots. `group` associates paired contexts, `archive_row` identifies provenance
and `prefix_index` is 0 or 1 for setup actions and -1 for controls. The bundle contains
no unrevealed draws.

For training-label discovery, use this bundle to measure paired outcomes with fresh
suffixes from the inferred bag and the same continuation policy after each forced
choice. The teacher used five additional previews.
A naturally reached payoff can depend on them and its recorded first action can be
worse than a preserving clear under the public rollout. Retain matched improvements
that persist beyond the local payout while survival and preservation hold. Treat later
prefix contexts as conditional on reaching those boards, and cluster evidence by motif.
The exported positives were chosen for observed debt-adjusted attack; the control
selection depends on archived future events. Neither sample estimates unconditional
success frequency.

## Reproduce

From the repository root with native extensions available:

```bash
uv run --no-sync python docs/diagnostics/2026-11-29-total-app/archives.py \
  --snapshot datasets/new_oracle/13287100063588081700/00000000.shard/00000000.snapshot \
  --logs docs/diagnostics/survival-recovery-validation/admission-ablation/solo.jsonl \
  docs/diagnostics/survival-recovery-validation/baseline/solo.jsonl \
  docs/diagnostics/survival-recovery-validation/final/solo.jsonl \
  > docs/diagnostics/2026-11-29-total-app/archives.json
uv run --no-sync python docs/diagnostics/2026-11-29-total-app/export_archive_prefixes.py \
  datasets/new_oracle/13287100063588081700/00000000.shard/00000000.snapshot \
  docs/diagnostics/2026-11-29-total-app/archive_prefixes.npz
```
