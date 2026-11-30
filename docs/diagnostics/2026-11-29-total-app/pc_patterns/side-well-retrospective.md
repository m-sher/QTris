# Open edge wells on nonempty public fallback boards

The closed2649 zero-garbage reference supplied 1,610 nonempty `anytime_mcts` decisions with occupied hold and a payable B2B bank. The 16 games each reached 192 locks. The highest sampled stack was ten rows and the largest contained 48 cells. One root had four consecutive rows missing only an open edge column. On seed 1145745874 at lock 84 the player spent its held I on that exact quad and generated five attack plus one bank credit. The material and visible I supply exclude any two-quad path within six public placements from these sampled roots. Eight cleared rows need 80 cells, while six locks can add only 24 to the at-most-48-cell start.

The one-column shaft differs from the centered four-wide tested previously. The native beam exempts the deepest well from its bumpiness calculation. The MCTS candidate features already include stack geometry and exact clear effects. The first-action screen here measures an open vertical landing column and the missing cells in its four landing rows. It enumerates actual preserving actions with the same immediate scoring effect as the factual move. When a different action improves the shaft and meets the gap limit, each first action gets a 32-wide search over the same six already visible raw pieces and starting hold. The comparison excludes PCs, credits generated attack and payable growth, and charges three credits per cleared row, corresponding to 1.2 per placement at equal stock. It also compares terminal paths at the same row spend and hold.

| Missing-cell limit | First hold restriction | Candidate roots | Better / tied / worse six-lock margin | Same terminal hold and row-spend pairs with a gain |
|---|---|---:|---:|---:|
| 3 | Same resulting hold | 0 | 0 / 0 / 0 | 0 |
| 8 | Public legal hold | 1 | 0 / 1 / 0 | 0 of 6 |
| 12 | Public legal hold | 14 | 0 / 8 / 6 | 0 of 87 |

At 12 missing cells, the 14 opportunities came from five seeds. No alternate first action completed a ready shaft. Across the 14 paired six-lock searches the side-well arm lost six material-adjusted credits. Neither arm's selected paths generated a quad. The independent scalar rules and actual environment replay agreed on all 28 selected paths. This measures the immediate edge-well preference at these observed roots. A multi-cycle build policy would have to establish its own entry, repeatability and scoring evidence.

### Material and scoring

When B2B is payable and preserved, an ordinary quad pays five attack plus one bank credit. That yields 1.5 credits per cleared row and 0.6 per placement at steady zero-garbage material balance. A non-T-spin double also pays 1.5 per row. Replacing two such doubles with one quad gives the same six credits on four rows. A full T-spin earns two extra credits above a two-credits-per-row allowance. Without PC or combo credit, that optimistic allowance gives at most `0.8 + 2/7 = 1.08571` per placement along sustained zero-garbage play. The 1.2 target needs at least another `4/35` credit per placement from PCs or genuine combo increments, before charging the mini-double and quad deficits.

The 1,610 sampled fallback decisions cleared 623 rows and earned 1,603 generated plus payable growth. They had 223 actual T placements, 204 full T-spin clears, 50 non-T-spin doubles, one quad, no PCs and one credit of combo uplift. The row allowance gives `2 × 623 + 2 × 204 − 50 − 2 + 1 = 1,603`. Upgrading every remaining T to a full spin and recovering all 52 quad and mini-double deficits would yield 1,693 at the observed row spend, still 176 short of the 1,869 material target.

The 1.33854 pressure replay on seed 949150041 received 56 pushed garbage rows across 22 pushes, adding 504 cells. It cleared 125 rows and ended with 22 cells. Its 257 credits correspond to 0.8224 per placement-equivalent of cleared material. That strong pressure result establishes a separate scoring regime with additional incoming stock.

The three receipts contain input hashes and both key streams for each matched public search. Build the checkout's native TetrisEnv extensions before reproducing the audit.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python "$P/side_well_retrospective.py" build/side-well.json \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  --width 32 --max-gaps 12 --allow-different-first-hold
```
