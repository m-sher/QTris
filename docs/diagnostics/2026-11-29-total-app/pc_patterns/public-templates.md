# Published perfect-clear templates

Three selected layouts use exact QTris paths, preserve B2B on zero garbage, and end
with an empty board. The witnesses use scripted legal seven-bags and include the
native keys, afterstates, attack, bank and combo for every lock.

| Template | Initial context | Clear locks | Realized | Net payable bank | Total APP |
| --- | --- | --- | ---: | ---: | ---: |
| `public_template_tt_pc.json` | Reset | 14 TST, 18 TST, 20 PC2 | 19 | 0 | .9500 |
| `public_template_ilo_extra_i.json` | Empty board, I in hold, bank 4 | 8 TSD, 14 TSD, 15 PC2 | 16 | 3 | 1.2667 |
| `public_template_tt_stsd.json` | Reset | 14 TST, 18 TST, 20 PC2, 28 TSD, 32 TSD, 35 PC2 | 35 | 5 | 1.1429 |

The compound route uses Yuu's Triple Triple PC demonstration and the first
solution from the Extra-J THIS STSD continuation. Its scripted bags are
`LSTJZIO SLIZJOT SZITLOJ ISLJZOT JZLTOIS`. The player locks all 35 pieces in draw order with zero hold inputs. The leftover
J from bag 3 becomes the active piece for lock 21. Hold stays empty throughout.
Lock 35 clears the board as the next bag begins. Once the
bank is payable, the same phase cycle yields 36 realized attack and increases
the bank by six, for exactly 1.20 total APP. The first cycle starts with an
inactive chain and ends with five payable rows. [Triple Triple PC](https://four.lol/openers/tt-pc/)
and [Extra-J THIS STSD](https://www.tet.run.place/#extra-j).

The verifier follows a single tiling per stage. Even before checking movement,
its no-hold reset route requires T last in bags 2 and 4, the exact piece
partitions `ISZ / T / LO / J` in bag 3 and `JLZ / T / IOS` in bag 5. For
independent uniform bags, those constraints alone cap its no-hold coverage at
1 in 2,881,200. Four.lol's 13 TT finishes include just two tilings with the
new T on three rows, leaving J or L. The alternative curated TT family also
leaves J or L on every such published finish. A public policy needs alternate
builds, hold-aware stage transitions and other viable finishes. [FOUR TT
finishes](https://four.lol/openers/tt-pc/#bag-3-pc) and [tet.run.place 8L
families](https://www.tet.run.place/8L.html).

The ILO witness starts with a manually initialized bank and hold. It returns
with an I in hold one draw into the next bag. Its two full TSDs and terminal
PC2 are a direct 15-lock training target when the I-hold context is available.
[JimothyJimothy's Extra-I ILO](https://four.lol/perfect-clears/dpc/#ilo-100).

## Reproduce

Run from the repo root. The Node decoder is MIT-licensed and the source
manifest records just the selected Fumen frames.
[tetris-fumen license](https://github.com/knewjade/tetris-fumen/blob/main/LICENSE).

```sh
pattern_dir=docs/diagnostics/2026-11-29-total-app/pc_patterns
decoder_dir=$(mktemp -d)
npm install --prefix "$decoder_dir" --no-audit --no-fund tetris-fumen@1.1.3
NODE_PATH="$decoder_dir/node_modules" node "$pattern_dir/extract_public_templates.cjs"
uv run --no-sync python "$pattern_dir/verify_public_templates.py" \
  "$pattern_dir/public_template_tt_pc.json" \
  "$pattern_dir/public_template_ilo_extra_i.json" \
  "$pattern_dir/public_template_tt_stsd.json" \
  --output "$pattern_dir/public_template_native_witnesses.json"
```

`template_route.py` reads each file's `start` and `stages` directly. Stage
`targets` list row masks bottom up, with bit 0 at the left. The `tiles` list
assigns each source piece four `[x, y]` cells in the stage's pre-clear
coordinate frame, where `y=0` is the floor. After a clear, the next stage
starts in the compressed frame. The verifier checks only local orders among
these specified tiles and uses the native simulator for every path and score.

To feed more shapes into this format, knewjade's MIT-licensed solution-finder
can enumerate geometric finishes with `path`, select spin/combination
opportunities with `cover` or `ren`, and export Fumen for decoding. The stage
solver or native verifier must confirm the keys and scoring. To measure public
five-preview coverage, branch on the same first move for all unrevealed tails
of a public root, then update the bag remainder as each draw is revealed.
[solution-finder workflow](https://solution-finder.readthedocs.io/en/latest/contents/workflow.html)
and [license](https://github.com/knewjade/solution-finder/blob/main/LICENSE).
