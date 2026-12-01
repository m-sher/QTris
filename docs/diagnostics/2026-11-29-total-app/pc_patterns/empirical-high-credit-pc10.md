# Expanding a 16-credit perfect-clear route

The 10-lock cycle in the [recorded placement graph](empirical-pc-frequency.md)
ends with a mini T-spin single, a full T-spin double and a single that
clears the board. At mature B2B these three clears generate 1 + 5 + 7
attack and add three to the payable bank. The original closed2649 book
already earns all 16 credits on two natural starts in the long panel.
The new atlas adds a verified 16-credit route on one previously
unsupported reveal, with little change in coverage across the screened
starts.

## The observed route

All three archived starts have empty boards and a held Z. Bag phase is
the count already consumed from the active piece's bag before its draw.
The following column records the first ten active pieces. A held piece
can lock in place of any active piece.

| Seed and starting lock | Bank / combo | Bag phase | Visible six | Active ten | Factual first ten locks |
| --- | ---: | ---: | --- | --- | --- |
| 266817941 / 386 | 98 / 2 | 1 | ZLOTSI | ZLOTSIOSIL | Book aborts after four locks |
| 1992980595 / 421 | 108 / 1 | 1 | ZIJLOT | ZIJLOTSITO | Perfect clear, 13 attack + 3 bank |
| 1608695232 / 191 | 50 / 1 | 2 | TOILSL | TOILSLOITZ | Perfect clear, 13 attack + 3 bank |

The 1992980595 run matches the stitched cycle's board geometry at
all ten locks. Its last action locks the held I and leaves O in hold.
The 1608695232 run enters the reflected three-clear finish from a
different setup. The stitched keys also replay on a single legal
seven-bag tape starting at phase zero with held Z and active ten
ZIJLOTSITS. At that public root the original exact target-16 policy
picks [5,10] with 29/210 target-hitting continuations and scores 16 on
that tape. The target-12 policy picks [4,6,10] with 97/210
continuations meeting its own target and runs out of book after four
locks on the same tape.

## Compiled additions

Retiling keeps the three scoring pieces in their original permanent
rows and varies the seven setup pieces around them. The seeded,
supply-aware enumeration proposes 446 geometries including reflections.
Native movement compilation keeps the 310 layouts that reach at least
16 warm credits. The union adds 4,028 boards and 35,270 new edges to
closed2649. Each new edge was checked with independent key playback,
including hold, the placement and occupied cells, the number of rows
cleared and the spin scoring effect. The atlas contains the native graph
additions and can be loaded with retro_boundary_retile.graft.
[Atlas](empirical_high_credit_pc10_atlas01.json.gz)

## Held-out public starts

The replay screened 340 natural empty-board roots with an occupied
hold, B2B of at least four and ten subsequent locks. It excludes all
three source seeds and uses the remaining frozen closed2649 panels plus
the selected-controller arm of the fresh 512-lock panel. The atlas
alone has a positive exact target-16 forecast on 120 of these roots.
Only those 120 entered the paired book comparison, covering 49,692
root-and-reveal pairs. All forecasts and replays use six visible pieces,
the public bag remainder and the current score state. Each lock's
next piece is revealed only after the action.

| Target | Branches meeting target, original → augmented | Mean root probability | First keys changed |
| --- | ---: | ---: | ---: |
| 12 | 24,735 → 24,749 | 50.891% → 50.968% | 1/120 |
| 16 | 5,336 → 5,346 | 11.444% → 11.520% | 5/120 |

The new support at seed 1502492344, lock 41, starts with held S,
bank 11, combo two, OSITOL visible and J/Z remaining in the public
bag. The augmented target-16 policy can hit its threshold on one of
84 possible continuations, compared with zero in the original graph.
On the legal reveal JZTI, the policy takes [1,4,10] and reaches
empty in ten locks with 13 generated attack and three more banked.
The factual reveal was ZJLT. Pursuing 16 at that root earns 11 on
the factual tape, compared with 12 for the original target-12 policy.
Both natural and counterfactual routes were checked using real QTris
keys and an independent scalar score and movement replay. A second
pass rechecked 4,155 emitted keys from the stored receipt.

On actual recorded draws, the fully evaluated target-12 policy yields 73
perfect clears, 61 of them worth at least 12, and 932 payable credits in
both books. Both produce nine perfect clears worth 16. At target 16, the
new book raises 65 to 66 perfect clears and 813 to 824 credits, while
both produce 13 returns of 16. These are isolated attempts starting at
the same archived roots. Credit sums include any preserving book
prefix before it ends, and omit subsequent fallback play. The atlas
on its own completes 16 perfect clears on those tapes, five worth 16.

The exact comparison is offline. Base queries took up to 247 ms. A
separate 82 ms per-query screen published partial choices and gave
different book outcomes. These measurements include only native book
search. They do not establish a 100 ms playable controller or an APP
gain. [Exact replay](empirical_high_credit_pc10_exact01.json.gz)

## Reproduction

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/empirical_high_credit_pc10.py" \
  "$B/retro_bellman_anytime.so" "$P/empirical_high_credit_pc10_atlas01.json.gz" \
  "$B/empirical_high_credit_pc10_rerun.json.gz" --reuse-atlas --play-ms 3000
```

The planner build is documented in the
[native PC10 instructions](../../../../src/qtris/demo/pc10_native/README.md).
Use a new output path for the atlas and omit `--reuse-atlas` to
recompile the layout set. The receipt records source digests and all
emitted keys.
