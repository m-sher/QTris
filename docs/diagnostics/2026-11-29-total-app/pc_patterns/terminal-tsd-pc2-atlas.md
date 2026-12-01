# Empty-board TSD and perfect-clear atlas

Eight no-clear locks build a 32-cell target. The ninth lock
performs a full T-spin double, and the tenth makes a perfect
clear double. In a mature bank this earns 11 realized attack
and adds two bank credits. The 104 terminal geometries were
mined independently of the confirmation gameplay.
[Terminal catalog](terminal_tsd_pc2_01.json)

The compiler indexed typed exact covers of each target.
The 36 statically tileable boards have 37,828 typed covers.
Granting any entering held piece and any lawful seven-bag
phase for the ten active draws, it discarded 25,328 covers
whose placed inventory cannot occur. The surviving 12,500
covers form 2,322 typed inventory classes. Native placement
search verified at least one build for 1,924 classes and 34
target boards. This filter grants possible inventory. Actual
piece order and hold are enforced in the separate tape and
public searches.

The published graph has eight build layers. A board is a
40-bit integer of the bottom four rows, with row 36 in
the low ten bits and the leftmost column in each row's
low bit. Each layer maps a decimal board key to entries
`[placed_piece, next_board, keys]`. The keys assume direct
selection of the indicated piece. The planner can prepend
a hold key only when the result still fits in 15 keys.
The `finishes` table maps each target to
`[after_tsd, tsd_keys, final_piece, pc_keys]`. Every emitted
construction edge and terminal link independently passes
scalar movement and score checks. Graph membership describes
geometry and typed placements. A path still needs a legal
piece stream and continuous hold.
[Atlas](terminal_tsd_pc2_prefix_atlas01.json.gz)

## Exact hindsight reach

| Checkpoint | Mature empty entries | Static inventory and cover | Executable on the actual tape | Factual empty and ≥13 on the executable subset |
| --- | ---: | ---: | ---: | ---: |
| Selected | 282 | 124 | 62 | 38 |
| Credit-weighted | 315 | 138 | 63 | 29 |

These are all occupied-hold empty entries with bank at least
four and ten archived locks remaining, across both arms of the
16 confirmation seeds. The source and an independent original
key audit agree on the input fingerprint. All 125 positive
routes replayed through real engine keys for exactly 13 credits
with no bank break. This leaves 24 selected and 34 credit-fit
entries with a hindsight route where the recorded next ten
locks failed the same empty-and-13 test. The ten-draw tape was
granted to this test at entry.
[Confirmation gameplay](../live_fork_survival_confirm512_16.json) · [Hindsight receipt](terminal_tsd_pc2_hindsight01.json.gz)

## Public Bellman comparison

The causal solver starts with the active piece, five previews,
occupied hold and the observed seven-bag remainder. It evaluates
each first action against lawful future reveals, allowing each
later action to react only after its new preview appears.
Closed2649, the atlas, and their exact-board-and-depth union
use the same native target-13 recurrence. The first eligible
root in each game has a separately verified full ranking of
the atlas's first actions. The full cohort records the native
rank winner at every root.

| Checkpoint | Roots | Mean chance, closed2649 | Mean chance, atlas | Mean chance, union | Realized ≥13, closed / atlas / union |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected | 282 | 42.99% | 12.61% | 43.96% | 127 / 38 / 128 |
| Credit-weighted | 315 | 44.33% | 13.76% | 45.73% | 138 / 51 / 143 |

The union raises target probability by 0.97 percentage points
on selected and 1.41 points on credit-weighted. It strictly
improves 99 and 121 root probabilities and changes the best
physical first placement at 33 and 39 roots, respectively.
On the actual tapes, it succeeds at three additional selected
roots and loses two closed2649 successes. The credit-weighted
counts are nine gained and four lost. The success count comes
from public replanning all the way to the handoff. It does not
forecast from-reset APP. The controller's recorded 12-credit
policy differs from this exact 13-credit comparison.

The same one-second, three-million-node limit applies to the
first pass. One union root hits the node cap and resolves on an
offline retry with two seconds and ten million nodes. The causal
key check covers 9,343 committed prefix locks. The independent
atlas comparison finds every verified hindsight path in the
published geometry, representing 18 distinct terminal boards.
It confirms 32 explicit first-action rankings.

On warmed serial queries, median root times in the three
graphs are roughly 24–25 ms, 5–6 ms and 30 ms. The union exceeds
82 ms on 142 of 597 queries, including a maximum of 392 ms.
This is an offline exact comparison with no model, full
controller timing, or deployment change.
[Public replay receipt](terminal_tsd_pc2_public01.json.gz) · [Independent verification](terminal_tsd_pc2_public01_verified.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
taskset -c 9 uv run --no-sync python "$P/terminal_tsd_pc2_atlas.py" "$P/terminal_tsd_pc2_01.json" "$D/live_fork_survival_confirm512_16.json" "$B/tsd_pc2_hindsight_repeat.json"
taskset -c 9 uv run --no-sync python "$P/terminal_tsd_pc2_compile.py" "$P/terminal_tsd_pc2_01.json" "$B/tsd_pc2_atlas_repeat.json.gz"
taskset -c 9 uv run --no-sync python "$P/terminal_tsd_pc2_public.py" "$B/tsd_pc2_atlas_repeat.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/tsd_pc2_public_repeat.json" --rank
taskset -c 9 uv run --no-sync python "$P/terminal_tsd_pc2_public.py" "$B/tsd_pc2_atlas_repeat.json.gz" "$D/live_fork_survival_confirm512_16.json" "$B/tsd_pc2_public_resolved.json" --retry "$B/tsd_pc2_public_repeat.json"
```
