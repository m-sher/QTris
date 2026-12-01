# Ordered terminal indices at the ordinary finisher gate

The strict search still enumerates and scores every returned route. The
index only rejects a state if its relaxed geometry has no compatible
ordered placement word. While the hold slot is occupied, each placement
consumes one raw piece and can play the active piece or exchange it with
the hold. The order is encoded first piece in the least significant
base-seven digit. An exhaustive independent test agreed on all 840,693
occupied-hold word queries through depth three, including repeated types.
The strict library has no wildcard-final entry point. Its index skips an
empty hand until an actual hold is made. Both exactly supplied and
extra-draw empty-hold witnesses replayed with identical control keys.

The native precondition limits the number of occupied rows to the total
remaining clears required to reach empty. Starting from contiguous
occupied rows, a connected tetromino either touches that span or rests
directly above it. Removing full rows keeps the resulting rows contiguous.
The generator reverses these operations by inserting the full rows and
removing a supported footprint that touched each inserted row. The runtime
skips sparse rows and positions whose required row count exceeds the
compiled height. A genuine five-row, three-lock PC independently passed
the height bypass. The 28 orientation masks match QTris, and all index
records passed height, material, ordering and word-bit boundary checks.

With B2B active, a non-T preserving clear must be a perfect clear, a
tetris or an immobile rotation. Actual scoring applies the same condition,
with the physical keys supplying rotation provenance. The reverse pass
grants T placements regardless of their corner score once the footprint
is supported. This retains long kicks and leaves actual scoring to C.
Independent replay checked a genuine long-kick single with one occupied
front corner and a 13-credit T-spin double plus PC. The index admits
geometry still requiring impossible keys. The bounded forward search
removes those false positives.

The first filtered binary would reject a cold witness at bank −1. Two
bottom rows of mask 1008 and two I pieces permit an ordinary single
followed by a PC, worth five attack. The guarded binary skips the index
when B2B is inactive and recovers the original keys. The frozen guarded
binary can also reject a synthetic malformed board containing an uncleared
full row. A later source build added a full-row bypass and exactly
recovered the control’s seven-credit result. Legal zero-garbage play
clears full rows immediately and the frozen replay cohort contains no
such input. Wildcard or augmented searches with an unknown active piece
would require a separate terminal-word contract. [Independent geometry receipt](terminal_index_geometry_verified01.json)

## Disjoint archived games, real 8 ms admission

Each CPU panel examines all eligible roots in two archived 8×512 clean
cohorts that are seed-disjoint from the 268-root accelerator benchmark.
Both restore genuine public positions and call the production `FallbackFinish`
selector with occupied hold, bank at least four, six visible pieces,
and a minimum of two credits per final cleared row. The ordinary category
contains every mature nonempty archived `anytime_mcts` choice. The start
category contains every actual completed first placement of a recorded
fallback finisher. Both arrays are installed before timing, and arm order
alternates within each category. Actual core replay checked every released
key route and the public supply, score, final hold and empty endpoint.

| Paired 8 ms scan | Control | Candidate | Ordinary releases | True-finisher starts reproduced |
| --- | --- | --- | --- | --- |
| First | Fresh strict | Guarded relaxed index | 2 → 34 of 5,172 | 86 → 87 of 87 |
| Second | Guarded relaxed index | Physical stream6 index | 34 → 54 of 5,172 | 85 → 87 of 87 |

Of the ordinary roots, 2,710 meet the initial material gate and query the
native solver. In the first scan, native deadline results on those roots
fell from 381 to 152, and median end-to-end finisher time on actual starts
fell from 3.87 to 1.83 ms. In the second scan, ordinary native deadlines
fell from 159 to seven, and the median on actual starts fell from 1.70 to
1.11 ms. The repeated guarded measurements show timing variation close to
the gate. No pair lost a timely route on either scan. All 88 first-scan
and 119 second-scan jointly released outcomes match exactly in physical
keys and effects. Repeating the 33 and 22 timing disagreements at a 500 ms
limit recovered the same routes in both arms. The extra routes come from
finishing the existing search sooner.

The first scan adds 32 ordinary finishes. Thirty nonoverlapping windows
also serialize at or before 8 ms. Their six-lock ledgers gain 62 generated
attack and 14 payable bank credits against the same factual interval, and
end with 270 fewer cells. Charging the established 0.3 credit per cell
gives −5 credits aggregate, with four positive, 18 tied and eight negative
windows. At 0.2 per cell the gain is 22. The physical index adds another 20
ordinary finishes in its paired run. Those windows gain 39 generated and
13 bank credits with 200 fewer cells, or −8 after charging 0.3 per cell.
These local ledgers price material at a fixed rate. Subsequent empty-board
entries and their payouts are outside the measured interval.
[Guarded timings](../terminal_index_finish_panel16.json.gz) ·
[Guarded key replay](../terminal_index_finish_panel16_verified.json) ·
[Physical timings](../terminal_index_physical_panel16.json.gz) ·
[Physical key replay](../terminal_index_physical_panel16_verified.json)

## Bottom-row access sanity check

An independent flood fill and scalar key replay reproduced every published
seed, height and floor-age cell in the separate 30-lock census. Actual
boards have contiguous occupied rows throughout those clean games.
In the selected arm the original bottom row cleared within six locks in
3,092 of 3,475 open roots, 910 of 1,106 overhang roots and 94 of 186 sealed
roots. The corresponding credit-fit counts were 2,591 of 3,047, 888 of
1,128 and 72 of 160. By 15 locks the floor had cleared at 167 of 186 sealed
selected roots and 154 of 160 sealed credit-fit roots. The 30-lock PC rate
for sealed roots is 28.0% against 35.2% for open roots in selected play.
In the credit-fit arm it is 45.0% against 39.8%. The mixed direction and
quick floor turnover limit the case for treating cell-level air access
as a policy target on its own. The definitions grant single-cell travel
and the observed 30-lock windows can overlap. [Source census](fallback_floor01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
R=build/pc10-research/reverse-terminal
B=build/pc10-research/terminal-index-audit
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
taskset -c 15 uv run --no-sync python "$D/terminal_index_finish_panel.py" "$R" "$B/timed.json"
taskset -c 15 uv run --no-sync python "$D/terminal_index_finish_panel.py" "$R" "$B/verified.json" --verify "$B/timed.json"
taskset -c 15 uv run --no-sync python "$D/terminal_index_physical_panel.py" "$R" "$B/physical.json"
taskset -c 15 uv run --no-sync python "$D/terminal_index_physical_panel.py" "$B/physical.json" "$B/physical-verified.json" --verify --folder "$R"
taskset -c 15 uv run --no-sync python "$P/check_terminal_index_geometry.py" "$R" "$B/c-probe" "$B/geometry.json"
taskset -c 15 uv run --no-sync python "$P/check_fallback_floor.py" "$D/live_fork_survival_confirm512_16.json" "$P/fallback_floor01.json"
```
