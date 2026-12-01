# Charging natural T-spin doubles

Across 7,168 locks in the verified closed2649 panels, mature play made
460 non-PC full T-spin doubles and zero full T-spin triples. Two doubles
earned combo multiplier attack. Rearranging already reachable geometry
produced nine more third-in-streak doubles for one extra generated attack
each at identical stock. The search found no fourth-in-streak double
that returned to the archived endpoint. Allowing the endpoint to change
produced one exact six-lock witness. Its six extra raw credits were
matched by 20 fewer cells of retained stock, and the route spent two Ts.

## How much material surrounds the double

The source consists of the two disjoint eight-seed 192-lock panels and
the independent eight-seed 512-lock panel. The original hold, queue,
geometry, and score of each lock were checked by independent playback.
Only nonempty endpoints and mature payable banks enter the anchor census.
The median double starts with 26 cells at height five and ends with ten
at height three. The double spends 16 cells. Before the clear, 405 of
the 460 chosen keys came from ordinary anytime MCTS. The receipt stores
the full before and after rows, placement footprint and orientation,
held piece, bag remainder, and visible six.

| Predecessor window including the double | Mature anchors | At least two cleared rows before the double | At least three such rows | At least two Ts in the raw window and starting hold |
| --- | ---: | ---: | ---: | ---: |
| Four locks | 460 | 19 | 1 | 34 |
| Five locks | 460 | 48 | 4 | 70 |
| Six locks | 460 | 100 | 20 | 121 |

The double needs two consecutive earlier clears to gain one multiplier
credit, and three to gain two. With equal starting stock, ending stock,
and duration, those prior clears cannot consume more rows than the
original interval. In the six-lock window, only 36 anchors actually
cleared twice before the double. The arming family of interest is three
successive difficult non-T singles and one full T-spin double. At a
fresh mature combo it pays ten generated attack plus four credits in
payable bank across five rows. A hold need only supply one T during
those four clears.

## Exact retile of the natural predecessors

Each archived footprint is lifted back into the row numbering before
its window began, retaining the identities of cleared rows. The
search can repartition or reorder the exact union of placed cells in
any executable way. It reserves the terminal T footprint, verifies
the full spin, and requires the original ending board and hold. It
uses only the six pieces already shown at the start of the window.
Every accepted action preserves B2B. The original timings of clears
and the early key paths may change.

Across the 167 windows with enough prior rows to make the terminal
double third in streak, 22 had a witness. Six tie an already charged
double. Sixteen improve the original path by one generated attack
with the same net payable bank, spread across nine distinct doubles
and eight seeds. Every gain can be obtained by reordering the original
tetromino footprints. Ten of the 16 improved paths reach three
credits per cleared row. This is an accounting threshold for replacing
stock, with no refill path implied. Of the 25 windows with enough
rows to make the double fourth in streak, none had a witness. No
query reached the 25,000-state cap.

The 22 predecessor witnesses replayed 118 replacement locks. They
were independently scored and checked in the game core from their real
reset prefixes, for 4,976 total checks including repeated prefixes.
The nine gains are identified retrospectively from the windows the
archived player later executed. Fully visible pieces make each selected
replacement executable at its first lock. A prospective selector would
still need to generate or predict those predecessor geometries from
that root. Even treating all nine gains as selectable adds only about
0.0013 APP over the 7,168 sampled locks.

## Arming a playable double before taking it

The prospective cavity probe starts on the double's actual current
board and legal action. It reserves the four cells the T would fill,
and lets all other geometry and the ending board vary. With no more
than two setup locks, it requires three successive non-T difficult
singles and then the original full T-spin double into the reserved
cells. The setup locks must clear zero lines. It searches only the
visible raw draws and occupied hold. Each route needs 50 cells for the
five cleared rows, counting its own deposited pieces.

| Locks including the terminal double | Available anchors | Enough stock | Can reach one mini | Can reach two | Can reach three | Native full motif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 454 | 76 | 6 | 0 | 0 | 0 |
| Five | 451 | 165 | 58 | 6 | 1 | 0 |
| Six | 451 | 285 | 181 | 42 | 3 | 1 |

All ten charged terminal states in the five- and six-lock searches
had access to T. Only two of those states had a legal T-spin double,
both from the same six-lock root. Both close the original cavity.
No query hit its cap. The largest visited 4,836 states.

Seed 937950368 at lock 425 has 36 cells, held J, and visible `TSJLTS`.
The replacement plays `TJSJLT`, beginning with two nonclears. Its
three mini singles are S, J, and L. The terminal full double earns
seven attack, including two multiplier attack. The matched six locks
earn 10 generated and four net payable credits versus six generated
and two net payable in the archive. The replacement clears five rows
and leaves ten cells. The archive clears three and leaves 30 cells.
Valuing the retained stock at three credits per row makes both paths
worth 17 credits at this boundary. There is no evidence here of a
stock-adjusted improvement after the new boundary. The first five
raw draws already contain two Ts and the player can carry only one
through to the sixth action. Any route to this motif on that visible
supply therefore spends a T during setup. The entire 430-lock path
including the original reset prefix passed the independent key and
score checks.

An independent extension check committed the factual double first and
then exhaustively tried two immediate preserving clears using pieces
visible before the double. Among the 454 anchors with two scheduled
locks remaining, 65 can clear immediately and one can clear twice,
but that witness earns zero multiplier attack. In 221 of those 454
the post-double stock can even fund two single lines after adding the
next two pieces. The three-lock witness from seed 266817941 at lock 104
earns seven generated and three payable credits, leaves 14 cells, and
passes the real keys from reset.

The earlier [build-first study](../retro-fallback-combos.md) queried
ordinary fallback roots for any qualifying difficult clear sequence.
This census instead freezes natural T-spin geometry and measures
how often its recorded predecessor stock or existing cavity can be
used to charge it. The tests cover these matched envelopes and exact
short cavity paths. Longer builds and T-spin cavities created from
different live roots are outside this measurement.

## Reproduction

[Runner](natural_spin_charge.py) · [Census and verified keys](natural_spin_charge01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/natural_spin_charge.py" \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_retile_closed2649_long512_08.json" \
  /tmp/qtris-natural-spin-charge.json
```
