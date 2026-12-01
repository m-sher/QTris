# Short scoring returns above an untouched base

Five of 4,063 mature fallback roots admitted a five-lock path that
preserved its buried rows, reflected only the working surface, and
earned six credits at equal stock. One fixed five-lock plan also had a
following six-credit return to the starting board in one of 84 lawful
reveal orders. Two templates transferred to other natural buried bases
when the later pieces were resampled. The recorded peer supplies gave
no transfer.

## Complete removal and partial returns

The earlier [surface study](retro-surface-returns.md) asked to return
to the same full board, to a full-board reflection, or to a fixed shelf.
For this test the lower rows form a fixed base. No tetromino can place
a cell into those rows. With no garbage or bottom clears, those rows
retain their exact position and occupancy through all locks. All roots
have payable B2B, occupied hold, a nonempty board, and at least five
scheduled locks. They are ordinary MCTS positions from the two
closed2649 192-lock panels and the independent 512-lock panel.

Five stock-neutral placements require exactly two cleared rows. The
first probe looks for the entire working layer to disappear above the
base before being rebuilt. If the clear happens after `t` placements,
the starting layer must have `20 − 4t` cells. With an occupied working
layer and time to rebuild, this allows 4, 8, 12, or 16 cells and fixes
the seam at lock four, three, two, or one. The ordinary game score
still treats the board as nonempty. The solver prunes when the held and
visible inventory cannot pay six credits or fill the required columns.
Of 1,085 material-compatible cuts, 750 passed the score relaxation.
All 750 exhausted without a six-credit removal of the working layer.

The second probe permits any intermediate top and looks for the
original pattern, shifted or reflected only above the cut, at lock
five. The working region extends up to four rows from the highest
occupied row, leaving at least one nonempty buried row. The candidate
endpoints allow horizontal shifts up to two columns, a one-row vertical
shift, and horizontal reflection. Full-board identity and full-board
reflection are excluded from the candidate set. The endpoint solver
also enforces equal total stock and the 50-hole survival rule.

| Source | Mature roots | Column-compatible endpoints | Exact native queries | Endpoints reached | Earn six credits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development 8 × 192 | 734 | 8,456 | 8,440 | 46 | 0 |
| Replication 8 × 192 | 821 | 9,835 | 9,834 | 36 | 3 |
| Independent 8 × 512 | 2,508 | 29,823 | 29,809 | 185 | 2 |

The other 31 native queries reached the 12 ms per-target cutoff.
Every qualifying path uses a top-only reflection, including four
reflections shifted one column. No pure translation reached six
credits. The five paths generate 24 attack and add six payable bank
credits. Compared with their matched archived five-lock spans, they
generate three fewer and add four fewer bank credits while clearing
four fewer rows. Valuing retained stock at three credits per row makes
the combined difference +5 credits. Four paths gain +1, +2, +1, and
+1 on that measure and one ties. None has a positive raw credit gain
at the same row count. Independent placement and full game-core replay
checked every reported working-layer path from its real reset prefix.
The existing native entry points remain available. Fifty-four archived
identity and reflection queries matched exactly between the original
build, the extended build, and the new entry point using the full board.

## Carrying the pattern through a reveal and across bases

The ten-lock test fixes each of those first five-lock plans using only
its original six visible pieces and hold. It then waits until the
second decision seam to use the next four reveals. A subsequent
five-lock route must keep the same base untouched, return to the full
starting board, and raise the combined score to at least 12 credits.
Of 318 compatible reveal worlds across the five starts, 24 passed both
the score and column checks. All 24 native queries exhausted offline.
Exactly one world, from seed 949150041 at lock 90, succeeds. Its four
reveals are `ZLST`, one of the 84 orders compatible with that
observation. Both legs were independently replayed. Together they
generate eight attack and add four payable credits. The geometry
returns exactly while hold changes from O to I and the bag phase
advances by three. This is a public two-leg witness for the chosen
first route with no proof of a repeatable cycle.

For each five-lock certificate, the peer test keeps every intermediate
top board and the played piece, spin, and row count at each lock.
It translates the sequence into other actual mature observations with
the same starting top shape and a different buried base. There are
135 seed-disjoint donor–peer observations. Thirty can fit the whole
transformed sequence within the walls. Only one recorded public supply
could play its donor's word, and that copy exceeds the wall limit.

An alternative test retains each peer's consumed raw sequence and
reset-to-root keys, then asks whether any legal continuation can
supply the word. Three peers meet the inventory requirement and two
have a full native certificate that pays six credits. Reset playback
verifies both on the changed legal tapes. Their recorded draws stay
outside the demonstrated transfer support.

| Donor seed and lock | Peer seed and lock | Donor base masks | Peer base masks | Generated + payable |
| --- | --- | --- | --- | ---: |
| 949150041 / 90 | 500198114 / 407 | `927` | `735 999` | 4 + 2 |
| 937950368 / 230 | 1438986870 / 416 | `967 899 1015` | `927 911` | 5 + 1 |

These routes establish physical transfer to reachable alternative
bases. All witnesses account for 1,581 independent key checks with
reset prefixes included. The observed rate of qualifying first legs and the scarcity of
second-leg supply leave little leverage toward 1.2 APP in this family.

## Reproduction

[Runner](local_surface_loop.py) · [Native cut-constrained search](surface_return_five.c) ·
[Census and verified keys](local_surface_loop01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
gcc -O3 -std=c99 -fPIC -shared -fopenmp "$P/surface_return_five.c" \
  tetrisenv/TetrisEnv/pathfinder.c -lm -o /tmp/qtris-local-surface-return.so
uv run --no-sync python "$P/local_surface_loop.py" /tmp/qtris-local-surface-loop.json \
  "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json \
  --library /tmp/qtris-local-surface-return.so
```
