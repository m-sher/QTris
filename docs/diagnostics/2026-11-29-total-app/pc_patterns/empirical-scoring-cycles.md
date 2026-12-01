# Maximum scoring cycles in observed nonempty placements

The frozen controller's nonempty placement graph has a maximum cycle
mean of **7/6 APP** when boards can join up to reflection and hold,
combo and supply are free. Adding the paired-fit checkpoint's fresh
512-lock placements leaves that maximum unchanged. Adding the selected
parent's placements on those same fresh seeds instead reveals a real
10-lock, 12-credit return to the same board and combo. That return
changes held T to Z. The next ten actual draws cannot supply the same
typed setup again. [Base certificate](empirical_cycle_base01.json.gz),
[paired-fit addition](empirical_cycle_paired_fit01.json.gz),
[selected-parent addition](empirical_cycle_selected01.json.gz).

## Cohort and scores

The frozen base is the two closed2649 eight-seed, 192-lock panels and
its distinct eight-seed, 512-lock panel. Independent scalar and QTris
key replay checked all 7,168 locks, including their source tape,
physical boards, hold and score. The graph admits 6,154 transitions
whose source and destination are both nonempty and whose mature bank
survives unbroken. Each edge carries generated attack plus the change
in payable bank. This counts salvage, repair, ordinary fallback and
nonempty book placements under one physical filter. Boards keep all
40 rows, including blank rows inside or beneath the shape. Horizontal
reflection reverses the 10 columns in each row. In hold-carrying
variants, reflection swaps J with L and S with Z.
[Verified 192-lock panels](../public_finish_retile_closed2649_pooled16_verified.json),
[verified 512-lock panel](../public_finish_retile_closed2649_long512_08_verified.json).

The fresh eight 512-lock seeds are disjoint from all 24 base seeds.
Each arm independently adds its admitted moves to the same frozen
graph. The paired-fit arm adds 3,670 edges and the selected parent adds
3,640. Both arms supplied all 4,096 scheduled locks and independently
verified physical moves. The expanded graphs each contain just one
fresh arm. [Fresh paired trace](../fork_projection_fresh512_08.json),
[fresh replay verification](../fork_projection_fresh512_08_verified.json).

| Joined state | Frozen base | + paired-fit fresh 512 | + selected-parent fresh 512 |
| --- | ---: | ---: | ---: |
| Board, original orientation | 11/10 | 39/35 | **6/5** |
| Board up to reflection | 7/6 | 7/6 | **6/5** |
| Reflected board and combo | 10/9 | 10/9 | **6/5** |
| Reflected board and hold | Acyclic | 97/95 | 17/16 |
| Reflected board, combo and hold | Acyclic | 1 | Acyclic |

## Exact certificates and join audit

Karp's maximum-cycle calculation proposes a rational rate. For rate
`a/d`, the receipt stores an integer potential `P` satisfying
`P[v] − P[u] ≥ d × credit(u,v) − a` for every edge, including parallel
edges. Summing around a directed cycle cancels the potentials, giving
the upper bound. A listed cycle attains it exactly. A topological order
certifies each acyclic graph. The check rebuilds the graph and validates
these proofs directly, without rerunning the optimization. The base
reflected geometry graph has 5,214 nodes and one cyclic component of
3,063 nodes. [Certificate runner](empirical_cycle_certificate.py).

The base reflected witness uses 30 moves from eight seeds, clearing 12
rows and earning 27 realized plus eight bank. It ends on the reflected
starting board. Each original move replays on its factual source. All
13 reflected moves also replay with actual keys, the reflected pieces,
and their source bank and combo. The lifted route has eight mismatched
held-piece joins, four mismatched combo joins and nine mismatched
public queue-and-hold joins, including the wrap. Its concatenated active
word fits no seven-bag phase. The matched-combo witness removes combo
mismatches and still needs mismatched hold and supply. These proofs
bound indefinite repetition of the recorded graph. The sample leaves
new placements, new geometry, and paths through empty boards outside
that bound. The graph can also contain high-scoring finite paths.

## A real ten-lock return and the next bag

The fresh selected-parent maximum comes from seed 1160623388, locks
185–194. All ten placements are contiguous and use the original
orientation. They begin and end with combo 0 and the identical bottom
row mask 222, six occupied cells. The route clears exactly four rows
in two full T-spin doubles, each worth five generated attack plus one
bank increment. It makes no perfect clear. The initial bank was 51.

| Window | Active raw ten | Initial visible six | Remainder after the six | Hold before → after | Generated + bank | Cells before → after |
| --- | --- | --- | --- | --- | ---: | ---: |
| 185–194 | `ILJZOTSLJZ` | `ILJZOT` | `IJLSZ` | T → Z | 10 + 2 | 6 → 6 |
| 195–204 | `ISLTZIOJTL` | `ISLTZI` | `JO` | Z → L | 4 + 2 | 6 → 26 |

The active piece starts at zero-based bag offsets 3 and 6, respectively.
The first window plays `ILJZT / OSLJT`. On the second tape, the actual
held Z plus the ten arrivals leave one J missing from that typed
inventory. Exhausting both hold choices at each lock also rules out
both five-piece stages with a T as the fifth move, even allowing
arbitrary setup order and any synthetic starting hold. The same tape
can support different geometry or a different distribution of clears.
The audit certifies these two fixed typed stages and replays the 20
factual locks. [Repeat check](empirical_cycle_repeat.py),
[repeat receipt](empirical_cycle_repeat01.json).

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/empirical_cycle_certificate.py" \
  "$P/empirical_cycle_base01.json.gz" --verify
uv run --no-sync python "$P/empirical_cycle_certificate.py" \
  "$P/empirical_cycle_paired_fit01.json.gz" --verify \
  --fresh "$D/fork_projection_fresh512_08.json"
uv run --no-sync python "$P/empirical_cycle_certificate.py" \
  "$P/empirical_cycle_selected01.json.gz" --verify \
  --fresh "$D/fork_projection_fresh512_08.json" --arm selected
uv run --no-sync python "$P/empirical_cycle_repeat.py" \
  "$P/empirical_cycle_selected01.json.gz" "$D/fork_projection_fresh512_08.json" \
  build/pc10-research/empirical-cycle-repeat-recheck.json
```
