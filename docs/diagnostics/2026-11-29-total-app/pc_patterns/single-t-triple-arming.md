# Arming the six-lock single-T combo from real boards

The single-T burst has executable keys when started on its prepared
geometry. No clear-free setup reached any tested burst geometry and
lawful burst supply together. Across 4,870 archived mature starts,
the transformed and guided catalogs yielded 455 exact static
inventory classes. Every corresponding native search exhausted.
One guided geometry passed the reset inventory bound. Its setup
exhausted across every lawful draw order in that class, including
all 95 sampled seeds that could also feed its burst.

## Public state and material

The burst plays five difficult non-T singles and one full T-spin
triple. At a payable bank and no incoming combo it generates
19 attack, grows the payable bank by six, and spends 56 board
cells. Fourteen nonclears would replace that material. The resulting
25 credits in 20 locks is conditional on executable setup and refill.

The existing development, replication and 512-lock closed2649
traces supplied 989, 982 and 2,899 mature snapshots respectively.
Each had occupied hold and combo −1. A clear-free setup can only
add cells, so every initial occupied cell must lie in the target.
The mature setup cap was 14 locks. The exact inventory test checks
both empty and occupied ending hold for clear-free resets.

The inventory calculation fixes the six pieces visible at each
archived root. Complete unseen bags contribute exactly one of each
piece. The remaining phase contributes each subset of the correct
size and carries its corresponding remainder into the burst.
Each candidate ending hold consumes one copy of its type.
Every connected region of the setup gap must have area divisible
by four, and the remaining stock must tile it exactly. The burst
word must fit the ending hold and bag phase, including any pieces
still visible from the original observation.

The screen leaves the order of setup pieces and their motion
unconstrained. Positive classes then use native keys, with the
original six fixed and a search over lawful draws after them.
The resulting search permits hypothetical future knowledge and
can certify a physical route on one tape. The entire archived
prefix, setup and burst would replay from empty for any found route.

## Exact results

| Geometry catalog | Boards | Reset component pass | Reset classes with cover and word | Mature board pairs with cover and word | Mature native classes exhausted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original miner | 639 | 4 | 0 | 0 | 0 |
| Real-key verified translations and reflections | 3,722 | 30 | 0 | 20 | 24 |
| Balanced refill guide | 2 | 2 | 0 | 3 | 7 |
| Variance refill guide | 17 | 17 | 1 | 159 | 424 |

The 20 transformed pairs were distributed 7, 2 and 11 across the
three panels. They needed 13 or 14 setup locks. Their native
searches exhausted within 17 expanded states per class. The
variance guide improved the component and inventory screen, with
25, 31 and 103 pairs. Its 424 searches used 5,293 states in total
and at most 245 each. No search reached the 4,000-node cap.

As a separate fixed-tape test, the transformed catalog generated
5,627,580 subset-compatible tape instances. Every root kept its
factual six and used the original tape plus three new compatible
continuations. Of the 19,584 instances that could feed a burst word,
zero passed the exact material cover. In 28 fixed reset seeds over
the same catalog, 257 of 104,216 seed–board pairs could feed a
burst word and zero could also cover the setup geometry.

The single variance-guide reset class requires 15 no-clear locks,
16 draws, S in hold and ending bag mask 91. Of 100,000
deterministically sampled genuine reset seeds, 4,800 had the required
setup inventory and 95 also supported the required burst word.
Native setup search exhausted all 95 orders in 948 expanded states
total. A separate exact native search allowed every raw draw from
the two full bags and last partial bag. It included two-draw
empty-hold actions and checked the board, hold, piece counts, and
ending phase. It exhausted the class after 289 expanded states.
The Python and C static-cover checks produced identical results.

The connected-component results explain why changing the piece word
alone did little for the original miner. The guided catalog fixes that
static property far more often, and the next losses occur in placement
order and legal reach under the displayed stream.

## Reproduction

[Full receipts](single_t_triple_arming01.json.gz) ·
[Transformed geometry input](single_t_transformed_arming01.json.gz) ·
[Inventory screen](single_t_triple_inventory.py) ·
[Mature joint search](single_t_triple_joint.py) ·
[Seeded reset search](single_t_triple_reset.py) ·
[All-order reset search](single_t_reset_joint_order.py) ·
[Reset order receipt](single_t_reset_joint_order01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
mkdir -p "$B"
test -f "$B/single_t_transformed01.json" ||
  gzip -dc "$P/single_t_transformed_arming01.json.gz" > "$B/single_t_transformed01.json"
refs=("$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" \
  "$D/public_finish_retile_closed2649_long512_08.json")
uv run --no-sync python "$P/single_t_triple_arming.py" \
  "$B/single_t_transformed01.json" /tmp/t-arming-tapes.json "${refs[@]}"
uv run --no-sync python "$P/single_t_triple_inventory.py" \
  "$B/single_t_transformed01.json" /tmp/t-arming-inventory.json "${refs[@]}"
uv run --no-sync python "$P/single_t_triple_joint.py" \
  "$B/single_t_transformed01.json" /tmp/t-arming-inventory.json \
  /tmp/t-arming-native.json "${refs[@]}"
uv run --no-sync python "$P/single_t_triple_inventory.py" \
  "$B/single_t_guided_variance01.json" /tmp/t-arming-guided.json "${refs[@]}"
uv run --no-sync python "$P/single_t_triple_reset.py" \
  "$B/single_t_guided_variance01.json" /tmp/t-arming-guided.json /tmp/t-armed-resets.json
```
