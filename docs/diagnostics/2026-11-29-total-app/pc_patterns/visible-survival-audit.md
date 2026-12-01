# Six visible locks before a zero-garbage death

The release solver certified that every six-lock survivor before lock 187 on seed 465936900 must spend the bank on its first lock. The independently obtained route and the native witness used the same six key sequences. Its ordinary triple generated 41 attack and moved the bank from 38 to −1. Five further nonclears survived through lock 192. The final stack was 25 rows high with 28 enclosed cells.

## Enumeration and replay

The proof uses the active piece, occupied hold, and five previews from the root. Hold exchanges two pieces and advances the displayed raw sequence by one lock. Holding an identical piece keeps the same state and consumes a key, so its outcomes are included in the no-hold branch. The native search caps each placement at 15 keys, including the hard drop and any hold. Its first pass allows any later clear after a preserving first move. Only after exhaustive failure of that pass does it search for a bank-spending first move followed by five locks with no further break. The solver clears its memo table between passes. Each entry compares the complete board, hold, bank, combo, and depth after selecting a hash bucket.

The audit uses a separate scalar BFS over the reachable piece position, orientation, and last rotation and kick provenance. It compares the full set of cell footprints and spin classifications to the native enumerator for each explored board, piece, and hold branch. It interprets native keys independently and uses scalar attack and flood-fill survival checks for each edge. At lock 187 it matched 4,805 enumerated footprint and spin classes across 1,039 distinct board, piece, and hold-branch queries. The scalar route search stored 524 states across its two passes. `zero_visible_rescue.py` separately found no route with a preserving first move, even with unrestricted later clears, and found a survivor when any first move was allowed.

The original 192-lock episode replayed through the game core and scalar key interpreter. The alternative replay used its identical 186-lock prefix and then the six certified keys. Both replay implementations agreed with the native afterboards, hold, attack, submitted score counters, and survival. The seed stream is used only for this playback check. The solver reads six already public pieces. This is a certificate through lock 192 from that root, without a forecast of later survival.

## Census and bounds

The tested 32 observations at height 19 or above came from one experimental surplus episode. For comparison, independently replay the highest settled observation with six archived locks remaining from each of the 24 original closed2649 development, replication, and long games. Heights on those reference observations range from five to 11.

| Public root group | First move can keep B2B | Must spend now, one-break witness | No six-lock survivor |
| --- | ---: | ---: | ---: |
| Original closed2649, highest observation per seed | 24 | 0 | 0 |
| Experimental surplus, height 19 or above | 26 | 1 | 5 |

The 26 earlier high-stack roots have six-lock preserving substrings in the verified original trajectory. At locks 188–192 the scalar search also exhausted unrestricted clears and first actions. Those five roots offer no six-lock route even if repeated breaks are allowed. The general native status 1 means no eligible rescue and by itself does not establish that unrestricted survival is impossible.

On one CPU core, 30 warm calls at lock 187 with an 18 ms budget each certified the same 9,394-edge route search. Median wall time was 7.95 ms and maximum was 9.79 ms. A 10 ms trial certified it, while trials capped at 5 ms or 9,393 candidate edges abstained. The one-microsecond budget abstained on all 20 attempts. Release input validation rejected impossible height and spawn states, empty hold, NaN and infinite deadlines, and a root with 50 enclosed cells under a 49-cell limit. The same root was allowed under a 50-cell limit. An overhang with 84 empty column positions below occupied cells and no flood-enclosed holes was also allowed. The finite-budget results describe the standalone kernel, with live controller timing measured separately.

## Live activation

The closed2649 live profile enables the guard when the caller certifies a zero-garbage episode. Pressure and trace-driven games leave it disabled. A query needs an exactly reconstructed board at least 19 rows high, an active payable bank, occupied hold, and enough remaining room in a finite episode for the six locks. The planner uses the fallback's hole limit. It checks each certified outcome against the current public candidates before committing its key sequence. Opt-in diagnostic reports retain query status, node counts and time.

Open the regular live profile twice and restore the same 186-lock public prefix. Change only `known_zero_garbage` while both episodes actually have zero incoming. With the guard disabled, the player generated 117, broke no bank and died at lock 192, which forfeited its terminal bank. Maximum serialized time over the six live decisions was 81.61 ms. With the guard enabled, the normal runtime compiled the same checked ELF, played all six certified moves and survived to the cap. It generated 158, paid out the bank once and ended with no payable bank. The native query took 12.56 ms and the slowest serialized key took 13.80 ms. Independent scalar and environment replay checked both full 192-key streams. [Matched live receipt](../visible_survival_live_profile_follow01.json).

The separate 16-game from-reset run with the guard and original closed2649 planner earned 2,434 generated plus 787 payable over 3,072 locks, or 1.04850 total APP. All 16 survived without a break or deadline miss, and the longest serialized decision took 88.93 ms. One seed presented 16 high, mature roots with occupied hold, reaching height 26. Offline release queries classify all 16 as able to keep the bank on the first move. The archived run made zero rescue moves. It used the earlier episode-boundary behavior that allowed a query in the last five locks. The current production guard skips those queries. [Raw panel](../public_finish_closed2649_visible_survival16.json) · [Independent receipt](../public_finish_closed2649_visible_survival16_verified.json).

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
B=build/pc10-research
gcc -O3 -std=c99 -fopenmp -shared -fPIC "$P/visible_survival.c" \
  tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/visible_survival_release.so"
CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python "$P/visible_survival_audit.py" \
  "$B/visible_survival_release.so" "$D/public_finish_retile_closed2649_surplus_dev08.json" \
  "$B/visible_survival_audit_repeat.json" "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_rep08.json" "$D/public_finish_retile_closed2649_long512_08.json"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python "$D/visible_survival_follow.py" \
  "$D/public_finish_retile_closed2649_surplus_dev08.json" "$B/visible_survival_live_repeat.json"
```

[C solver](visible_survival.c) · [Scalar comparison](visible_survival_audit.py) · [Release receipt](visible_survival_release_audit01.json).
