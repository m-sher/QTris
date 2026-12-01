# Certified lower-credit return inside a warm PC10

The exact closed2649 solve found three places in 4,096 recorded locks
where lowering the floor inside an active PC10 guaranteed a preserving
empty return despite abort worlds under target 12. On 24 fresh matched
continuations, the switch added 26 perfect clears through 40 locks and
0.375 credit per activation after accounting for terminal material. The
8×512 panel earned 3,355 attack and retained 1,064 payable bank, a gap of
497 credits to 1.2 APP. The observed reach and return give little basis
for spending a timed long panel on this switch.
[Verified reference](../public_finish_retile_closed2649_long512_08_verified.json).

## Decisions the floor can change

All 133 mature empty entry queries had positive target-12 support. Of
these, 17 were bounded searches with exact evidence for the chosen edge.
The 926 active mature queries included 599 with guaranteed completion,
276 with partial completion, and 51 with zero completion. The incumbent
followed all 102 positive-completion choices with zero target-12 support.
It called salvage on 25 of the 51 zero-completion decisions, short repair
on five, and ordinary fallback on the remaining 21. Target 12 uses
completion as its second criterion, so an exact zero-completion answer
rules out a PC continuation through that node at any lower floor. A new
path from such a handoff requires more geometry or another solver.
[Controller](../public_mcts_closed_book.py),
[exact evaluator](retro_bellman_native_v2.cpp).

Prior completion-first play added nine PCs and lost 73 credits on the
matched eight-game 192-lock panel. The surplus objective lost 134 and
died once. An exhaustive re-ranking of the 17 bounded long-panel entry
queries yielded about five expected extra credits after charging 1.2 per
lock. A separate four-lock search from genuine nonempty drought roots
found seven first qualifying bridges with a total of two adjusted credits
on matched recorded tails. The current test changes the follow policy
only where a complete return can be guaranteed at a lower floor.
[Completion and surplus](warm-completion-surplus.md),
[entry re-ranking](warm-deadline-headroom.md),
[drought bridges](retro-drought-approach.md).

## Prospective switch and replay

On the first qualifying decision of an already active warm PC10, require
that the incumbent's exact target-12 action has positive completion mass
and at least one lawful abort world. Use a physically different action
only if it guarantees an empty board at the planned tenth lock with at
least ten total credits in every lawful world. Subtract realized attack
and accrued payable bank from the target when following either arm.
Both arms make the next decision from the board, hold, six visible pieces,
and bag remainder. Tail draws stay hidden until revealed. After the
initial cycle or handoff, both arms use the same exact target-12 book at
new empty boundaries, a bounded native short finisher, and a scalar
preserving fallback on nonempty boards. This isolates the switch in CPU
replays. The original archived live fallback used attention MCTS.

For all 276 partial-completion decisions the exact reference reproduced
the archived key, hold, physical board, score and forecast counts. Floor
10 changed 34 first physical choices and gave a guarantee at three.
Floor 11 certified the same three, count-only sensitivity at floor 9
certified six, and maximizing completion with floor 0 certified seven.
Across the three main roots, the original 12/17 completion mass improved
to 17/17. Two roots came from seed 937950368 at locks 82 and 467, and one
from seed 1608695232 at lock 409. The complete scan and routes are in the
[receipt](retro_warm_follow_floor01.json.gz).

Each root used its actual draw order and eight deterministic unseen
legal tails shared between the arms. All 27 pairs reached H40 with zero
breaks and deaths. QTris key playback independently checked 2,160 fork
locks and 120 archived control locks. The three factual tails happened
to take the incumbent graph's abort branch. On unseen tails, treatment
finished the initial cycle 24/24 times and earned 11–13 credits. The
incumbent finished 17/24 times and earned 9–16 credits on those returns.

| Unseen tails | Extra generated | Extra net bank | Extra credit | Terminal cells | Extra PCs | Extra adjusted credit per pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H10 | 31 | 20 | 51 | −240 | 7 | −0.875 |
| H20 | 103 | 39 | 142 | −510 | 16 | −0.458 |
| H40 | 221 | 70 | 291 | −940 | 26 | +0.375 |

Adjusted credit adds 0.3 per terminal cell. The roots and horizons match
within pairs, so this charges three credits per extra row cleared. Much
of the raw gain comes from trading stored material for immediate credit
against the weaker scalar continuation. At H40, 7 of the 24 unseen
pairs improved adjusted credit, 4 tied, and 13 declined. The seed-cluster
resample spans −0.69 to +2.50 per pair and rests on just two seeds.

On the three actual tapes, the isolated switch earned seven extra
adjusted credits combined at H40 against the matched scalar control.
Compared with the independently verified original live trajectories,
the treatment earned 29 extra realized attack and five extra payable
bank while clearing three more rows. That yields 25 adjusted credits in
120 local locks, about 5% of the reference panel's 497-credit gap. This
comparison uses asymmetric continuations and three incumbent aborts.
Both comparisons measure local return through 40 locks.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
R=build/pc10/8e0234a8ed2213c6a361e603e3bbf6d1a843466565a1a99165f862dddb278158
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
g++ -std=c++17 -O3 -shared -fPIC "$P/retro_bellman_native_v2.cpp" \
  -o "$B/retro_warm_follow_reference.so"
uv run --no-sync python "$P/retro_warm_follow_floor.py" \
  "$D/public_finish_retile_closed2649_long512_08.json" \
  "$D/public_finish_retile_closed2649_long512_08_verified.json" \
  "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
  "$P/retro_retile_closed2649_01.json.gz" \
  "$B/retro_warm_follow_reference.so" "$R/column_pc_repair.so" \
  "$B/retro_warm_follow_floor_recheck.json"
```

The run used one CPU core. Rebuilding the canonical evaluator reproduced
the indexed evaluator's forecasts, key sequences and outcomes. The short
finisher uses an eight-millisecond wall budget, so replay timings can
vary. [Runner](retro_warm_follow_floor.py).
