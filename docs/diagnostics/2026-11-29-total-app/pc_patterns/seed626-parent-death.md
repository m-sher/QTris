# Zero-pressure death on seed 626294333

The selected checkpoint died at lock 133 with 57 realized attack and a
forfeited bank of 24. The credit-weighted checkpoint completed 512 locks
with 428 realized and 135 payable. Both recorded trajectories had zero
bank breaks and zero deadline misses. The audit independently replayed
all 645 locks against the scalar rules and the game core. This is the
original fresh-panel pairing. Repeated timed runs on the same seed
followed different paths and both checkpoints died in at least one run.
[Original gameplay](../live_fork_weighted_fresh512_08.json) · [Matched repeat](../live-fork-survival-replication.md)

## The first divergence

Both checkpoints reached lock 30 on the same 5-high board without
enclosed holes, holding Z and with bank 7. Both used MCTS, placed the
held Z, stored T and generated zero attack. The selected keys
`1 5 6 10` left height 5 and one hole. The weighted keys `1 7 10` left
height 8 and zero holes. Both choices had a B2B-preserving continuation
through all six public locks. The weighted trajectory next cleared on
lock 32 and the selected trajectory on lock 33.

The selected trajectory last cleared at lock 99 and reached height 22
after lock 108. Its enclosed holes climbed from 3 to 26 on lock 130.
The weighted trajectory was 5-high and had bank 34 after lock 133.
These are trajectory comparisons. The replay never forces the two
lock-30 actions under a common continuation controller.

## When survival through lock 133 became impossible

The table exhausts choices along the original path where stated, using
the actual draw tape for the specified horizon. The rows for locks
125–127 give an offline upper bound that grants later draws early.

| Root | Horizon | Force the recorded first move | Allow any first move |
| --- | --- | --- | --- |
| 125 | Nine locks | A route survives with a later bank break. All-preserving continuations exhaust. | A preserving route survives. |
| 126 | Eight locks | No route survives, even allowing breaks and relaxing the suffix hole cap. | A route survives with a break. All-preserving continuations exhaust. |
| 127 | Seven locks | No route survives on the actual seventh draw S. | No route survives on S. |
| 128 | Six locks | No route survives. | No route survives, even allowing breaks and 400 enclosed holes. |

The lock-125 preserving witness starts with `2 10`, clears zero rows
and finishes at height 29 with 44 holes and bank 24. An adaptive search
rejected both this first action and the recorded first action for
universal preserving survival through all lawful next three reveals.
That test covers these two first actions.

At lock 126, `4 10` clears an ordinary single and immediately pays the
bank of 24 as part of 25 realized attack. The next revealed piece is
the inferable final J of the current bag. After the same second move
`1 2 10`, each of the seven possible first pieces from the new bag
then has its own six-lock continuation. All seven were replayed with
real keys and end at height 23–27 without another break. The separate
factual-tape cashing witness ends at height 27 with 26 holes. Because S
is lawful and excludes every
all-preserving route, the player could in principle certify that
guaranteeing the eight-lock horizon requires allowing a bank break.
The positive adaptive search took 78 ms in isolation (62,666 native
visits). This excludes the separate negative search across preserving
actions, the stock controller, and full decision serialization.

At lock 127 the next reveal starts a fresh bag. For each of the 11
nonfatal physical first choices, the audit tested all seven lawful
reveals with up to 400 holes and unrestricted cashing after the first
move. Only two choices support any reveal, including the recorded
choice. Both support I, J, L, T and Z, with ten legal witnesses
independently replayed. All choices fail on O and S, so the failure on
S was already forced at lock 127. The player only saw S after that
move. At lock 128, all six pieces through lock 133 were visible.
The unrestricted search completed 199,541 candidate visits with the
real hole cap and 200,169 with the relaxed cap. The latter took about
235 ms on one core. At the final lock, scalar and native reachability
agreed on four physical choices. Each occupied spawn cells with height
31 and 26–31 holes.

## A modest public recovery

From lock 124, the search chose `4 3 10` and five further locks using
only the active piece, hold and the five previews. It found a
B2B-preserving difficult single in roughly 3 ms of native search. By
lock 129 this path earned one attack, gained one bank credit, and
ended at height 25 with six holes. The factual route earned zero,
kept bank 24, and ended at height 27 with three holes. Both routes
were replayed. At the resulting lock-130 alternative root, the newly
visible six-lock preserving search exhausted after eight visits. The
six-lock objective could certify a modest clear while leaving an
untenable board on this continuation.

The immediate forced-loss guard comes too late on this trace. Cashing
at lock 126 provides an eight-lock public survival guarantee on this
board. The alternate lock-125 preserving route is a factual-tape
witness. Full-game survival after an intervention remains unmeasured.
[Machine receipt](seed626_parent_death01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
gcc -O3 -std=c99 -fopenmp -shared -fPIC "$P/chosen_survival.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/chosen_survival.so"
uv run --no-sync python "$P/seed626_parent_death.py" "$D/live_fork_weighted_fresh512_08.json" "$B/chosen_survival.so" "$B/seed626_parent_death_repeat.json"
```
