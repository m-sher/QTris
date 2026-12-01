# Paired live validation of fallback finish polishing

Eight fresh reset seeds were derived and frozen before gameplay.
They are disjoint from 88 earlier seeds checked at registration.
The same current selected checkpoint, closed2649 planner, 256
simulations and 16 leaves serve both arms. The packaged live
checkpoint and the named evaluation checkpoint have byte-identical
weights, index and objective files. The run alternates which arm
goes first, starting with the default. Each game has zero incoming
garbage and a cap of 512 locks.
[Registered plan](live_finish_polish512_08_plan.json)

The timer includes the full choice and key serialization. Both
arms retain the original 100 ms deadline. The opt-in goes through
the ordinary public finisher with its native time budget. Each
native query records its stage, budget, status and time. Accepted
updates retain the finish entry and the lock at which they were
chosen. The study checks reach and regression under live timing.
It leaves the selected default in place.

## Results

| Arm | Completed | Realized attack | Payable bank | APP | Longest decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 8/8 | 3,302 | 1,078 | 1.06934 | 94.56 ms |
| Polish | 8/8 | 3,258 | 1,078 | 1.05859 | 94.17 ms |

All 16 games survived without breaks, censors or deadline misses.
Independent scalar scoring and real-key replay checked all 8,192
locks. The paired difference was −44 credits, or −0.01074 APP,
with an exact paired-seed bootstrap 95% interval of
[−0.03125, +0.01074].

The option opened 179 native queries, with 46 deadlines,
130 below the target and three certified results. One certified
result was accepted. On seed 1355269698, the six-lock finish
began at lock 425 and improved at 426, adding one realized
attack and one bank credit to the planned route. It completed
with 12 local credits. The accepted native query took 1.45 ms.
The fully serialized decision at that lock took 4.84 ms.

Pair trajectories first differed at locks 110–445. The sole pair
with an accepted replacement already differed at lock 141,
before the changed finish. The remaining pairs never accepted
a replacement. These early differences and the wide interval
limit what this eight-seed regression establishes about overall
score. The default stays in place.
[Live receipt](live_finish_polish512_08.json.gz) · [Independent verification](live_finish_polish512_08_verified.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
PLAN="$D/live_finish_polish512_08_plan.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/live_finish_polish.py" "$PLAN" --live "$B/live_finish_polish_repeat.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 9 uv run --no-sync python "$D/live_finish_polish.py" "$PLAN" --verify "$B/live_finish_polish_repeat.json" "$B/live_finish_polish_repeat_verified.json"
```
