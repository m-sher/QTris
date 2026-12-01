# From-reset emergency surge pilot

Eight fresh seeds run both the selected closed2649 controller and the
same controller with the frozen emergency surge rule enabled. Both
arms start at reset with 192 scheduled locks and matched 15% uniform
one-to-four-row pressure. The plan hashes the selected checkpoint and
the prior seed panels. The arm order alternates by seed. Each arm has
an independent controller reset and uses the default timing and search
settings, with a 100 ms limit through key serialization.

The override runs only after an ordinary current-root attention or
MCTS choice. It requires a known board, no pending garbage, a bank of
at least four and the chosen action's raw H24 death forecast at least
40%. It considers exact safe spends that finish at least two rows
below every safe preserve and leave no more holes than the chosen
preserve. The tie order is height, holes, key count then canonical keys.
The worker sends the current root forecast through its own mailbox.
The controller has up to 1 ms within its existing decision deadline to
check geometry, and commits the final choice once. It uses no remaining
episode-length condition and adds no inference calls.

The controlled smoke reconstructs four previously audited positions
with their observed prefixes. It makes the factual preserving action
the attention prior, reads its real current H24 forecast and replays
the override keys. All four packed inputs and chosen slots matched the
frozen audit. The live risk values were 0.72906, 0.57042, 0.41136 and
0.45037. Batch-size numerical drift at most 0.000454 left every root
above threshold. Each spend reproduced the exact archived keys and
attack within 7.32 to 8.38 ms through serialization. Those four locks
are separate from the fresh panel.
The pilot scores all eight seeds as registered and reports activations,
matched arrivals, survival, death, censors, timing, generated attack
and payable bank. Death forfeits the bank. A deadline or no-key stop
censors the horizon total. A root's immediate bank spend counts in
generated attack and reduces the remaining bank.

The primary rule retains the original two-row requirement. The prior
three-root comparison concentrated the survival improvement in one
position; the six-row observation remains exploratory.
[Independent fork replication](pressure-surge-replication.md) ·
[Frozen live plan](pressure_surge_live192_plan01.json)

## Fresh 192-lock results

| Measure | Selected control | Opt-in |
| --- | ---: | ---: |
| Survived / died / censored | 8 / 0 / 0 | 8 / 0 / 0 |
| Played / scheduled locks | 1,536 / 1,536 | 1,536 / 1,536 |
| Generated attack | 1,516 | 1,543 |
| Payable terminal bank | 310 | 341 |
| Total APP, played and scheduled denominators | 1.18880 | 1.22656 |
| Breaks / realized surge attack | 6 / 101 | 3 / 84 |
| Emergency-rule activations | 0 | 0 |
| Serialized p95 / maximum | 82.84 / 84.72 ms | 82.87 / 88.16 ms |

The independent replay checked all 3,072 keys and 1,536 shared arrivals.
Neither arm missed the deadline. Both played different ordinary
placements on all eight seed pairs, with first physical differences
between locks 3 and 186. The opt-in arm's 58 extra credits reflect
the two timed realizations of ordinary play. The experiment exercised
no live intervention and therefore measured no effect of spending.

A post-run CPU geometry scan found 133 qualifying spend geometries
among the control's 1,050 eligible exact public positions and 158 among
the opt-in arm's 1,084. The highest chosen afterstate at those opt-in
roots was 19 rows. The run retained risk readings for actual overrides,
so the logs cannot split abstentions by forecast and timing.

The 1.22656 result established a record for these eight matched
seeds. The archived representative is seed `308519511`, with 192
generated attack plus 58 payable bank in 192 locks. Its individual
score of 1.30208 leaves the existing 1.33854 individual pressure record
in place.
[Played panel](pressure_surge_live192_08.json) ·
[Independent keys](pressure_surge_live192_08_verified.json) ·
[Pressure cohort replay](../../../src/qtris/demo/best_replays/747854e864917c2234f548d2.json.gz)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_live.py" \
  prove "$D/pressure_surge_live_known_roots01.json"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/pressure_surge_live.py" \
  run "$D/pressure_surge_live192_plan01.json" "$D/pressure_surge_live192_08.json" \
  "$D/pressure_surge_live_smoke01.json"
git show "092afd2:$D/pressure_surge_live.py" >build/pc10-research/pressure_surge_live192_runner.py
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_live.py" \
  verify "$D/pressure_surge_live192_plan01.json" "$D/pressure_surge_live192_08.json" \
  "$D/pressure_surge_live192_08_verified.json" \
  --runner-source build/pc10-research/pressure_surge_live192_runner.py
```
