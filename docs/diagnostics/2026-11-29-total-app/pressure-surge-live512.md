# Fresh 512-lock packet-pressure confirmation

Eight newly registered seeds pair selected closed2649 with the same
controller and the original emergency-surge diagnostic enabled. Each arm
restarts the real game and planner. The 512-lock horizon, 15% uniform
one-to-four-row pressure and 100 ms end-to-end key deadline are fixed.
The two arms share each seed's piece and pressure streams. Arm order
alternates and the plan excludes the earlier pressure and registered
zero-pressure cohorts. It uses the same selected checkpoint and the
unchanged two-row, 40% H24 public intervention rule.

The 192-lock pilot had eight survivors per arm and zero interventions.
Its ordinary decisions varied between timed runs. This independent
long panel tests pressure durability and measures how often the opt-in
actually spends. It retains all original deaths and censors, and
reports generated attack, payable bank, played and scheduled locks,
serialized timing, and every verified activation. Death forfeits the
bank. A deadline or no-key stop censors horizon credit. An arm with
zero activations provides data on ordinary pressured play, with no
causal test of the emergency spend.
[192-lock results](pressure-surge-live.md) ·
[Frozen long plan](pressure_surge_live512_plan01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_live.py" \
  plan "$D/pressure_surge_live512_plan01.json" --cap 512
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/pressure_surge_live.py" \
  run "$D/pressure_surge_live512_plan01.json" "$D/pressure_surge_live512_08.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_live.py" \
  verify "$D/pressure_surge_live512_plan01.json" "$D/pressure_surge_live512_08.json" \
  "$D/pressure_surge_live512_08_verified.json"
```
