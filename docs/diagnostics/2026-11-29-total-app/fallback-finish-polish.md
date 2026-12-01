# Optional higher-credit fallback finishes

`open_live_pc10(..., polish_finish=True)` gives an ordinary committed
fallback finish a bounded chance to improve its remaining route.
The default remains off.

The finisher first validates the incumbent first action against the
public observation. It then asks its existing solver for at least one
more credit over the remaining locks. The alternate must reach the
same empty handoff at the same lock with the same held piece, at least
the original generated attack, bank and combo, and a nondecreasing
bank throughout. The alternate must also match its own exact first
key buffer to a live admitted action. An unavailable or invalid
alternate leaves the validated incumbent in place.

Each optional search gets up to 4 ms inside the existing finisher
deadline, with 1 ms reserved for validating and matching its result.
Accepted replacements add their realized-attack and bank gains to
the original event credit. A later replacement can update the same
event again. The bookkeeping retains the original entry, length and
played count.
[Source study](pc_patterns/polish_finishes01.json)

## CPU verification

The seven targeted committed finish paths improved by 17 credits
in total, of which 12 were generated attack and five were bank.
Five routes reproduced the improvement from a fresh native
commitment at the entry lock. One continued route gained another
two credits on the following lock. The patched default and the
previous implementation emitted the same keys and event records
on all seven archived routes and matched on the five fresh entries.

Real-key replay checked 37 alternate locks and preserved every
empty handoff and held piece without a bank break. The actual
4 ms native timeout at seed 791226076, lock 135, kept the original
route. Budget exhaustion before opening a probe, an expired result,
malformed and early-empty plans, and the alternate first-key
mismatch also left the incumbent in place.

Verification measures from a collected public position through key
serialization and uses the archived strict native library. The
longest fresh entry took 7.10 ms including the original search. The
longest check on an already committed suffix took 4.43 ms. The final
verification uses metadata adapters for the environment and leaves
TensorFlow unloaded. Full-game APP and end-to-end controller timing
remain unmeasured.
[Verification receipt](fallback_finish_polish01_verified.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
git show "f28f011:$D/fallback_finish.py" > "$B/fallback_finish_pre_polish.py"
taskset -c 9 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/verify_finish_polish.py" "$B/fallback_finish_pre_polish.py" "$B/fallback_finish_polish_repeat.json"
```
