# Matching pressure continuations on every real 512-lock activation

The fresh 512-lock panel executed four emergency spends. At each
lock the live trace retained the exact ordinary preserving keys and
the H24 forecast before replacing that action. All four preserve and
spend pairs have 48 scheduled locks remaining at their original caps.
The test includes every played activation regardless of the observed
game outcome. These positions are distinct from the earlier offline
surge cohorts.

Each pair begins at the same reconstructed public state. The preserve
arm forces the recorded would-be action and the spend arm forces the
action that was played. Both then use the selected closed2649 GPU
hybrid with the emergency override disabled, including its ordinary
deadline and pending-packet search. The eight future worlds per root
share piece draws and pressure events within each pair. A new seed
domain, `qtris-emergency-surge-activated512-v1`, samples unrevealed bag
order and future arrivals. No future from the original game is reused
for the branch.

The CPU preparation checked 848 prefix locks through the scalar ledger
and matched environment, all four factual spend keys and all eight
first-action keys. Both world constructors agreed on all 32 future
piece and pressure sequences. Each source had zero pending packets
and the same exact first visible pieces in both arms. H24 and H48
survival, realized attack, payable bank and censoring are compared
within each root. The four public positions are the independent units
of support.
[From-reset panel](pressure-surge-live512.md) ·
[Frozen cohort](pressure_surge_activated_cohort01.json) ·
[Frozen worlds](pressure_surge_activated_worlds01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_activated.py" \
  prepare "$D/pressure_surge_live512_08.json" "$D/pressure_surge_live512_08_verified.json" \
  "$B/pressure_surge_activated_source01.json" "$D/pressure_surge_activated_cohort01.json" \
  "$D/pressure_surge_activated_worlds01.json"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/pressure_surge_activated.py" \
  run "$B/pressure_surge_activated_source01.json" "$D/pressure_surge_activated_cohort01.json" \
  "$D/pressure_surge_activated_worlds01.json" "$D/pressure_surge_activated_forks48_01.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_activated.py" \
  verify "$B/pressure_surge_activated_source01.json" "$D/pressure_surge_activated_cohort01.json" \
  "$D/pressure_surge_activated_worlds01.json" "$D/pressure_surge_activated_forks48_01.json" \
  "$D/pressure_surge_activated_forks48_verified01.json"
```
