# Independent screen for the early surge rule

The two previous selected closed2649 packet-pressure panels provide 16
source seeds disjoint from the original surge experiment. Their receipts
pin the same selected checkpoint and the same 15% chance of a uniform
one-to-four-row arrival. The CPU screen starts with every played lock on
their selected episodes.

| Panel | Played locks | Base eligible | Safe spend | Geometry qualified |
| --- | ---: | ---: | ---: | ---: |
| dev08 | 1,322 | 798 | 609 | 112 |
| rep08 | 1,495 | 856 | 647 | 132 |
| Total | 2,817 | 1,654 | 1,256 | 244 |

Base eligibility requires an ordinary decision, a payable bank, zero
queued rows and 32 locks available under the scheduled cap. The spend
must survive, finish at least two rows lower than every surviving
preserve, and leave no more holes than the executed preserve. The rule
ranks spends by resulting height, holes and shortest canonical key.
The CPU scan froze the 244 chosen-action tensor rows before evaluating
their risk. Independent native enumeration and scalar movement verified
both first actions and the geometry cutoff at every candidate root.
The frozen tensor archive has SHA-256
`761b6ae94fbdda7d118fc55c0d4785001ac174a31ef5c8abff333c3286eacbbc`.

The selected H24 death forecast must reach 40%. Among roots passing
that threshold, the original hash rule retains one per seed. The
screen uses only public observations and recorded first keys. All later
outcomes stay outside selection. Follow-up trials use eight lawful
common bag and pressure worlds per root, with a new fixed domain
`qtris-emergency-surge-replication-v1`.
[Original rule and single-root trial](pressure_surge_screen_plan.md)

## Frozen cohort

Four sites passed the H24 threshold, all on the replication panel.
Three distinct seeds supplied one site apiece under the frozen hash
rule. The panel has 24 common worlds across three independent source
positions. The qualifying forecasts ranged from 41.1% to 57.0%. Both
world constructors agreed on every piece draw, pressure arrival and
public residual bag across all 24 worlds.

| Seed | 1-based lock | Chosen H24 | After height, preserve → spend | Holes, preserve → spend | Bank spent | First spend attack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1988729525 | 134 | 57.0% | 23 → 21 | 17 → 17 | 33 | 35 |
| 1145745874 | 37 | 41.1% | 23 → 20 | 13 → 13 | 5 | 8 |
| 262819406 | 108 | 45.1% | 24 → 18 | 14 → 13 | 26 | 29 |

## Matched continuation

Each pair starts from the replayed public position and uses the same
lawful future draws and arrivals. The first lock executes the original
preserve or the screened spend. Both arms then resume the selected
closed2649 packet-pressure controller. All 24 pairs resolved at H24,
H32 and H48. Each source root had 48 scheduled locks available.

| Seed and lock | H24 survivors | H24 generated | H24 payable bank | H48 survivors | H48 generated | H48 payable bank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1988729525 / 134 | 4 → 4 | 293 → 362 | 0 → 9 | 3 → 2 | 372 → 417 | 20 → 21 |
| 1145745874 / 37 | 7 → 6 | 168 → 149 | 60 → 11 | 5 → 5 | 300 → 274 | 99 → 49 |
| 262819406 / 108 | 3 → 7 | 110 → 336 | 31 → 13 | 1 → 7 | 156 → 478 | 0 → 55 |
| All 24 pairs | 14 → 17 | 571 → 847 | 91 → 33 | 9 → 14 | 828 → 1,169 | 119 → 125 |

Arrows give preserve → spend. Generated attack includes bank already
released as surge during play, including 512 from the 24 forced first
spends. The payable bank column values remaining bank only for runs
alive at that endpoint. H32 survival rose from 10 to 14 of 24. At H48,
eight worlds survived only with the spend and three survived only with
the preserve. The arms played 684 and 868 locks, respectively. They had
17 and 11 further breaks and zero perfect clears.

The six-row reduction supplied the entire increase in played locks and
six additional H48 survivors. The other roots yielded one fewer survivor
in total. Three independent public positions give mixed evidence for the
frozen two-row rule, so the experiment leaves the default unchanged.

The independent scalar ledger and matched environment checked 4,416
historical prefix locks and 1,552 continuation locks, including every
forced move, arrival, cancellation and push. The worst serialized
decision took 94.89 ms. There were zero deadline or no-key censors.
[Scored cohort](pressure_surge_replication_cohort01.json) ·
[Frozen worlds](pressure_surge_replication_worlds01.json) ·
[Played continuations](pressure_surge_replication_forks48_01.json) ·
[Independent ledger](pressure_surge_replication_forks48_verified01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Recreate the source checks when starting from a clean checkout.
for panel in dev08 rep08; do
  CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pc_patterns/public_pressure_verify.py" \
    "$D/public_finish_retile_closed2649_pressure15_packets_${panel}.json" \
    "$D/public_finish_retile_closed2649_${panel}.json" \
    "$D/public_finish_retile_closed2649_pressure15_packets_${panel}_verified.json"
done
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_replication.py" \
  prepare "$D" "$B/pressure_surge_replication_source01.json" "$B/pressure_surge_replication_sample01.npz"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/pressure_surge_replication.py" \
  score "$B/pressure_surge_replication_sample01.npz" "$D/pressure_surge_replication_curves01.npz" \
  "$D/pressure_surge_replication_cohort01.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_replication.py" \
  worlds "$B/pressure_surge_replication_source01.json" "$D/pressure_surge_replication_cohort01.json" \
  "$D/pressure_surge_replication_worlds01.json"
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 taskset -c 0-7 uv run --no-sync python "$D/pressure_surge_replication.py" \
  run "$B/pressure_surge_replication_source01.json" "$D/pressure_surge_replication_cohort01.json" \
  "$D/pressure_surge_replication_worlds01.json" "$D/pressure_surge_replication_forks48_01.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_replication.py" \
  verify "$B/pressure_surge_replication_source01.json" "$D/pressure_surge_replication_cohort01.json" \
  "$D/pressure_surge_replication_worlds01.json" "$D/pressure_surge_replication_forks48_01.json" \
  "$B/pressure_surge_replication_sample01.npz" "$D/pressure_surge_replication_curves01.npz" \
  "$D/pressure_surge_replication_forks48_verified01.json"
```
