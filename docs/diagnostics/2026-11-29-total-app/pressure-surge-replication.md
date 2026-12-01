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

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=-1 taskset -c 13 uv run --no-sync python "$D/pressure_surge_replication.py" \
  prepare "$D" "$B/pressure_surge_replication_source01.json" "$B/pressure_surge_replication_sample01.npz"
```
