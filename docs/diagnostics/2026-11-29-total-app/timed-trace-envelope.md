# Same-tape credit ceiling from recorded timed placements

The fixed 54-file archive supplies a hindsight ceiling of **1.21159
APP** on the development seeds at 192 locks. Its ceilings on the
other three cohorts are 1.15365, 1.12500, and 1.10681. The graph
chooses among keys already executed on the same reset tape.
It can switch source traces at matched states using knowledge of the
complete tape and results. It does not search new board transitions
or certify a public rule for choosing the best recorded route.
[Fixed source hashes and keyed witnesses](timed_trace_envelope01.json)

## Fixed archive

| Cohort | Seeds | Scheduled locks | Source runs | Complete preserving paths | Baseline credits | Best whole source credits | Spliced attack + payable bank | Spliced APP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development 192 | 8 | 1,536 | 292 | 287 | 1,693 | 1,810 | 1,436 + 425 | 1.21159 |
| Replication 192 | 8 | 1,536 | 161 | 161 | 1,646 | 1,733 | 1,359 + 413 | 1.15365 |
| Long 512 | 8 | 4,096 | 40 | 40 | 4,419 | 4,568 | 3,498 + 1,110 | 1.12500 |
| Confirmation 512 | 16 | 8,192 | 32 | 32 | 8,899 | 9,021 | 6,864 + 2,203 | 1.10681 |

Each source starts at reset with the same lawful draw sequence.
It supplies transitions up to the first death, B2B decrease or
invalid timing. Admitted recorded times are finite and in
[0, 100] ms. Pressure traces are excluded. The graph requires the
same exact board, raw draw cursor, hold and combo. It preserves the
exact B2B bank below four and joins mature banks at four or higher.
With B2B kept, the payable increment above that threshold depends on
the placement's scoring effect. The witness carries the actual bank
through every join. Its keys retain a terminal hard drop and only
trailing padding. Every selected path replays through the actual
game core, with the same draws and hold, zero deaths and zero
B2B breaks.

An independent backward search reproduced every bound and switch
limit. Game-core replay checked 123,636 admitted source locks and
all 15,360 witness locks. The highest admitted source time was
95.11 ms. The fixed witnesses switch source 91 times, including
64 with a different mature bank at the join. Across 4,600 witness
locks the carried bank differs from that of the original recorded
source. Archived timings describe the original searches.

## Restricting source switches

The first choice of a whole source is free in each switch budget.
Additional switches may require an empty board, an occupied board,
or either. All switch limits use the fixed 54-file archive.

| Cohort | No switches | One at empty | One at occupied | One anywhere | Up to six at empty | Up to six at occupied | Unrestricted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development 192 | 1,810 | 1,855 | 1,856 | 1,857 | 1,858 | 1,858 | 1,861 |
| Replication 192 | 1,733 | 1,751 | 1,751 | 1,751 | 1,764 | 1,768 | 1,772 |
| Long 512 | 4,568 | 4,595 | 4,593 | 4,597 | 4,599 | 4,604 | 4,608 |
| Confirmation 512 | 9,021 | 9,060 | 9,061 | 9,061 | 9,066 | 9,067 | 9,067 |

Choosing the best whole game on each known tape accounts for 475
of the 651 credits above the baselines. One switch anywhere adds 134
more, leaving 42 for further switches. Four switches suffice to
attain the unrestricted totals in every cohort. The figures measure
the value of hindsight selection within the available recordings.
[Switch limits](timed_trace_switches02.json)

## Broader raw archive check

A separate scan of structurally eligible local timed reset recordings
adds 14 files, with 72 additional development traces and 39 additional
replication traces. The development ceiling rises by one credit to
1,862 and the replication ceiling by two to 1,774. The long and
confirmation ceilings are unchanged. The scan uses the same
reset, pressure, timing and chain rules. All 144,937 admitted source
locks passed replay, including inputs shared with the fixed archive.
[68-file sensitivity and witnesses](timed_trace_envelope_all_timed01.json)

The receipts pin the content hashes of the local raw recordings.
Thirty-three fixed-archive inputs and 44 broader inputs are
Git-ignored historical records already present in the lab
checkout. They are referenced by fingerprint and are required for
a full regeneration.

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$D/timed_trace_envelope.py" \
  "$B/timed_trace_fixed_rerun.json" --from-receipt "$D/timed_trace_envelope01.json"
uv run --no-sync python "$D/timed_trace_envelope.py" \
  "$B/timed_trace_broad_rerun.json" \
  --from-receipt "$D/timed_trace_envelope_all_timed01.json"
uv run --no-sync python "$D/timed_trace_switches.py" \
  "$D/timed_trace_envelope01.json" "$B/timed_trace_switches_rerun.json"
```
