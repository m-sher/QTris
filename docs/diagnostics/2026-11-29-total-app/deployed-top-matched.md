# Prospective disagreements between deployed search projections

The prescoring plan fixes 96 mature ordinary fallback roots from the
eight selected-arm sparse512 games. These seeds occur in neither the
training nor validation sets of the earlier fallback preference fits.
An independent seed hash assigns four seeds to discovery and four to
confirmation. The plan screens six locks per seed in each of two
bands, locks 2–224 and 257–481. The fixed gap leaves room for matched
32-lock returns. A public root hash orders the eligible locks in each
band. The full panel has 2,375 eligible roots. The two bands contain
993 and 1,230, respectively. [Frozen plan](deployed_top_matched_plan01.json)

The screen replays each game's factual keys through the frozen roots.
Both policies search the same public position and determinized native
world at the archived completed simulation count. The selected policy
is repeated at that same budget. The policies use the selected Sold
checkpoint and the original `survival_fork_projection_01` checkpoint.
The screen applies the production visit, prior and key ordering to
the native results and requires both top choices to pass their own
native risk gate and the public preserving gate. It retains a root
when the two selected runs both choose the archived physical class
and the alternative's top choice yields a different afterstate.

The screen runs the entire frozen pool. The highest-ranked admitted
contrast in each band continues to the return study. When just one band
qualifies, the first pair separated by at least 32 locks continues if
available. This uses only the frozen ranks and lock indices.
Selection uses neither later game earnings nor action features such as
an immediate clear or a next-clear opportunity. The receipt keeps
every screened root, simulation completion count, both native winners,
and rejection reason. Discovery and confirmation retain their original
seed assignments throughout.

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
uv run --no-sync python "$D/deployed_fork_selector.py" \
  "$D/sparse_projection_512_08.json" /tmp/qtris-deployed-top-plan.json \
  --matched-top
taskset -c 0-7 uv run --no-sync python "$D/deployed_fork_selector.py" \
  "$D/sparse_projection_512_08.json" "$D/deployed_top_matched_plan01.json" \
  --matched-top --device /GPU:0 --candidates /tmp/qtris-deployed-top-screen.json
```
