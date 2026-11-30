# Total APP diagnostics

Run from the QTris repository root with rebuilt native extensions. The measurements here are development evidence. The acceptance gate uses unseen reset seeds, real keys, a 100 ms decision deadline, survival, zero B2B breaks, and continued bank growth. Total APP divides realized attack plus the payable surviving ending bank by all locks in a completed horizon. Death forfeits the bank. A controller stop censors total APP.

## Attention and matched continuations

`compare.py` runs batched native rollouts on common draws. `legacy.py` exercises the single-pass attention controller with real keys. `improve_pairs.py` samples and scores matched post-action continuations. `fit_pairs.py` fits the existing policy score layers and checks a seed-group holdout. `deep_beam_labels.py` adds optional archived beam proposals. `distill_preview.py` captures student roots and learns partial rankings from public native search.

```sh
diagnostics=docs/diagnostics/2026-11-29-total-app
uv run --no-sync python "$diagnostics/compare.py" /tmp/qtris-comparison.json \
  checkpoints/survival_pairs_01 checkpoints/survival_pairs_02
uv run --no-sync survival-first evaluate --controller legacy-attention \
  --checkpoint checkpoints/survival_pairs_02 --chance 0 --episodes 4 --steps 192
```

Read the compact [first comparison](comparison01.json), [second comparison](comparison02.json), [active geometry comparison](comparison_trajectory_active02.json), and [player guide](../../../SURVIVAL_FIRST.md). Weight bundles and provenance are in the local checkpoint repository at `de34747adf933a9c8567b9f4a01d8890fc6a4956`.

## Archived trajectories and constructed setups

The archive audit reconstructs transitions with the current native scorer. Its sampled setup roots include the public bag remainder and independently checked keys. Constructed cycles supply conditional witnesses with explicit board, hold, piece order, and score. Some search scripts need the original local datasets, a generated lookup table, or an external solver that the script identifies. [Archive audit](archive-findings.md) · [Four-line constructions](pc_patterns/README.md) · [Published templates](pc_patterns/public-templates.md)

## Sold Slear

The bridge uses the pinned Sold Slear 1.4 lab source at `06ed00b8f8e1361ebfafae0c32a84dcb5933a072` and its published WASM with SHA-256 `544f7186e0aebe939f88bfd1854c8a8d0758b3f7ed464ebef60e4142ec6a091f`. Supply local copies with `--lab` and `--wasm`. At 768 selections the saved PC profile sets `QTRIS_SOLD_WEIGHTS='{"perfect_clear":"18"}'`. The command applies QTris's exact zero-garbage gate and verifies every lock including the score and next public observation. [Published lab](https://github.com/61bi-234469/s2-bot-lab/tree/06ed00b8f8e1361ebfafae0c32a84dcb5933a072) · [Published WASM manifest](https://61bi-234469.github.io/s2-bot-lab/preview/wasm-manifest.json)

```sh
QTRIS_SOLD_WEIGHTS='{"perfect_clear":"18"}' \
  uv run --no-sync python "$diagnostics/external_teacher.py" /tmp/qtris-sold.json \
  --lab "$lab_dir" --wasm "$wasm_path" --selections 768 --seed 32000 \
  --count 4 --steps 192 --trajectory --verify
```

The [2,048-selection key trace](sold_2048_keyplay01.json) produced 504 attack and 222 payable bank in 768 locks. The [independent replay](sold_2048_audited_replay.json) matched all 768 locks. The [768-selection PC trace](sold_768_pc01.json) produced 514 attack and 209 payable bank in 768 locks. Both profiles survived all four development games with zero breaks. The acceptance gate remains unmet.
