# External teachers with five public previews

## Sold Slear 1.4

`external_teacher.py` wraps the pinned Sold Slear 1.4 champion profile in the
published import-free WASM. Node keeps one WASM session open across successive
positions. The bridge returns the champion's selected move followed by its
native ranking, commonly 16 candidates. The profile uses the published v11
weights, including B2B and combo preferences and the tree reuse floor. Set
`--selections 2048` for its published selection budget. The faster 256-selection
mode is a separate QTris configuration. [Champion source](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/src-js/champion-identity.mjs) · [Published WASM manifest](https://61bi-234469.github.io/s2-bot-lab/preview/wasm-manifest.json)

Each query passes active and held pieces, five previews, public chain counters
and the bag remainder inferred from already revealed draws. QTris reconstructs
occupancy from committed locks. The bridge sends one neutral color because this
diagnostic starts from reset with no garbage. Unknown pieces are left to the
engine's seven-bag search. QTris checks each proposal by its absolute footprint
and spin class, tries the remaining ranks in order, and chooses its exact
fallback when none passes. A surviving B2B-preserving action takes priority
over a break. QTris derives realized attack from its own executable keys.
[Native heading and origin mapping](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/src-js/cc2-s2-adapter.mjs#L30-L55)

The eight-lock seed 32000 smoke at 256 selections used the champion's first
proposal on every lock, with exact key replay matching QTris board and scoring.
Decision time including proposal, exact enumeration and matching was 8.04 ms
median and 30.08 ms maximum. Strength and tail latency require longer games.

```sh
lab_dir=/tmp/qtris-surge-bots.qgvW5S/lab
wasm_dir=/tmp/qtris-external-bot
mkdir -p "$wasm_dir"
curl -fsS https://61bi-234469.github.io/s2-bot-lab/preview/cold_clear_2_s2.wasm \
  -o "$wasm_dir/cold_clear_2_s2.wasm"
sha256sum "$wasm_dir/cold_clear_2_s2.wasm"
uv run --no-sync python docs/diagnostics/2026-11-29-total-app/external_teacher.py \
  "$wasm_dir/sold-cohort.json" --lab "$lab_dir" \
  --wasm "$wasm_dir/cold_clear_2_s2.wasm" --seed 32000 --count 4 --steps 192 \
  --selections 256
```

The pinned cache commit is `06ed00b8f8e1361ebfafae0c32a84dcb5933a072`. The
published binary SHA-256 is
`544f7186e0aebe939f88bfd1854c8a8d0758b3f7ed464ebef60e4142ec6a091f`. Pass
`--ms 60` to give WASM a wall-clock target and report end-to-end misses
separately. Pass `--trajectory --verify` to persist every key, replay via
`MatchedEnv.play`, and compare each board, score, active piece, hold and five
previews. The report separates empty and occupied holds and counts ending B2B
only when payable and surviving.

The adapter defaults to `--sold-bag public`. `--sold-bag gui` sends the
official GUI's empty bag payload for comparison. Each decision records the
reason returned by the official tree reuse implementation. The implementation
rejects reuse if a newly revealed piece invalidates a layer that already
contains speculative expansions. Static replay of all 768 locks in the first
2,048-selection cohort found consistent reserve, bag and known-queue alignment,
including 358 holds. [Official reuse implementation](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/bot/cold-clear-2-s2/src/bot.rs#L441-L519)

## Historical Fusion adapter

The local checkout is excluded from performance comparisons and environment validation.
The integration notes below record the provenance of the discarded pilot.

`fusion_bridge.rs` links the neighboring checkout's prebuilt Rust 1.95
library at commit `7c0d2a4b9511e5b615f3b860cfecd4677e74745d`. It calls
`find_best_move_with_scores` with the native heuristic and exports the
engine's selected root and remaining scored roots. Absolute cell coordinates
come from Fusion's own shape table. The bridge disables seven-bag extension
and quiescence. Fusion's internal counter is an unsigned byte and receives
the public bank plus one, capped at 255. QTris keeps the full bank for
admission, exact execution and evaluation. [Pinned local Fusion audit](<../../../research_notes/Designing a surge bot/bots.md>)

The first bridge wrote Fusion's public row masks without rebuilding its column
cache. Its early keyplay smoke established playable output, and its longer
cohort returned 174 empty-beam responses, including every tested board at
height nine or above where no ranked proposal could be played. Discard that
cohort as a Fusion strength comparison. The current bridge builds the cache
from the actual rows using Fusion's `Board::col`.

```sh
bot_dir=/tmp/qtris-external-bot
deps=../fusion/target-195/release/deps
mkdir -p "$bot_dir"
rustc +1.95.0 --edition 2021 -C opt-level=3 -C target-cpu=x86-64-v3 \
  -L "dependency=$deps" --extern "fusion_engine=$deps/libfusion_engine.rlib" \
  --extern "serde_json=$deps/libserde_json-49262b302f7fbf02.rlib" \
  docs/diagnostics/2026-11-29-total-app/fusion_bridge.rs \
  -o "$bot_dir/fusion-bridge"
uv run --no-sync python docs/diagnostics/2026-11-29-total-app/external_teacher.py \
  "$bot_dir/fusion-cohort.json" --engine fusion --fusion "$bot_dir/fusion-bridge" \
  --seed 32000 --count 4 --steps 192 --depth 5 --width 128 --verify
```

The default ranks with Fusion's Tetra League attack preset. The opt-in
`--fusion-attack flat-b2b` disables logarithmic chain attack and sets Fusion's
perfect clear bank increment to one for closer alignment. The exact QTris
gate applies under either preset. `--ms 60` enables Fusion's native
time-bounded search.
