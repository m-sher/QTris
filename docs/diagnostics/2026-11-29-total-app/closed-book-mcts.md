# Closed-book PC10 with anytime QTris MCTS

This diagnostic runs real zero-garbage resets with an opt-in native book and the existing anytime attention-guided MCTS fallback. The default demo is unchanged. `run_episode` provides the same 100 ms serialized-key cutoff, scoring, survival metrics and replay trace as the other public MCTS evaluations.

The planner receives the current active piece and five previews, hold, bank, combo and the singleton bag remainder inferred by the production controller from previously revealed draws. The same exact candidate position serves both the book and MCTS. The controller considers a new attempt on an empty, fully reconstructed board when at least ten locks remain. An observed bank below four uses the completion-first target zero. A mature bank uses 12 net credits and requires positive target mass at entry. The book certifies only a playable next action. Later revealed draws can invalidate the rest of an attempt.

The native action must match a live, bank-preserving public candidate with the same hold consumption, board, bank, combo, clear and generated attack. When equivalent keys reach that outcome, the controller prefers the book's exact sequence. The next observation must match the expected board, counters, hold and overlapping ordered previews. A timeout, missing route or mismatch immediately releases the attempt to the existing MCTS controller. Each emitted action commits the public history once. Each episode has a fresh book memo and new anytime worker, sharing the read-only packed graph and warmed checkpoint.

The default absolute clock limits the book to 82 ms and all decision work to 94 ms. The fallback uses up to its configured allowance subject to the time remaining on that same clock. With the 88 ms fallback setting and a book timeout at 82 ms, up to 12 ms remains for inference and completed rounds. When that is insufficient, the same collected public position supplies an exact fallback. The outer 100 ms limit includes collection, native planning, fallback and serialization. A late or absent key stops the episode, marks it censored and leaves its terminal payable and total APP unset. These are wall-clock limits and the cutoff still handles a scheduler stall.

## Reproduce

The [closure report](pc_patterns/retro-closure.md) gives the command to regenerate the pinned base book and its overlay. Build the standalone public Bellman library and run matched fresh resets from the repository root.

```sh
D=docs/diagnostics/2026-11-29-total-app
g++ -std=c++17 -O3 -shared -fPIC "$D/pc_patterns/retro_bellman_native.cpp" \
    -o /tmp/qtris-retro-public-cold.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
    "$D/public_mcts_closed_book.py" checkpoints/survival_sold_pc18_distill_01 \
    /tmp/qtris-retro-capture192-book.json "$D/pc_patterns/retro_closure_full01.json.gz" \
    /tmp/qtris-retro-public-cold.so /tmp/qtris-closed-book-mcts.json \
    --seed 361700 --count 8 --steps 192 --sims 128 --leaves 8 --fallback-ms 88 --paired
```

The report records checkpoint, library and graph hashes. The hybrid's standard traces are under `episodes`, and the matched controls are under `control_episodes`. Each attempted book line reports its modeled forecast, realized locks, generated attack, net payable credit and abandonment reason. Real keys validate every played book action, including a book's last lock when the episode ends immediately after it. The optional `--archive` flag sends qualifying complete traces to the existing local replay registry.

## Initial native-only study

At up to 256 simulations with 16 leaves and an 88 ms fallback allowance, the eight held-out games survived all 1,536 locks with zero breaks or deadline misses. The hybrid generated 1,151 and retained 393 payable for 1.00521 APP. The slowest decision through key serialization took 90.24 ms. Seven book queries timed out and three exhausted their continuing completion coverage. Four book cycles completed. On seed 404752516, three warm cycles ran consecutively at locks 156–185. The real empty-to-empty segment earned 13, 11 and 12 net credits for 1.200 APP across all 30 locks, including the builds. The full cohort remained below 1.2. [Live keyplay, attempts and metrics](public_closed_anytime256_heldout08.json)

## Optional precomputed reset lookup

`--opening-table` loads the compressed, graph-bound completion-first table made by `pc_patterns/retro_reset_table.py`. The loader validates all 5,040 ordered public reset queues and checks that every saved action is an exact typed edge in the pinned graph. Lookup applies only at lock one with fully known empty board, empty hold, bank and combo both −1, zero pending garbage and the one bag remainder implied by the six public pieces. The lookup goes through the same exact admission as a freshly solved action. All later queries use the native planner. The lookup brings no warm memo states to the first continuation. Query telemetry identifies the source and records the table's SHA-256 in the run report.

The [live demo instructions](../../../SURVIVAL_FIRST.md) use the same hybrid with the checked-out artifacts. `--pc10-planner` supplies the reset lookup and defaults to open-ended play. The first launch caches the native library in the Linux checkout, keyed by source and architecture.

The optional diagnostic `--prefetch-forced-exit` uses remaining time on a chosen terminal book lock to warm the same memo. It runs only with an occupied hold, a mature bank after the chosen lock, and a singleton public bag remainder that determines the sixth visible piece of the next root. It ignores the speculative return and still checks the next real observation and admitted keys. Its absolute cutoff is the earlier of 70 ms on the current decision clock and that decision's fallback deadline minus the serialization reserve. The report logs its budget, elapsed time and solver status. The diagnostic flag defaults off. The live PC10 profile enables it.

The diagnostic `--warm-credit-target 0` also selects completion first on mature seams. It controls both the actual warm-root solve and an enabled forced-exit prefetch. Mature-bank attempts keep their warm label even at target zero. The default stays 12 and the live demo uses that default.

`--repair-library /path/to/column-pc-repair.so` enables a separate diagnostic six-lock rescue. It runs only after an entered book attempt has executed four locks and the native policy proves zero completion. A timeout or node limit in the book does not trigger rescue. The solver requires an occupied hold and uses the six already visible pieces, on a fully known zero-garbage board. Search and first-key admission share the current 82 ms absolute planner cutoff. Each remaining stored action must match the next observed board, score, hold and public supply through the same exact gate. On rejection, the existing MCTS fallback acts on that same lock. The report counts the original four locked placements in the ten-lock result and records rescue queries, executed rescue locks and realized credit. The diagnostic flag defaults off. The live PC10 profile enables it.

`--salvage-library /tmp/qtris-retro-utility.so` tries positive stopping-utility moves within the same graph after an exact zero-completion result and any eligible six-lock repair fails to certify. It values one credit per lock and adds zero completion bonus. Each accepted `pc_book_salvage` lock passes the ordinary exact admission and updates the same public history once. When no further positive move is worth taking, the controller hands off on that lock. The report distinguishes these from completed PC10 attempts and records actual salvage attack, payable change, locks and excess credit over one per lock. All work shares the original per-decision deadline. The diagnostic flag defaults off. The live PC10 profile enables it.


## Finish and salvage with attention-guided MCTS

The live PC10 profile enables forced-exit prefetch, six-piece repair, positive
stopping-utility salvage and the short fallback finisher. The fallback uses the
distilled QTris checkpoint with up to 256 simulations and 16 leaves per round.
The paired 192-piece panels improved from 0.9993 to 1.0638 total APP on 16
seeds and from 0.9961 to 1.0358 on eight fresh seeds. Eight additional seeds
reached 512 pieces each, generating 3,312 attack and retaining 1,087 payable
B2B for 1.0740 total APP. The 512-piece panel has no paired control.
The reports with per-lock keys are `public_finish_salvage_completed16.json`,
`public_finish_salvage_replication_08.json` and
`public_finish_salvage_long512_08.json`.
