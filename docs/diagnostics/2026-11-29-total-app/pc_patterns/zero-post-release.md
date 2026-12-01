# Rolling recovery after the proved zero-pressure bank release

On seed 465936900, the only legal living spend at lock 187 releases a B2B bank of 38, clears three rows and sends 41. With that exact move fixed, the best tested rolling policy survived 55 more locks on the original piece tape. The native witness followed by scalar play survived seven. None of the tested policies survived 64 additional locks or stabilized on any of nine matched tapes. The result supports a longer escape from the fatal position and leaves durable recovery unresolved.

## Conditioning and policies

Replay the zero-pressure closed2649 surplus-selector game from reset. The untreated game dies at lock 192 and never spends its bank. Immediately before the verified release, the board is 26 rows high with 194 occupied cells, four enclosed empty cells and a central height of 21. The visible pieces are `[4,5,6,1,3,5]` and hold is 1. The exact six-lock proof uses 9,394 nodes at this root. Its only living spending keys are `[1,6,4,7,7,2,10]`. The resulting board is 23 rows high with 168 occupied cells, four enclosed cells and central height 18.

Compare the factual tape and eight independently sampled legal seven-bag tails conditional on those same six pieces and the actual public bag remainder. Only the six current pieces feed planning on each move. Carry forward the remaining preserving certificate when a new six-lock probe produces a shorter result. The beam has width 48, searches up to six locks and checks its 50 ms allowance between native layers. An additional release requires the current exact native proof to certify the first spend and a six-lock witness. Timeouts keep the preserving result. The proof uses up to 36 ms within an 88 ms combined planning allowance. These limits are diagnostic and latency includes neither an MCTS search nor a live controller.

- **Witness + scalar** executes the remaining five native witness locks, then uses the existing deterministic one-step scalar ranking.
- **One-step geometry** replans immediately after release. It considers central spawn clearance, height, exact enclosed cells, roughness, occupied material and open line-clear channels.
- **Rolling six** uses that same geometry across six visible placements and commits only the first of a new route.
- **Witness + rolling six** commits the remaining native witness before using the same rolling procedure.
- **Rolling six with bank flexibility** also scores the four lowest top-open cells of each prospective vertical I landing. Before reactivating B2B, it favors retaining unbanked ordinary-clear options while the stack is tall and the landing would clear fewer than four rows. Once a bank is active the same exact release rule applies.

Every arm would switch to the common scalar policy after three consecutive locks at height 12 or lower and with no more than ten enclosed cells. No arm met that criterion.

## Matched outcomes

| Policy | Additional factual locks alive | Eight fresh tails, mean additional locks | Fresh minimum–maximum | H64 or stabilized, all nine |
| --- | ---: | ---: | ---: | ---: |
| Witness + scalar | 7 | 6.25 | 5–7 | 0/9 |
| One-step geometry | 14 | 13.25 | 10–18 | 0/9 |
| Rolling six | 37 | 34.38 | 23–48 | 0/9 |
| Witness + rolling six | 7 | 6.25 | 5–7 | 0/9 |
| Rolling six with bank flexibility | 55 | 41.50 | 27–56 | 0/9 |

The fixed witness encloses 23 more cells at lock 189. Starting the rolling search after those five planned placements gives the same number of live locks as scalar play on every tape. Replanning immediately keeps the accessible well usable longer. In the primary runs, both rolling arms clear an ordinary double at 190 while unbanked, then reestablish the bank with a quad at 191. The bank-flexibility variant earns another exact two-row release at lock 221 and a quad at 226. It gains 17 generated attack after the original release. Its last safe lock is 242, with height 33, 20 enclosed cells and 238 occupied cells. The ordinary rolling arm stops after lock 224 with 11 further generated and a B2B counter of two. Both reach a forced-loss root before the requested cap and have no payable terminal credit.

The rolling arms took 34.16/57.98 ms median/p95 and 37.91/60.04 ms respectively over key-producing played decisions. Their maxima were 71.41 and 66.07 ms. The clock can alter a bounded choice. The findings describe these saved decisions under the specified CPU run.

All 978 executed locks across the 45 rollouts passed independent key/scorer checks and production gameplay replay. After each final safe lock, a separate scalar reachability pass verified that all next active or hold placements die. It covered 31 distinct terminal states among the 45 arms. The four additional authorized releases were reissued from their observed public states and every six-lock witness was checked independently. These runs use one fatal starting board and characterize continuation uncertainty conditional on that board.

## Reproduce

```sh
D=docs/diagnostics/2026-11-29-total-app
P=$D/pc_patterns
SRC=$D/public_finish_retile_closed2649_surplus_dev08.json
SO=build/pc10-research/visible_survival_release.so
run_release() {
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    taskset -c 13 uv run --no-sync python "$P/zero_post_release.py" "$SRC" "$SO" "$@"
}
run_release /tmp/zero-post-release.json
run_release /tmp/zero-post-release-verified.json \
  --verify-receipt "$P/zero_post_release_rolling01.json"
```

The receipt uses native proof SHA-256 `47610238f759b893e6af3afa5e062c5ffe7a029192f0d7d51cd32da5159d60dd`. The direct proof and source replay are shared with the zero-pressure release study. [Full paths](zero_post_release_rolling01.json), [independent terminal and release checks](zero_post_release_rolling01_verified.json).
