# Higher-paying routes through recorded perfect-clear handoffs

Seven replacements for already committed public short finishes added
**10 generated attack and five payable B2B credits** across 32 archived
games. Including the last six locks of mature book PC10s found five
more replacements, worth another nine attack and two bank credits.
All gains were verified by stitching the proposed keys into full
games and replaying the original decisions after each changed window.

The solver uses the complete visible supply through the targeted empty
handoff. To replace the recorded finish it must return empty at the same
lock, keep the same held piece, leave at least the same combo, and
increase attack or payable B2B while preserving the other. Each search
uses a 4 ms deadline on the archived strict six-piece repair library.

The narrow scan starts from the recorded committed fallback finish or
one of its later locks. It checks 138 finish attempts, including two
incomplete attempts, and issues 622 suffix queries on the completed
ones. The broader scan additionally selects 298 mature PC10s that
completed in archived play and uses their last six locks as target
windows. This adds 1,473 book queries. The book selection conditions
on later recorded completion. It measures scope for improving a known
handoff and gives no prospective completion rate.

| Archived or stitched scope | Games | Played locks | Generated attack | Payable bank | Credit gain per played lock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 32 | 13,445 | 10,872 | 3,492 | — |
| Committed short finish windows | 32 | 13,445 | 10,882 | 3,497 | +0.00112 |
| Short finishes and later book windows | 32 | 13,445 | 10,891 | 3,499 | +0.00193 |

The narrow and broader windows contain 37 and 64 locks, with 19 and
40 different key sequences. The independent audit reconstructed every bag draw and
score, matched the board, hold and draw cursor at every replacement
handoff, and verified all 53,780 locks across the original and stitched
replays of both scopes. Both retain the only recorded death on seed
626294333 at lock 133 and its 24 forfeited bank credits. Neither adds
B2B breaks or censors.

The search stopped at its local timer on 133 narrow queries and 593
queries in the broader scan. This is a verified set of found routes
under a small offline budget. The saved study does not measure whole
controller latency or a prospective gameplay gain.
[Narrow search](polish_finishes01.json) · [Book and short searches](polish_book_finishes01.json) · [Whole-game stitch audit](polish_finishes_stitched01.json)

## Reproduction

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/verify_polish_finishes.py" \
  "$P/polish_finishes01.json" "$P/polish_book_finishes01.json" \
  "$B/polish_finishes_stitched_rerun.json"
gzip -dc src/qtris/demo/pc10_native/column_pc_repair.x86_64-linux-gnu.so.gz \
  > "$B/polish_strict.so"
uv run --no-sync python "$P/polish_finishes.py" "$B/polish_strict.so" \
  "$B/polish_finishes_rerun.json"
uv run --no-sync python "$P/polish_finishes.py" "$B/polish_strict.so" \
  "$B/polish_book_finishes_rerun.json" --include-book
```
