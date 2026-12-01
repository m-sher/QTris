# Can a one-lock delay rescue a T played without a clear?

The selected controller spent 31 of 353 mature fallback Ts without a clear on the fresh eight-game panel. The counterfactual policy fit spent 45 of 370. The selected controller could save two of those Ts for a full spin on the very next placement. The fitted controller could save five. In each successful case the best two-lock alternative gained one credit after accounting for material. None gained credit while keeping both ending stock and hold identical.

| Zero-garbage sample | Mature ordinary MCTS locks | T placements | Full-spin clears | Mini-spin clears | Ts spent without clearing | One-lock deferrals ending in a full T-spin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected, archived 16 × 192 | 1,594 | 221 | 203 | 1 | 17 | 1 |
| Selected, archived 8 × 512 | 2,529 | 353 | 313 | 10 | 30 | 0 |
| Paired-return fit, 16 × 192 | 1,422 | 199 | 160 | 5 | 34 | 2 |
| Selected, fresh 8 × 512 | 2,493 | 353 | 316 | 6 | 31 | 2 |
| Paired-return fit, same fresh seeds | 2,648 | 370 | 321 | 4 | 45 | 5 |

Each sample includes only completed, surviving games with no B2B break and zero incoming garbage. The board must be nonempty, the bank payable and hold occupied before an ordinary MCTS choice, with one more recorded lock available. Full-spin and mini-spin counts describe the actual T placement, including any simultaneous perfect clear. The alternative must score a non-PC full T-spin and preserve B2B. The two controller trajectories can visit different states on the same seed.

For every nonclearing T placement, enumerate an immediate full T-spin and all available first moves using a different tetromino that leave this T in hold. From each surviving afterboard, check a second placement using that held T. Another T was next at ten of the 157 tested roots. The game leaves hold unchanged in that case, so the second lock cannot place the saved T. With occupied hold, both pieces used by the test are already visible. The last preview slot at the second root takes the first legal unseen type from the public bag mask. That slot cannot enter either placement. The enumerator found zero direct non-PC full-spin clears. All 25 two-lock witnesses matched independent scalar and real-game replay.

The comparison counts generated attack plus net payable B2B and charges three credits per additional cleared row. Each positive stock-adjusted result clears one extra row and gains four credits before that charge. One other route clears two extra rows, gains six raw credits and ties after the charge. A two-move result cannot price differences in stack shape or longer continuations. The count describes placements admitted by this native enumerator. Earlier setups and longer deferrals remain open.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python "$P/unused_t_follow.py" \
  /tmp/qtris-t-follow-repeat.json "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json \
  "$D"/fork_projection_{dev08,rep08,fresh512_08}.json
cmp /tmp/qtris-t-follow-repeat.json "$P/unused_t_follow01.json"
```
