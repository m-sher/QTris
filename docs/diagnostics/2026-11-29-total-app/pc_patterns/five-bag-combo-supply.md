# Four-clear runs and a 1.2 APP target

A sustained **non-PC** player with at most three consecutive clears cannot reach 1.2 total APP. Consider mature B2B, stock-neutral zero-garbage play with an unbroken chain. Before combo uplift, a difficult clear of r rows earns at most 2r credits including bank growth, plus two if it is a full T-spin. Only the third clear in a three-clear run can earn combo uplift. It pays at most one extra credit because the largest non-PC base is seven and the multiplier is 1.25. To earn that extra credit the last clear must cover at least two rows, so the run uses at least four rows in total. No row belongs to two such runs.

The upper bound over many locks is therefore 2 × 0.4 + 2/7 + 0.4/4 = **1.18571** credits per lock. It uses the row supply from tetromino area, the seven-bag supply of Ts and disjoint runs of four cleared rows. Finite initial stock and a carried combo can affect the first or last partial run. For a 35-lock period with the same stock, held piece and a neutral combo seam, the integer bound is 28 + 10 + floor(14/4) = **41**, one below the required 42. Perfect clears or runs of four or more can exceed this bound.

## A sufficient scoring recipe

Two bursts of three difficult non-T singles followed by a full T-spin double earn at least 14 credits each (10 generated and four banked per burst). Add three full T-spin singles and one additional difficult non-T single. These four clears add 10 generated and four banked. Across 35 locks the full schedule therefore generates at least **30 attack and 12 bank growth**, clearing 14 rows and restoring its starting cell count. There are 12 scoring and 23 nonclearing locks. It uses all five Ts, including two for doubles. A positive physical margin above 1.2 would still be needed to absorb failures or inefficient startup.

The inventory-only dynamic program in `short_combo_supply.py` tries both hold decisions for every lock of 32 fixed five-bag tapes. It permits physically untested scoring outcomes consistent with the played piece, thereby granting extra geometry. It closes the held piece, neutral combo and material. Limiting runs to three yielded at most 41 on every tape. With a limit of four, no T-spin triples and at most one T per streak in the scoring alphabet, 27 tapes attained 42 and five attained 40. This calculation knows the entire tape.

## Public supply without future draws

At a known bag boundary, the current piece and five previews determine the seventh by elimination. The five-bag scheduler commits only the current bag. Two bags must each contain the four-clear burst. Two others each use a T-spin single. The fifth uses a T-spin single plus the extra mini single, separated by at least one build. Every bag returns its entering occupied hold. If the final lock must be a build, the combo resets at each boundary. Allowing a final scoring lock can add credit through combo carry.

| Occupied hold | Schedule supply with a final build each bag | Schedule supply with combo carry |
|---|---:|---:|
| I, J, L, S, or Z | 42.43% | 91.30% |
| O | 44.17% | 97.43% |
| T | 67.12% | 71.06% |

The percentages assume independent uniformly shuffled seven-bags. The current bag can always choose either single-bag job whenever it can choose the four-clear job. Taking the first two qualifying bursts is causal. A second implementation enumerated all 128 hold vectors on all 5,040 permutations per starting hold class and checked the five-bag probabilities using the binomial count. Hold O can supply this recipe because O is used on nonclears. These are piece-supply probabilities. They do not measure physical placement success.

## Geometry on reachable boards

We selected up to two mature, occupied-hold bag boundaries per game by a fixed hash, using at least 23 cells and seven remaining locks. The 32 natural roots came from the frozen development and replication panels. Search had 25,000 native candidate visits per schedule, allowed only non-PC outcomes, and required the same ending hold. Its seventh piece was always determined from the six shown. The last lock could clear, as in the combo-carry supply test. The named bag jobs were tested independently from the same root. A bounded miss leaves the job unresolved.

A seven-lock T-spin-single route was verified from 17 of 32 boards. A T-spin single and a separate mini single were verified from 26. These tasks impose different fixed scoring orders and can spend different amounts of board stock. All 43 witnesses, totaling 301 placements, were replayed through the independent scalar rules and actual engine. No four-clear burst completed. Fourteen roots lacked its piece supply, nine physical searches exhausted and nine hit a search cap. A broader four-clear test used up to four bag boundaries per seed, added the eight long-panel games and raised the limit to 350,000 visits per schedule. Of 92 boards, 34 lacked the piece supply, 52 exhausted all admissible schedules and six reached a cap. None completed the four-clear bag. A separate search anchored on natural T-spin doubles found the four scoring moves after two setup placements on one long-panel board (seed 937950368, lock 425). That selected window spent two Ts and left fewer cells than the factual route. Rebuilding it repeatedly while scoring with every available T remains open.

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$P/short_combo_supply.py" /tmp/qtris-short-combo.json
uv run --no-sync python "$P/five_bag_schedule.py" /tmp/qtris-bag-schedule.json
uv run --no-sync python "$P/verify_five_bag_schedule.py" /tmp/qtris-bag-schedule.json
gcc -O3 -std=c99 -fPIC -shared -fopenmp "$P/five_bag_geometry.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/five_bag_geometry.so"
uv run --no-sync python "$P/five_bag_geometry.py" "$B/five_bag_geometry.so" /tmp/qtris-bag-geometry.json "$D/public_finish_retile_closed2649_dev08.json" "$D/public_finish_retile_closed2649_rep08.json"
uv run --no-sync python "$P/five_bag_geometry.py" "$B/five_bag_geometry.so" /tmp/qtris-bag-burst.json "$D"/public_finish_retile_closed2649_{dev08,rep08,long512_08}.json --roots-per-game 4 --node-cap 350000 --cases B
```
