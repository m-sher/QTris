# Confirmation census of committed finish improvements

The census covers both checkpoint arms of the 16-seed, 512-lock
zero-garbage confirmation. All 32 games reached the cap. None of
the 16 seeds appears in any of the four eight-game source panels
that motivated the optional finisher. The confirmation, its
independent replay and the predeclared cohort agree on the seed
list and both fingerprints. The checkpoint shards, indices and
objective files in the checkout hash to the recorded values.
[Confirmation gameplay](live_fork_survival_confirm512_16.json) · [Source-panel census](pc_patterns/polish_finishes01.json)

Each recorded finish was complete. The audit reconstructed the
archived incumbent using the original keys and scoring ledger.
With occupied hold, all locks in that commitment already fit the
six public pieces at entry. Every factual root with more than one
remaining lock was probed. At entry, the actual native search was
charged and polishing required the reconstructed incumbent to
match the recorded plan physically. On subsequent locks, the
existing commitment was already available.

The clock ran from the collected position through key
serialization. The original 8 ms finisher allowance included
entry search and the optional search, which had its normal 4 ms
limit and validation reserve. An output past the 8 ms allowance
could not count as a replacement. Position recovery, replay and
checkpoint checks were outside this timing.

For each finish, the first timely accepted replacement was
followed through its empty handoff. Later factual roots were
still probed for the census. After the handoff every remaining
factual key was replayed to lock 512. Local gains are measured at
handoff. The stitched total substitutes the first timely improved
route from each affected finish in one replay per game, with
scores recomputed on the entire factual tail.

## Results

| Checkpoint | Games | Committed finishes | Public roots | Timely positive roots | Improved finishes | Generated gain | Bank gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected | 16 | 89 | 422 | 12 | 6 | 9 | 6 |
| Credit-weighted | 16 | 92 | 439 | 13 | 4 | 5 | 3 |
| Total | 32 | 181 | 861 | 25 | 10 | 14 | 9 |

The 25 positive roots belong to ten finishes in eight games.
The stitched factual tails retain the same 23 credits at lock
512, including nine payable bank credits. Every replacement
preserves the handoff board and hold, and the replay finds no
added death or bank break. Independent replay checked 2,041
locks from the first changed decision to cap across isolated
substitutions and 1,817 across stitched replays.

Native reconstruction matched at 170 of 181 entries. The
other eleven exceeded the 8 ms serialized allowance and made
no entry substitution. All their later factual roots remained
in the census. The longest positive probe was 6.33 ms and the
longest subsequent decision on an adopted replacement was
4.37 ms. The logs contain 185 native deadline results among
the charged queries, including both baseline and optional
searches.

The gains are for fixed factual continuations after an empty
handoff. They establish neither the rate of opportunities
under from-reset play with the option nor a live APP gain.
[Full census receipt](finish_polish_confirmation01.json.gz)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
taskset -c 9 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/census_finish_polish.py" "$B/finish_polish_confirmation_repeat.json"
```
