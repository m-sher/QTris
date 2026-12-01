# Public eight-lock cashing certificate

The zero-garbage lock-126 root on seed 626294333 has a quick cashing
witness, but the preserving-risk proof remains too slow for the
100 ms decision limit. The diagnostic finds the cash action and an
adaptive continuation in 3.38 ms. Exhausting the preserving search
across its seven public futures takes 856 ms. All three 88 ms trials
abstain on this root.

## Certificate

The player starts with occupied hold, the active piece, five previews
and the remainder of the current seven-bag. A known seven-piece prefix
shares a geometry search across possible eighth pieces. The negative
search grants the player both future draws early and checks every
B2B-preserving path through eight locks. Paths have exact QTris lock
reachability, full board occupancy, the spawn and height limits, and
the real 50-hole cap. Bank magnitude and combo have no effect on legal
zero-pressure survival. A difficult clear or no clear is enough to
retain the active bank, so geometry, hold and the suffix index are
sufficient for the memo table.

A completed negative world remains impossible for any public
preserving policy. Summing the conditional seven-bag probabilities
of those worlds gives a lower bound on its chance of dying within
eight locks. Positive preserving worlds may require hindsight.
Unknown worlds from a timeout receive no negative credit.

A cashing witness is causal. It chooses one first move before either
draw and one second move after the seventh is visible. Each eighth
draw has a checked preserving suffix once all six remaining pieces
are visible. In the joint timed test, the witness search starts only
after a completed negative proof covers at least 1/7 of the legal
draw probability. The diagnostic times both phases, admission of
cash and second moves, and key serialization on one CPU core. The
88 ms allowance leaves 12 ms of a 100 ms decision for the rest of the
controller. These timings start from a recovered public board and bag
remainder. No controller integration was measured.

## Results

At lock 126, J is inferred as the last piece of the current bag. O
and S in the next bag lack a preserving route, so preserving survival
has a public upper bound of 5/7. The reference proves the two failures
separately in about 1.71 seconds combined. The score-free kernel
reduces those proofs to 675 and 631 ms individually, with 856 ms for
all seven worlds jointly. Checking an optimistic grounded pose set
before exact final-lock enumeration increased the two separate
timings to 702 and 646 ms. The memo table hit about 1.7% of states on
the joint root.

The all-draw cash witness starts with `4 10`, a single that pays the
24-credit bank as part of 25 realized attack. The alternative cash
proof at lock 142 on disjoint death seed 1975973 takes 6.28 ms and
survives eight locks across its public draw branches. The preserving
proof there finds a 1/6 doomed probability from one complete group,
which takes 1.39 seconds. Five remaining groups time out at three
seconds each. Neither case supplies a timely spending license.
[Lock-126 live cash and prescribed-prefix follow-up](../seed626-emergency-fork.md)

The disjoint cohort contains every eligible root with occupied hold,
bank at least four and height at least 22 in the archived
`puct_15` arm. Two of 16 seeds contribute 32 roots. Nineteen roots
come from the later death on seed 1975973 and thirteen from the
completed game on seed 465936900. Across three timed repeats per root,
eight roots meet the risk threshold. Only one also finds a cash
witness in time. That root, lock 187 on seed 465936900, has six
locks left at the known cap. The original six-visible guard chose
the same keys and paid bank 38 in 41 realized attack. An independent
six-lock search also exhausts all preserving routes there, so the
proposal duplicates the original rescue. Excluding roots with fewer
than eight locks remaining leaves 30 controls and zero activations.

The positive-only search found verified adaptive cash routes at
23 of 32 controls. Of the 131 disjoint joint searches at up to three
seconds per seventh-piece group, eight timed out. Verified receipts
cover 443 branch replays with actual keys, 7,307 movement and scoring
comparisons to the production kernel, and seven reference-search
cross-checks on control worlds. Timing repeats share the same roots
and the cohort includes one surviving seed, so these counts give
limited evidence about risk and false activations in general play.
[Benchmark receipt](forced_survival_risk01.json.gz) · [Verification](forced_survival_risk01_verified.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
gcc -O3 -std=c99 -fopenmp -shared -fPIC "$P/forced_survival_risk.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/forced_risk.so"
gcc -O3 -std=c99 -fopenmp -shared -fPIC "$P/chosen_survival.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/chosen_risk_reference.so"
taskset -c 9 uv run --no-sync python "$P/forced_survival_risk.py" "$D/live_fork_weighted_fresh512_08.json" "$D/paired_search_puct16.json" "$B/forced_risk.so" "$B/chosen_risk_reference.so" "$B/forced_risk_repeat.json"
taskset -c 9 uv run --no-sync python "$P/forced_survival_risk.py" "$D/live_fork_weighted_fresh512_08.json" "$D/paired_search_puct16.json" "$B/forced_risk.so" "$B/chosen_risk_reference.so" "$B/forced_risk_repeat_verified.json" --verify-report "$B/forced_risk_repeat.json"
```
