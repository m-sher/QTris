# Matched continuation after the lock-126 emergency

All arms restore the same 125 real locks from the original zero-garbage
death on seed 626294333, where the bank is 24. The same selected
`survival_sold_pc18_distill_01` checkpoint and closed2649 controller
continue through death or the 512-lock cap. Runs use the same seed
and zero arrivals.

| Arm | Prescribed action | Ordinary controller resumes |
| --- | --- | --- |
| Factual first | Original preserving lock 126 | Lock 127 |
| Cash first | Lock 126 ordinary single for 25 realized attack, including 24 bank credits | Lock 127 |
| Public eight-lock prefix | Same cash, common lock 127, then six certified actions chosen after the new bag's first piece is visible | Lock 134 |

The second run reverses the arm order. The cash-only arm is in the
middle both times. The cutoff is 100 ms through key serialization
for each decision. This includes public branch lookup, live placement
enumeration and commit, and all ordinary search work. The eight-lock
certificate and branch table were computed before the game. This
diagnostic measures what happens after the prescribed moves and does
not benchmark a live guard that finds and licenses them.

[Original gameplay](live_fork_weighted_fresh512_08.json) · [Public certificate](pc_patterns/seed626-parent-death.md)

## Results

| Order | Arm | Death lock | Realized attack | Terminal bank | Payable | Breaks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forward | Factual first | 133 | 57 | 24 | 0 | 0 |
| Forward | Cash first | 256 | 172 | 0 | 0 | 2 |
| Forward | Public eight-lock prefix | 134 | 82 | −1 | 0 | 1 |
| Reverse | Public eight-lock prefix | 134 | 82 | −1 | 0 | 1 |
| Reverse | Cash first | 310 | 182 | 31 | 0 | 1 |
| Reverse | Factual first | 133 | 57 | 24 | 0 | 0 |

Cashing once and handing control back on lock 127 delayed death by 123
and 177 locks. At the original death lock, both cash-first runs had
84 realized attack, height 19 and three enclosed holes. The prescribed
eight-lock runs had 82 realized, height 27 and 27 enclosed holes.
Both died at the handoff on lock 134. The scalar audit enumerated
eight physical choices at that handoff and found zero survivors.

All six runs reached a forced-loss lock before the cap. Independent
scalar and game-core replay checked 1,100 locks, including 350 after
prefix restoration. Every terminal position exhausted its one-lock
options. There were zero deadline misses. The longest serialized
prescribed decision took 2.20 ms and the longest ordinary decision
83.67 ms. The last cash-first exit still forfeited a bank of 31.
The timings and outcomes describe one retrospectively chosen prefix
and two repeats on the same piece stream.

[Live ledger](seed626_emergency_fork01.json) · [Independent verification](seed626_emergency_fork01_verified.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
SOURCE="$D/live_fork_weighted_fresh512_08.json"
PROOF="$D/pc_patterns/seed626_parent_death01.json"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
taskset -c 0-7 uv run --no-sync python "$D/seed626_emergency_fork.py" "$SOURCE" "$PROOF" --live "$B/seed626_emergency_repeat.json"
CUDA_VISIBLE_DEVICES=-1 taskset -c 9 uv run --no-sync python "$D/seed626_emergency_fork.py" "$SOURCE" "$PROOF" --verify "$B/seed626_emergency_repeat.json" "$B/seed626_emergency_repeat_verified.json"
```
