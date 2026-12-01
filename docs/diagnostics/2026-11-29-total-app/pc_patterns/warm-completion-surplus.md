# Completion and completed-cycle surplus on closed2649

Completion first made nine more perfect clears and lost 73 earned credits
on the matched eight-game development panel. Completed-cycle surplus lost
134 credits and died once, forfeiting 38 bank. Independent key replay
verified all 4,608 decisions in the control and two treatments.

## Objectives

The existing warm closed2649 controller ranks first by the number of
lawful future draws that finish a PC10 for at least 12 credits. It
breaks ties by the number of completions and then their total credit.
The completion-first variant uses `--warm-credit-target 0`, so all
successful returns qualify.

The [isolated native patch](retro_completion_surplus.patch) assigns each
completed branch with credit `c` the payoff
`2 + max(0, min(c, 32) − 10)`. An abandoned branch has zero objective
payoff. The search sums this payoff over compatible legal futures and
breaks ties by completions, completed credit, target-12 mass, and key
order. The warm override subtracts credit already earned from the initial
32-unit residual on each continuation. Cold entries, the reset table,
and the normal fallback use their original objective. This experiment
uses `--warm-surplus-library` with the separate patched native binary.

The rank is summed over actual public reveal cases. A bounded root can
release an action only after all reveal cases of that particular move
have been scored. The patch's dominance bound credits each undetermined
case with the maximal possible 24-point payoff. On a fully visible
suffix, maximizing completed credit also maximizes the clipped payoff.
The native verifier rebuilt the archived shared object byte for byte.
It independently reproduced 96 forced-first scores and unconstrained
optima with a [Python reveal tree](completion_surplus_check.py) at
depths 2, 3, 5 and 8 and three prior-credit amounts. The
[reference receipt](completion_surplus_check08.json) matched exactly.

## Matched development results

All three receipts record the same checkpoint, closed2649 atlas,
old reset table, fallback libraries, seeds and time budgets. The only
run-setting change to completion first is the warm target; the surplus
receipt adds only the isolated library hash. All eight games per arm
played their 192 scheduled locks. A death, including one on lock 192,
still forfeits the ending bank.

| Warm objective | Generated | Payable | Total / scheduled lock | Perfect clears | Warm completions / attempts | Deaths / breaks / misses | Max serialized keys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Target 12, control | 1,297 | 396 | 1.10221 | 74 | 46 / 60 | 0 / 0 / 0 | 89.04 ms |
| Completion first | 1,230 | 390 | 1.05469 | 83 | 55 / 67 | 0 / 0 / 0 | 88.48 ms |
| Completed-cycle surplus | 1,215 | 344 | 1.01497 | 69 | 39 / 55 | 1 / 0 / 0 | 88.52 ms |

The paired seed 95% APP intervals span −0.10352 to +0.00260 for
completion first and −0.21289 to +0.00195 for surplus, relative to the
control. Seven first physical differences in completion first and six in
surplus come from fully evaluated mature book decisions. The remaining
first differences come from ordinary fallback, where timed tree output
can vary. Reset-table keys match throughout. Surplus seed 465936900
first differed at its warm entry on lock 31, then died on a forced
fallback loss at lock 192. Its 117 generated attack remains in the total.
The archived 38-unit ending bank has zero payable credit.

The [independent verifier](warm_objective_verify.py) checks input hashes,
paired settings, reset keys, live or fatal keyplay, applicable typed graph
edges, counters, payable bank and serialized decision times. The
[verification receipt](warm_objective_dev08_verified01.json) retains
each seed and first divergence. The live inputs were the
[target-12 control](../public_finish_retile_closed2649_dev08.json),
[completion-first treatment](../public_finish_retile_closed2649_completion_dev08.json),
and [surplus treatment](../public_finish_retile_closed2649_surplus_dev08.json).

## Reproduce the CPU audit

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
work="$(mktemp -d build/pc10-research/surplus-recheck-XXXXXX)"
cp "$P/retro_bellman_native_v2.cpp" "$P/retro_bellman_anytime.cpp" "$work"
patch --directory="$work" -p1 < "$P/retro_completion_surplus.patch"
g++ -O3 -std=c++17 -fPIC -shared "$work/retro_bellman_anytime.cpp" -o "$work/surplus.so"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$P/completion_surplus_check.py" "$work/surplus.so" \
  "$D/public_finish_retile_closed2649_dev08.json" "$work/reference.json"
uv run --no-sync python "$P/warm_objective_verify.py" \
  "$D/public_finish_retile_closed2649_dev08.json" \
  "$D/public_finish_retile_closed2649_completion_dev08.json" \
  "$D/public_finish_retile_closed2649_surplus_dev08.json" \
  "$P/retro_capture192_book.json" "$P/retro_closure_full01.json.gz" \
  "$P/retro_retile_closed2649_01.json.gz" "$P/retro_public_reset5040_01.json.gz" \
  "$work/surplus.so" "$work/verified.json"
```
