# Repeating two zero-garbage survival challenges

The credit-weighted attention fit completed the eight fresh 512-lock
games in the original study, with one death in the selected checkpoint
arm. This follow-up replays that seed, 626294333, at the same 512-lock
cap in both arm orders. It also tests both orders at 192 locks on
1975973, the historical death at lock 150 in the selected checkpoint's
PUCT 1.5 arm. These seeds were chosen because of the prior deaths.
[Original fresh study](live-fork-policy-projection.md)

The current paired runs load the selected checkpoint and the archived
credit fit from checkpoint commit `0e70f6d`. Both use closed2649,
zero garbage, up to 256 simulations with 16 leaves per round, and a
100 ms serialized decision deadline. The runner waits for outstanding
search before swapping the policy projection. The model's other
tensors and the game settings match between arms. Each arm resets
independently on the specified seed. The raw receipts record the arm
order.

The original 626294333 run put the credit fit first and the selected
checkpoint second. The latter died at lock 133, with 57 generated
attack and a forfeited B2B bank of 24. The credit fit completed 512
locks with 428 generated and a payable bank of 135. The historical
1975973 PUCT 1.5 ledger records 66 generated at lock 150 and a
forfeited bank of 26. [Historical gameplay](paired_search_puct16.json)

## Outcomes

| Seed | First arm | Selected locks and result | Selected attack + payable bank | Credit fit locks and result | Credit fit attack + payable bank |
| --- | --- | --- | ---: | --- | ---: |
| 626294333 | Selected | 174, died | 82 + 0 | 512, survived | 389 + 131 |
| 626294333 | Credit fit | 158, died | 73 + 0 | 339, died | 226 + 0 |
| 1975973 | Selected | 192, survived | 145 + 50 | 192, survived | 150 + 51 |
| 1975973 | Credit fit | 192, survived | 136 + 52 | 192, survived | 141 + 49 |

The original fresh game and the two repeats give three deaths for
the selected checkpoint on 626294333. The credit fit lasts longer in
all three pairings and completes two. In its death at lock 339 it
forfeits 74 banked credits. Seed 1975973 survives in both arms and
both orders of the new test. Its earlier selected-checkpoint death
did not recur.

The results vary between runs in the same order. On 626294333 the
first change in physical effect from the original fresh game occurs
at lock 52 for selected and lock 29 for the fit in the same-order
repeat. The committed MCTS work at those locks changed from 240 to
224 and from 208 to 48 simulations, respectively. The order-reversed
replay first differs at locks 64 and 44. These are repeated outcomes
on two selected challenges under a time-bounded controller.

The independent replay checked 1,951 real locks. All eight new games
resolved with zero B2B breaks, deadline misses or censors, and the
longest serialized decision was 88.06 ms. Both checkpoint fingerprints
match the original fresh panel. The live demo checkpoint stays selected.
[512 selected first](live_fork_survival_626294333_reverse01_verified.json) · [512 fit first](live_fork_survival_626294333_original01_verified.json) · [192 selected first](live_fork_survival_1975973_selected_first01_verified.json) · [192 fit first](live_fork_survival_1975973_weighted_first01_verified.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10-research
C=checkpoints/survival_live_fork_credit_01
for first in selected paired_fit; do
  uv run --no-sync python "$D/fresh_fork_projection.py" "$C" \
    "$B/live_fork_survival_626294333_${first}_rerun.json" \
    --seed-offset 15 --count 1 --cap 512 --first-arm "$first"
  uv run --no-sync python "$D/fresh_fork_projection.py" "$C" \
    "$B/live_fork_survival_1975973_${first}_rerun.json" \
    --challenge-seeds 1975973 --cap 192 --first-arm "$first"
  for seed in 626294333 1975973; do
    uv run --no-sync python "$D/verify_search_discount.py" \
      "$B/live_fork_survival_${seed}_${first}_rerun.json" \
      "$B/live_fork_survival_${seed}_${first}_verified_rerun.json"
  done
done
```
