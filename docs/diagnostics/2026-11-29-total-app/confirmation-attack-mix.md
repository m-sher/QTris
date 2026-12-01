# Where the 22 confirmation credits came from

Both checkpoints completed the same sixteen clean 512-lock games. Replaying every key
separates the small overall gain by the kind of clear that earned it. Positive changes
favor the credit-weighted fit. The last column adds realized attack and the change
in payable B2B on that placement.

| Kind of clear | Selected → fit clears | Change in attack | Change in payable B2B | Change in credits |
| --- | ---: | ---: | ---: | ---: |
| Perfect clear | 307 → 333 | +158 | +26 | +184 |
| Full T-spin, excluding perfect clears | 792 → 757 | −137 | −35 | −172 |
| Other spin, excluding perfect clears | 1,086 → 1,074 | −8 | −12 | −20 |
| Remaining quads | 12 → 17 | +25 | +5 | +30 |
| Ordinary clears | 2 → 2 | 0 | 0 | 0 |
| Total | 2,199 → 2,183 | +38 | −16 | +22 |

The additional perfect-clear credit coincided with almost the same loss on full
T-spin clears. All 130 combo-multiplier attack in the selected arm and all 132 in the
fit arm came on perfect clears. Both arms had other consecutive clears, but those
clears earned no additional attack from the multiplier. The fit also ended with
50 more occupied cells across the 16 games. These counts describe different full
trajectories. They cannot assign a particular missed T-spin to a particular perfect
clear. Increasing perfect-clear frequency alone gave little indication of progress
toward 1.2 on this panel.

The scorer charges each change in payable bank to the placement where the change
occurs, including the first time the chain reaches four. Every game survived with
zero B2B breaks, so the changes sum exactly to the terminal payable bank.
[Paired confirmation](live-fork-survival-confirmation.md) ·
[By-seed ledger](confirmation_attack_mix01.json)

```sh
D=docs/diagnostics/2026-11-29-total-app
uv run --no-sync python "$D/confirmation_attack_mix.py" \
  "$D/live_fork_survival_confirm512_16.json" build/pc10-research/confirm_mix.json
```
