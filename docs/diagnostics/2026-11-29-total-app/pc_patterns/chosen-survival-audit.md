# Survival after a chosen lock

Seed 1975973 died at lock 150 in the public closed2649 `c_puct=1.5` panel. It generated 66 attack and forfeited a bank of 26. The same seed survived 192 locks in the `c_puct=3.0` panel with 147 generated and 47 payable. The two trajectories had already diverged at lock 29.

## Six public pieces

The native search checked the recorded first action at all 42 roots with occupied hold, bank at least four and stack height at least 19. The first 37 have a surviving continuation through the five remaining previewed pieces. The five roots at locks 146–150 have no such continuation. Even allowing all first actions, subsequent bank breaks and 400 enclosed holes, their six-lock searches exhaust. At lock 147 a different first action preserves B2B and survives four locks, but no action reaches five, so the shorter result only postpones the failure within the six-lock window.

The legacy guard independently reports a preserving first move at lock 145 and no eligible rescue at locks 146–150. The factual lock 145 also has a six-lock preserving continuation. The subsequent archived actions depart from that continuation. Each positive contested route used the actual 50-hole rule and replayed its keys against the scalar rules and game core. The audit builds a standalone library.

## Next two lawful reveals

The revealed-seven-bag mask came from the public piece history, including the extra reveal on first hold. At locks 140–143 the factual first action leaves an executable six-lock continuation after every lawful seventh piece. At lock 144 it fails on one of four seventh pieces. A different bank-preserving first action, `6 7 8 8 2 10`, survives all four possibilities with the actual hole limit. Its response to each possible seventh piece also survives every possible eighth piece. The second action is common within each seventh-piece branch, so it does not depend on the eighth piece before it appears. The four seven-lock receipts and twelve eight-lock receipts include later bank breaks and were independently replayed.

The real seventh reveal at lock 144 was 1, one of the three values the factual first action can survive. The actual seventh reveal at lock 145 was 4, on which the chosen action exhausts. No bank-preserving first action at lock 145 supports all three legal reveals. At lock 146 all six-lock searches already exhaust.

The two timed forks at lock 144 restored the same 143-lock prefix and used ordinary public replanning after the forced first action. The factual first died at lock 150 with 66 generated and no payable bank. The alternate died at lock 151 with 95 generated and no payable bank after one break. Reversing order reproduced both outcomes with no deadline misses. All keys in all four complete traces were independently checked. The longest timed choice was 81.88 ms.

## Earlier clearing route

Lock 127 offers a six-lock, bank-preserving route using the original first action. The search found it in 515 tested lock edges using only the active piece, occupied hold and five previews. Through lock 132 it clears two rows, generates 4 attack and leaves bank 27, height 19 and two enclosed holes. The factual six locks clear one row, generate 3 and leave bank 26, height 20 and two enclosed holes. This is a physical progress certificate for one retrospectively selected root.

Two timed repeats restored the same 126-lock prefix and played either the factual six locks or the certified public route. Both arms returned to the ordinary controller at lock 133. In both repeats the recovery arm spent the bank at lock 146 and died at lock 153 with 95 generated and zero payable. The factual arm first died at lock 151 with 95 generated after a break at lock 145. In reverse order it died at 150 with 66 generated and no break. All eight complete lock-127 and lock-144 fork episodes passed an independent replay of 1,209 keys. The longest timed choice across both pairs was 82.92 ms. The intervention delayed death by two or three locks at the earlier root, and neither arm survived to 192.

## Reproduction

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
B=build/pc10-research
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
gcc -O3 -std=c99 -fopenmp -shared -fPIC "$P/chosen_survival.c" tetrisenv/TetrisEnv/pathfinder.c -lm -o "$B/chosen_survival.so"
uv run --no-sync python "$P/chosen_survival_audit.py" "$D/paired_search_puct16.json" "$B/chosen_survival.so" "$B/chosen_survival_repeat.json"
uv run --no-sync python "$P/revealed_survival_audit.py" "$D/paired_search_puct16.json" "$B/chosen_survival.so" "$B/revealed_survival_repeat.json"
uv run --no-sync python "$P/visible_recovery_audit.py" "$D/paired_search_puct16.json" "$B/chosen_survival.so" "$B/visible_recovery_repeat.json"
uv run --no-sync python "$D/chosen_survival_fork.py" "$D/paired_search_puct16.json" "$B/chosen_survival_fork144_repeat.json"
uv run --no-sync python "$D/chosen_survival_fork.py" "$D/paired_search_puct16.json" "$B/chosen_survival_fork127_repeat.json" --lock 127 --recovery-receipt "$B/visible_recovery_repeat.json"
```
