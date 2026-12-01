# Prospective disagreements between deployed search projections

The original alternate projection chose a genuinely different top
action at 22 of 96 prescreened fallbacks. The 14 retained roots yielded
56 matched 32-lock returns. The alternate scored 42 fewer credits in
aggregate. On the confirmation split, the two-tail switch rule gained
0.00 credits per decision on the other two tails.

The prescoring plan fixes 96 mature ordinary fallback roots from the
eight selected-arm sparse512 games. These seeds occur in neither the
training nor validation sets of the earlier fallback preference fits.
An independent seed hash assigns four seeds to discovery and four to
confirmation. The plan screens six locks per seed in each of two
bands, locks 2–224 and 257–481. The fixed gap leaves room for matched
32-lock returns. A hash of the archived seed and lock orders the eligible
locks offline. The full panel has 2,375 eligible roots. The two bands contain
993 and 1,230, respectively. [Frozen plan](deployed_top_matched_plan01.json)

The screen replays each game's factual keys through the frozen roots.
Both policies search the same public position and determinized native
world at the archived completed simulation count. The selected policy
is repeated at that same budget. The policies use the selected Sold
checkpoint and the original `survival_fork_projection_01` checkpoint.
The screen applies the production visit, prior and key ordering to
the native results and requires both top choices to pass their own
native risk gate and the public preserving gate. It retains a root
when the two selected runs both choose the archived physical class
and the alternative's top choice yields a different afterstate.

The screen runs the entire frozen pool. The highest-ranked admitted
contrast in each band continues to the return study. When just one band
qualifies, the first pair separated by at least 32 locks continues if
available. This uses only the frozen ranks and lock indices.
Selection uses neither later game earnings nor action features such as
an immediate clear or a next-clear opportunity. The receipt keeps
every screened root, simulation completion count, both native winners,
and rejection reason. Discovery and confirmation retain their original
seed assignments throughout.

## Screen and replay

Both selected runs reproduced the factual physical winner at all 96
sampled roots. All searches reached the prescribed simulation count.
The projections agreed on 74 top classes and chose distinct afterstates
on 22. Discovery yielded nine disagreements from 48 screened roots and six
retained roots. Confirmation yielded 13 from 48 and eight retained
roots. Every seed contributed at least one contrast. One qualifying
band supplied two separated roots on each of two seeds.

The CPU verifier reconstructed all 96 determinization hashes from the
factual public history and replayed their archived top classes. It also
checked that all 28 frozen keys land in the reported winning classes.
Before the timed returns, the game core
independently replayed both forced keys from all 14 exact prefixes,
checking 6,758 keys including those prefixes. All returned roots and
data remain held out from fitting.
[Screen receipt](deployed_top_matched_candidates01.json) · [Independent screen audit](deployed_top_matched_screen_verified01.json)

## Four matched tails per root

The live harness forced each top action in turn at the replayed root.
Both actions then received the same four newly sampled lawful tails
and the selected closed2649 continuation through lock 32. The planner
used the original 512-lock cap. Credit includes generated attack and
the change in payable bank. The stock adjustment adds 0.3 credits for
each additional occupied ending cell. All 112 continuations survived,
preserved B2B and completed on time. The slowest serialized move took
88.30 ms.

| Split | Roots | Paired tails | Actual attack + net bank | Alternate attack + net bank | Raw delta | Stock-adjusted delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Discovery | 6 | 24 | 619 + 207 | 584 + 199 | −43 | −37 |
| Confirmation | 8 | 32 | 808 + 264 | 799 + 274 | +1 | −29 |
| Combined | 14 | 56 | 1,427 + 471 | 1,383 + 473 | −42 | −66 |

The stock-adjusted paired seed intervals in credits per tail are
[−3.000, −0.375] for discovery and [−1.5625, −0.28125] for confirmation.
Confirmation's raw interval is [−0.750, +0.59375]. Its near-tied raw
return came with 100 fewer alternate ending cells in aggregate. The
alternate improved mean stock-adjusted return at two of six discovery
roots and one of eight confirmation roots. Both independent tail halves
agreed at all nine roots where both had a decisive sign.

The two-tail rule selects the alternate when its summed stock-adjusted
gain is positive on one half, measures the gain on the other half, and
then swaps the halves. The discovery half-tests switched 8 of 24 times
and gained +0.75 credits per decision. Confirmation switched 2 of 32
times and gained 0.00. The earlier +1.333-credit result on six archived
policy disagreements did not replicate on these confirmation roots.

The factual action branches made 41 physical perfect clears and recorded
12 following-empty paid ten-lock cycles. The alternatives made 19
clears and recorded four such cycles. Both cycle labels resolved in
46 pairs. Independent game replay checked 30,504 keys including
historical prefixes. Scalar reconstruction checked 3,584 fork keys.
[Live traces](deployed_top_matched_live32_01.json) · [Exact replay audit](deployed_top_matched_live32_verified01.json) · [Split metrics](deployed_top_matched_splits01.json)

## Reproduction

```sh
D=docs/diagnostics/2026-11-29-total-app
B=build/pc10/x86_64-e1158b6d734ca38e9569bf997221cb401789daf2ead27923108c78469513fd1a
H=1fe4847b5d08e3779dfd5715289382cbee905cd4069ad6164b5f4332b56f10e6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
uv run --no-sync python "$D/deployed_fork_selector.py" \
  "$D/sparse_projection_512_08.json" /tmp/qtris-deployed-top-plan.json \
  --matched-top
taskset -c 0-7 uv run --no-sync python "$D/deployed_fork_selector.py" \
  "$D/sparse_projection_512_08.json" "$D/deployed_top_matched_plan01.json" \
  --matched-top --device /GPU:0 --candidates /tmp/qtris-deployed-top-screen.json
taskset -c 0-7 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/sparse_projection_512_08.json" /tmp/qtris-deployed-top-live32.json \
  --frozen "$D/deployed_top_matched_candidates01.json" --run --horizon 32 \
  --limit 16 --tails 4 --guard-library "$B/visible_survival.so" --guard-sha256 "$H"
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/hybrid_recovery_forks.py" \
  "$D/sparse_projection_512_08.json" "$D/deployed_top_matched_live32_01.json" \
  --frozen "$D/deployed_top_matched_candidates01.json" --verify
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python "$D/verify_deployed_top_matched.py" \
  "$D/sparse_projection_512_08.json" "$D/deployed_top_matched_plan01.json" \
  "$D/deployed_top_matched_candidates01.json" --returns "$D/deployed_top_matched_live32_01.json"
```
