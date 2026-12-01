# Three-lock pressure escapes in the pending-packet controller

The strongest closed2649 packet-search panel survived 11 of 16 games.
Its five losses have a short, exact escape on the recorded tape before
the fatal turn. In each case the archived first move could still survive
under some other lawful pressure sequence. This differs from the older
expanded-opening controller, where two tested choices made short-term
survival impossible even with favorable pressure.
[Strongest panel](../public-pressure-pending-search.md),
[older controller](pressure-preterminal-guard.md).

The new preserving-first intervention at seed **1956974593, lock 152**
raises exact public three-lock survival from 72.25% to 100%. The next
three actions replay legally. Under the recorded pressure stream and a
shared public continuation, it survives eight locks from this root
versus two for the archived first action. Across eight fresh paired
pressure streams, it gains 3.75 locks on average. Seven improve and one
ties. Both recorded branches in this CPU fork die before H16.
[Detailed census and key paths](pressure_packet_h3_census01.json.gz).

A timed restored run activated the guard once in two attempts. The
activation postponed death from lock 154 to 164 and added three realized
attack. The other guard run abstained and matched the four controls.

## Matched irreversible choices and public outcomes

Replay all 2,817 source decisions through QTris and independently
reconstruct the public FIFO lengths from observed boards, pending
totals and committed keys. Search the last four preterminal roots of
each fatal game. Force the archived first action in one arm and give
the other arm every reachable first move on the same recorded pressure
and piece tape. Beyond the first move both may choose freely through
the original fatal lock. This test identifies the local irreversible
choice on a fixed tape. Its own alternative can depend on future
pressure, so a separate public H3 calculation tests admission.

| Seed | Last four include an irreversible choice at | Fatal lock | Public H3 archived → best | Guaranteed first action |
| --- | ---: | ---: | ---: | --- |
| 915569661 | 33 | 35 | 85% → 100% | Spend chain |
| 1961993348 | 175 | 176 | 96.25% → 100% | Preserve |
| 1956974593 | 152 | 154 | 72.25% → 100% | Preserve |
| 404752516 | 188 | 189 | 96.25% → 100% | Preserve |
| 1988729525 | 149 | 151 | 72.25% → 88.75% | None |

Every irreversible anchor starts with zero pending rows. The test also
includes the one-row FIFO state at lock 147 of the last seed. Its fixed
tape admits survival, and the exact public H3 search timed out there
at eight seconds. Unknown hole columns are marginalized until a push
makes them visible. The solver uses the current six pieces, actual hold
advancement, reconstructed board and publicly observed packet lengths.
It scores expected survival with integer probability masses. After a
new observation the next action can change. A root spend is proposed
only when the best preserving first action falls strictly below 90%
and the spend guarantees H3.

At lock 152, the archived first action loses all H3 survival mass on
branches with one or two total new rows across the next two arrivals.
The substitute guarantees every branch in the full law. The critical
recorded arrival is one row after lock 153. The root guard's checked
adaptive sequence uses `[7,6,8,8,5,10]`, `[2,6,6,7,5,7,5,10]` and
`[6,4,10]`. The first two moves preserve B2B counter 1 and generate
zero. On lock 154, no preserving move survives any compatible push
hole. The last key clears an ordinary triple, generates 3, loses the
counter from 1 to −1 and receives zero payable surge.

The longer follow uses the exact H3 policy for its first three choices
and the same public preserving-first scalar guard in both arms after
that, through H16, death or the original horizon. It replays 726 fork
keys in 54 matched pairs. The full calculation finds four preserving
and one spending first-action substitutions in the 20 preterminal
queries. It also finds one tiny preserving improvement, 99.8594% to
100%, among eight controls drawn from distinct surviving seeds with
height at least 19. That control loses 1.625 locks on average on its
eight fresh matched tails. A short guarantee alone leaves longer
outcomes sensitive to the continuation policy.

An additional 32 independent pressure tails confirm the local benefit
at lock 152. All 32 treatment arms reach H3 versus 23 controls. Through
H16 the treatment gains 113 survival locks, or 3.53 per pair. Thirty
improve and two tie. Two treatment arms reach H8 and neither arm reaches
H16. The replay checks 337 additional keys.
[Additional tails](pressure_packet_h3_confirmation01.json.gz).

## Bounded preserve-first diagnostic

The Boolean diagnostic checks height at least 24, retains an incumbent
that can guarantee H3 when at most two total rows arrive, and proposes
a preserving first key only when it guarantees H3 under the full law.
For later steps it carries a public observation-indexed schedule. It
abstains on expiration and never initiates a root spend. The height
threshold and restricted row check were chosen after the exact audit.

The sweep tests 46 archived decisions, including 12 with pending
packets and nine in surviving games. Its sole proposed substitution is
seed 1956974593 at lock 152. The first-key and 20-branch schedule took
8.71 ms on the pinned run, within an 11.75 ms reserve measured against
the archived decision. It returned the same keys in 21 of 25 cold
repeats and abstained in four. Median elapsed time was 8.05 ms. These
are CPU diagnostic times. A preflight using the real public
collector and no neural inference verified all three certified keys
and the emergency license at lock 154.
[Guard receipt](pressure_packet_h3_guard01.json),
[restored timed fork runner](pressure_h3_live_fork.py).

## Timed restored continuations

Restore the same 151-lock prefix and use the recorded incoming tape and
selected pending-packet MCTS at 256 simulations and 16 leaves. Test
ordinary MCTS, the archived first key followed by MCTS, and the public
H3 schedule followed by MCTS, then reverse arm order. Each run proceeds
to death or the original 192-lock cap under the actual 100 ms serialized
key deadline. Independent CPU replay checked all 934 played locks,
including repeated prefixes. [Timed receipt](pressure_h3_live_fork01.json),
[independent replay](pressure_h3_live_fork01_verified.json).

| Arm | Forward last lock | Reverse last lock | Realized + terminal payable |
| --- | ---: | ---: | --- |
| Ordinary MCTS | 154 | 154 | 162 + 0 in both |
| Archived first key | 154 | 154 | 162 + 0 in both |
| Public H3 | 154, abstained | 164, activated | 162 + 0 forward, 165 + 0 reverse |

The activated schedule delivered its three keys in 12.16, 3.21 and
1.78 ms including serialization. The forward guard exceeded its own
12 ms search allowance, abstained and delivered the archived first key
in 13.95 ms. No serialized key in the six runs exceeded 82.42 ms.
The reverse guard's lock-154 triple generated the entire three-credit
gain, cancelled the one queued row and received no surge. The B2B
counter remained at −1 until death. This is
one activated matched path on one recorded pressure tape.

```sh
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
uv run --no-sync python "$P/pressure_packet_h3.py" \
  build/pc10-research/pressure-h3-census-recheck.json \
  "$D"/public_finish_retile_closed2649_pressure15_packets_{dev08,rep08}.json
uv run --no-sync python "$P/pressure_packet_h3.py" \
  build/pc10-research/pressure-h3-guard-recheck.json \
  "$D"/public_finish_retile_closed2649_pressure15_packets_{dev08,rep08}.json \
  --small-row-guard
uv run --no-sync python "$P/pressure_packet_h3.py" \
  build/pc10-research/pressure-h3-confirmation-recheck.json \
  "$D"/public_finish_retile_closed2649_pressure15_packets_{dev08,rep08}.json \
  --confirm-root
uv run --no-sync python "$P/pressure_h3_live_fork.py" \
  "$D/public_finish_retile_closed2649_pressure15_packets_dev08.json" \
  "$P/pressure_packet_h3_guard01.json" "$P/pressure_h3_live_fork01.json" \
  --verify build/pc10-research/pressure-h3-live-verified-recheck.json
```
