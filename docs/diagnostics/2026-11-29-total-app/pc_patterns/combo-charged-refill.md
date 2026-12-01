# A charged refill for the two-T combo

The five-lock combo earned 20 credits in nine initialized geometries.
All 72 fresh refill tails restored starting material in ten more locks,
giving 20 credits over 15 locks at equal stock. None restored the same
board, even when ending hold could change. The reset-arming search found
four high-stock starting boards, but each reached a hold and bag phase
with zero lawful public previews for its burst. The sample establishes
the material-balanced scoring mechanism from a staged position and
leaves a reachable repeatable cycle unproved.

## Geometry and score

The [reverse generator](combo_refill_motif.py) started from 64 distinct
low-stock boards reached in the verified
[closed2649 development games](../public_finish_retile_closed2649_dev08.json).
It reconstructs possible prior boards by inserting cleared rows and
subtracting a legal tetromino footprint. Native keys must reproduce
the proposed output board, spin, line count and score. The search uses
a height limit of 12, up to 30,000 native queries per reverse layer, and
a bounded geometry and played-word frontier. It returned 640 exact
geometries with prescribed native placements covering 117 played
words. At several layers it left other proposals unqueried.

The first three clears are non-T difficult singles. A full T-spin
single and double follow immediately. With a mature unbroken bank
and no initial combo, the generated sequence is 1, 1, 1, 4, 8.
Bank growth adds one each. The last two clears contribute one and
three combo credits over their ordinary base. Six rows consume
60 cells while five placements add 20, depleting 40 cells.
The rebound must restore those 40 cells before assigning a sustainable
rate. This is the literal scored burst anticipated by the
[five-bag report](recurrent35.md).

## Arming from reset

The [arming search](combo_refill_play.py) uses verified reset prefixes
at mature occupied-hold positions. It tests only no-clear additions
to the proposed board. A loose shape inclusion check, exact
tetromino inventory cover, and native path search form progressively
stronger tests. The discovery scan used the original subsequent
order and three separate lawful hypotheses per eligible prefix pair.
Accepted keys replay through both independent scoring and the
production game core. Modified tapes keep the exact consumed
prefix and preserve seven-bag law.

| Arming comparison | Results |
| --- | --- |
| Score-neutral no-clear arming | Four boards reached from 989 archived candidate roots and 34,426 subset-compatible pairs. The arming proofs replayed 409 total locks from reset. |
| Exhaustive public preview census on those four armed states | 0 of 5,040, 1,008, 2,520 and 1,680 lawful six-piece previews could supply even the prescribed played word. No burst on 256 separately sampled orders. |
| Arming with the future word explicitly supportable | Of 137,704 lawful setup-order test instances, 111,971 failed the reachable hold/bag-phase condition. Of the remainder, 25,712 failed exact static tile inventory and 21 exhausted the corresponding physical build. Zero witnesses. |
| Joint placement and legal order search | 187 pairs passed a loose joint supply screen. 121 exhausted, 66 hit the 360-node cap. No qualified arm. |
| Arming directly from each statically refillable geometry's archived low exit | The six targets supplied three statically feasible actual-prefix cases even allowing positive starting combo. All three exhausted, with 483 build states expanded in total. |

The four geometries that armed from reset contained 44 cells. They
needed nine or ten actual nonclears beyond the recorded prefix.
Their exact raw phase and held piece are retained in the artifact.
The support census checks each lawful revealed sequence with hold,
independently of later unknown draws. Some templates require repeated
non-T types early as well as two Ts late. A board's physical witness
and its executable order are both needed at the same state.

## Paying the refill

For a ten-lock refill without a clear, every surviving cell from
the burst exit must still occupy the same position in the armed
target. This is true for 547 of the 640 generated targets.
Only six can tile the remaining 40 cells even with unrestricted
piece counts. Five survive a simplified cap of three copies per type.
This static inventory test ignores placement order and SRS and can
only establish an upper bound for these generated geometries.

The [initialized control](combo_refill_initialized01.json) takes those
six geometries and three others. Each gets a lawful public preview
and hold that allow its native burst using only already visible
pieces. For example, the first uses T in hold with
`L L S I T J` displayed, and places `L L S T T`.
The production replay starts at the staged 44-cell board, not at an
earlier reset. The five keys spend 40 cells, produce
15 attack and increase the payable bank by five.

Each of the nine programs then gets eight distinct independently
generated tails beyond its fixed public preview. The common
refill picks a safe nonclear by board cost at each new observation.
It restores 44 cells on all 72 runs with ten actual placements.
All 1,080 locks passed independent movement and payoff checks and
game-core replay. The resulting material-matched credit is
`(15 + 5) / (5 + 10) = 1.333` per lock. This charges the
material spend without granting any attack or bank gain for refill.

Exact restoration to the same board and held piece failed the
static inventory bound on all 72 tails. Dropping the ending-hold
constraint leaves one statically compatible tail, and its native
refill search exhausts. The achieved charged rate ends on a
different board and does not establish a repeatable public policy
or the 35-lock bag-phase cycle.

## Artifacts

[Reverse geometry](combo_refill_motifs01.json) ·
[Armed board proof](combo_refill_armed01.json) ·
[Armed public supply](combo_refill_public_trials01.json) ·
[Supply-constrained arming](combo_refill_armed_supply01.json) ·
[Joint arming](combo_refill_armed_joint01.json) ·
[Archived-exit arming](combo_refill_own_exit01.json) ·
[Initialized keyplay](combo_refill_initialized01.json)

```bash
D=docs/diagnostics/2026-11-29-total-app
P="$D/pc_patterns"
source="$D/public_finish_retile_closed2649_dev08.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$P/combo_refill_motif.py" "$source" \
  "$D/public_finish_retile_closed2649_pooled16_verified.json" /tmp/combo-motifs.json
uv run --no-sync python "$P/combo_refill_play.py" arm "$source" /tmp/combo-motifs.json \
  /tmp/combo-arm.json
uv run --no-sync python "$P/combo_refill_play.py" test "$source" /tmp/combo-arm.json \
  /tmp/combo-public.json
uv run --no-sync python "$P/combo_refill_play.py" arm "$source" /tmp/combo-motifs.json \
  /tmp/combo-arm-supply.json --require-supply
uv run --no-sync python "$P/combo_refill_play.py" joint "$source" /tmp/combo-motifs.json \
  /tmp/combo-arm-joint.json
uv run --no-sync python "$P/combo_refill_play.py" joint "$source" /tmp/combo-motifs.json \
  /tmp/combo-own-exit.json --own-exit --node-cap 2500
uv run --no-sync python "$P/combo_refill_play.py" initialized /tmp/combo-motifs.json \
  /tmp/combo-initialized.json
```
