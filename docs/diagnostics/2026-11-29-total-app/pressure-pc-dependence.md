# Perfect clears and B2B under 15% incoming garbage

The pressure stream independently draws a packet on 15% of locks. Its size is uniform from one to four rows. Every game starts from reset and is scheduled for 192 locks. The attention checkpoint is `checkpoints/survival_sold_pc18_distill_01`, with up to 256 MCTS simulations and 16 leaf evaluations per round.

## Scoring attribution on the archived 16 seeds

| Setting | Survived | PCs | Attack on PC moves / all generated | Same-move PC premium | Payable B2B levels built on PC moves |
|---|---:|---:|---:|---:|---:|
| No incoming | 16/16 | 135 | 869 / 2,539 (34.2%) | 615 (24.2%) | 133 / 800 |
| 15%, 1–4 rows | 11/16 | 7 | 43 / 2,717 (1.6%) | 27 (1.0%) | 4 / 491 |

The premium re-scores the executed move using its actual line and spin type, incoming combo and B2B, and excludes a hypothetical surge. It measures the immediate change in generated attack. The bank column counts the levels added on a PC in the final payable chain of a surviving player. The first difficult clear establishes the chain at level zero.

With pressure, all four survivors above 1.2 total APP had zero PCs and zero B2B breaks. Seed 949150041 earned 201 generated attack (100 from full T-spins, 75 from quads, 26 from non-T spins) and 56 payable over 192 played locks. The local PC planner supplied its first two moves. QTris attention-guided MCTS chose all 190 others. After the first actual garbage rise, the pressure games reached only two PCs in 2,683 placements. The strongest archived pressure seed can be watched in `uv run demo --replays` under `Closed2649 PC10 + pending MCTS (replication)`.

The packet-on results and per-game scores are in [the independent pressure replay](public_finish_retile_closed2649_pressure15_packets_pooled16_verified.json). The [pressure](pc_attack_share_closed2649_pressure_pooled16.json) and [zero-garbage](pc_attack_share_certain_and_closed_01.json) attribution files retain the same-move counterfactuals.

At zero garbage, an earlier [same-run comparison](public_finish_salvage_replication_08.json) measured the planner's effect on later play as well as its direct PC bonuses. The earlier planner raised total APP from 0.99609 to 1.03581 across eight paired seeds, with all games surviving and no misses. It made 55 PCs, while attention/MCTS alone made two. For closed2649, separately archived controls on the same 16 zero-garbage seeds scored 0.99935 versus 1.08691 with the planner. Eight of those controls used a standalone MCTS harness. [Standalone controls](pcprior0_anytime_heldout16leaves_08.json) and [paired controls](public_closed_lookup_anytime256_fresh08.json).

## Matched planner comparison

The two players share the warmed attention/MCTS fallback, resetting gameplay state for each game. One uses the live closed2649 PC planner with its opening, repairs and fallback finishes. The other uses the evaluation control with all those paths disabled. MCTS can still choose a legal perfect clear. Every pair receives the same raw bag and potential incoming packets. Arm order alternates across seeds. The fallback inherits the normal live time allocation of each path, so this comparison includes the time spent attempting a PC.

| Planner | Reached 192 | Died | Censored | Played locks | Generated | PCs | Attack on PCs | B2B breaks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| On | 12/16 | 4 | 0 | 2,903 | 2,742 | 8 | 49 | 9 |
| Off | 11/16 | 4 | 1 | 2,586 | 2,511 | 0 | 0 | 5 |

With the planner on, survivors ended with 464 payable B2B. Total APP was 1.10437 per played lock and 1.04362 per scheduled lock. PCs supplied 1.8% of generated attack on their moves and 1.1% through the same-move scoring premium. With the planner off, seed 404752516 stopped alive after 85 locks because the next decision took 101.205 ms. The 16-game total APP is therefore censored for that arm.

On the 15 seed pairs where both outcomes are known, both arms survived 11. The planner earned more credits on five seeds and gained 95 credits overall, or 0.03299 per scheduled lock (1.03681 versus 1.00382). The paired seed-bootstrap 95% interval for that difference is −0.12257 to +0.20313. On these seeds the planner-off arm produced 1.15594 APP per played lock and the planner-on arm 1.10144. The different denominators reflect earlier deaths in some games. Direct PC scoring under pressure was low. The sample leaves the overall planner advantage uncertain.

Neither arm reached the archived individual record. In this rerun, the prior record seed 949150041 died on lock 131 with the planner on. The recorded and new move histories first differ at lock 32, where the deadline-limited MCTS completed 224 and 208 simulations respectively. Use the gallery for the exact record. [Executed games](pressure_pc_ablation16.json) and [independently replayed outcomes](pressure_pc_ablation16_verified.json).

To reproduce the measurement from the checkout root:

```bash
D=docs/diagnostics/2026-11-29-total-app
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python "$D/pressure_pc_ablation.py" run /tmp/qtris-pressure-pc.json \
  "$D/public_finish_retile_closed2649_pressure15_packets_dev08.json" \
  "$D/public_finish_retile_closed2649_pressure15_packets_rep08.json"
uv run --no-sync python "$D/pressure_pc_ablation.py" verify /tmp/qtris-pressure-pc.json \
  /tmp/qtris-pressure-pc-verified.json
```
