# Survival-first player

The headless evaluator and both demos use the same controller. It reads the player's bottom 24 rows, active and held pieces, five previews, B2B, combo and pending total. It tracks its own history, generates executable key sequences, and scores up to 128 candidate afterstates in one CPU inference request. [Objectives and scoring proofs](<reports/Survival-first neural player.md>)

## Train and play

From the repository root, rebuild the native extensions and create a small checkpoint.

```bash
(cd tetrisenv && uv run python setup.py build_ext --inplace)
uv run survival-first train --chance 0.15 --output checkpoints/survival_first
uv run survival-first evaluate --checkpoint checkpoints/survival_first --episodes 3 --steps 192
uv run demo --controller survival-first --checkpoint checkpoints/survival_first
uv run demo --controller survival-first --mode 1v1 --checkpoint checkpoints/survival_first
```

Training requires a fresh output directory. To continue a checkpoint, supply `--initial` and a different `--output`. This restores model weights and Adam state, freezes the input checkpoint as the collector's continuation policy, and writes a new bundle. A 1v1 demo uses the supplied player on both sides by default. Use `--opponent` for a different survival-first bundle. The existing MCTS demo and trainer retain their own checkpoint format.

A training root contains a public position, its recent history, candidate features, outcome labels and supervision masks. The collector forces selected first moves in copies of the same game, then lets the frozen policy play the remaining locks of the 24-lock window. Raw piece draws stay paired when empty hold advances the queue. External arrivals stay paired by lock. The file for each root records its seed, lock index, continuation policy, pressure law and trace source. Unknown labels carry zero weight. Censored continuations still contribute the survival observations they actually reached.

The bundle contains `training.npz` with optimizer state, `player.npz` with portable CPU weights, `examples/` with paired examples, and `run.json` with the rules and policy versions. The loader verifies weight and provenance agreement before play. The NumPy inference worker uses a Linux-local memory mapping and a single outstanding request. On timeout the controller returns an already verified action when available. A missed 100 ms deadline or failure to produce a legal action ends the evaluation episode and is counted separately from death.

## Defensive breaks

Immediate rescues require complete coverage of possible preserving moves. Ambiguous hidden rows can restrict the generator to provable direct placements. An omitted keep prevents a forecast license. In ordinary play the risk head helps rank preserving moves. A more aggressive spending rule requires independent qualification.

```bash
uv run survival-first qualify --checkpoint checkpoints/survival_first \
  --chance 0.15 --groups pending no_pending --seed 876234 --episodes 256 --steps 192
```

Freeze the checkpoint, candidate groups and reference law before qualification. Use fresh seeds and, for `--traces`, a directory of distinct held-out trace files. The audit selects an observation time independently of the rollout in each sampled episode. Earlier forecast proposals use the same controller that would ship. At a sampled proposal it compares the selected break with all keeps in matched continuations. A censored keep cannot count as a death and a censored break counts against the proposal. The audit requires the simultaneous 95% lower bound on best-keep mortality to exceed 10% and the lower bound on its reduction to exceed five percentage points.

`qualification.json` records the outcome once for that bundle. All proposed groups must pass. Qualification applies to the audited pressure law, trace corpus, and lock window from reset. It supports a group-level decision. An unaudited checkpoint can still perform exact immediate rescues. Responsive 1v1 play uses immediate rescue rules because the exogenous calibration does not cover opponent-dependent arrivals.

## Read the evaluation

Use `--seed 0 --episodes 3 --steps 192` for the historical no-garbage comparison. Use separate seeds and a longer `--steps` horizon for durability. The report includes deaths, every break, bank trajectory, time to reactivate, actual combo uplift, and setup bursts with at least two non-clears followed by at least three difficult clears and positive combo uplift. The latency distribution covers observation read through the serialized key buffer, with startup reported separately. Passing the pipeline smoke establishes that the player can train, reload and play. Strength requires surviving and exceeding 1.1 productive APP with autonomous setups.

Every APP denominator counts all locked pieces. Realized attack is the attack the
scorer generated before garbage cancellation. It sums productive attack on difficult
clears, ordinary attack and surge already paid. `terminal_surge_potential` is the final
B2B counter when it is at least 4, and zero otherwise.
`cashable_terminal_surge_potential` is zero after death and equals the terminal
potential for a live ending. `realized_plus_cashable_app` adds that cashable potential
to realized attack and divides by locks. A break resets the bank, so the same surge
cannot contribute to both its realized payout and the potential.
`outgoing_attack_on_surge` counts attack left after cancellation on surge-producing
locks.

### Pretrained placement policy

Use `--controller legacy-attention` with a placement checkpoint prefix or directory
to evaluate the pretrained placement policy behind the same exact survival gate.
The controller scores up to 128 executable placements in one warmed CPU attention
pass. It ranks admitted placements by raw policy logits, after preferring placements
that are certainly safe. Incomplete coverage, over-capacity positions and inference
that runs past its deadline use the exact fallback.

```bash
uv run survival-first evaluate --controller legacy-attention --checkpoint PLACEMENT_CHECKPOINT
uv run demo --controller legacy-attention --checkpoint PLACEMENT_CHECKPOINT --garbage-chance 0
```

Use `demo --mode 1v1` with `--opponent OTHER_PLACEMENT_CHECKPOINT` to compare two
placement checkpoints. Without `--opponent`, both sides use the supplied checkpoint.
Checkpoint loading and CPU warmup happen before the first game. Headless evaluation
reports the resolved checkpoint prefix and its startup time.

### First local smoke result

The first bundle at `checkpoints/survival_first` contains six optimizer updates from 18 paired continuations under a 0.15 arrival probability. On the Ryzen 7 9800X3D it played 227 decisions across nine evaluation episodes with no measured deadline miss. The slowest decision was 48.65 ms. A separate 69-candidate position took 6.27 ms with inference and 97.22 ms with the inference process stopped. All nine games ended in death with zero productive APP. The bundle has no qualified forecast groups. Per-episode results, latency distributions and the checkpoint fingerprint are in `checkpoints/survival_first/verification.json`.

## Zero-garbage imitation pilot

`survival-first imitate` first trains a placement ranker on fallback games. It then freezes those weights, plays fresh games with that learner and labels each visited position with the fallback's exact key sequence. The second training stage combines both datasets. Each training root includes every enumerated legal candidate. The loss compares the selected key sequence against the other candidates at that root. The ranker uses the same 32-wide attention encoder and public inputs as the outcome model.

```bash
uv run survival-first imitate --output checkpoints/my_imitation_run
uv run survival-first review-imitation --checkpoint checkpoints/my_imitation_run
uv run demo --controller survival-first --checkpoint checkpoints/survival_imitation_01 --garbage-chance 0 --seed 1
```

The output directory must be fresh. The bundle contains the frozen first-stage player in `collector.npz`, the final weights and optimizer, and one compressed example file per training seed. Each file records the teacher and executed keys and the candidate indices at each lock. Candidate arrays from successive locks are concatenated along their first axis. Slice them with adjacent `candidate_offsets`. Ordinary ranked play applies exact survival and B2B protections before comparing logits. Forced rescues use exact evidence. Above the single-request capacity of 128, the player takes the exact fallback over the enumerated candidates. The ranking model has no forecast spending authority.

The paired review runs both players from reset on each held-out seed. It compares capped locks, deaths, surviving activation, growth beyond activation, every break, timing and inference coverage. Productive APP charges every lock. The common-prefix APP comparison truncates both games on each seed to the shorter game. The historical three seeds can be reviewed separately with `--seed 0 --episodes 3`.

### First pilot result

The local candidate in `checkpoints/survival_imitation_01` used seeds 20000 through 20063, 3,813 labeled positions and 2,340 optimizer updates. On fresh zero-garbage seeds 24000 through 24011 with a 192-lock cap, it failed the survival and B2B comparisons.

| Measure | Imitation | Fallback |
| --- | ---: | ---: |
| Mean locks played | 56.0 | 76.4 |
| Games surviving the cap | 0/12 | 0/12 |
| Games activating B2B before death | 10/12 | 12/12 |
| Games growing B2B after activation | 6/12 | 9/12 |
| Productive attack / locks | 10/672 | 75/917 |
| Pooled productive APP | 0.0149 | 0.0818 |
| Breaks / paid setup combos | 0 / 0 | 0 / 0 |

Inference ran on 656 of 672 decisions. Four used the capacity fallback and 12 were forced losses. Maximum observed learner decision latency was 11.53 ms with zero misses. Over the 664 common-prefix locks, productive attack was 10 versus 56. On historical seeds 0, 1 and 2, the candidate played 42, 75 and 65 locks. The fallback played 67, 122 and 73.

On eight separate diagnostic seeds, 23000 through 23007, the final player matched the fallback's exact keys on 74 of 376 visited positions. Of the 302 disagreements, 291 chose a higher board cost at the same immediate death status, resulting bank and productive attack. The other 11 tied on cost and those priorities. The cost sums column heights, twice adjacent height differences and eight times the number of enclosed holes. This identifies the criterion the player missed. The effect of any individual placement on later death requires a matched continuation.

The original smoke checkpoint remains the default. The pilot bundle includes per-game results in `review_held_out.json` and `review_historical.json`, per-action comparisons in `action_diagnostic.json`, and training configuration and provenance in `run.json`.

## Placement attention with and without search

Plain `uv run demo` uses the placement MCTS controller. The
`legacy-attention` controller loads a placement checkpoint and makes one policy
evaluation per ordinary decision. It selects among reachable placements admitted
by the immediate survival and bank rules. The native pathfinder also supplies the
keys. The paired fits started from the MCTS-trained `1v1_placement_az/ckpt-1325`
weights and changed the placement ranking using offline matched continuations.

```bash
uv run demo --controller legacy-attention --checkpoint checkpoints/survival_pairs_01 --garbage-chance 0
```

On the same 24 development seeds from reset, zero garbage, capped at 384 locks:

| Single-pass checkpoint | Survived cap | B2B breaks | Realized attack | Payable ending bank | Locks | Total APP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ckpt-1325 | 2/24 | 7 | 2,822 | 85 | 5,299 | 0.549 |
| survival_pairs_01 | 6/24 | 7 | 3,103 | 506 | 5,682 | 0.635 |
| survival_pairs_02 | 6/24 | 4 | 3,188 | 525 | 5,994 | 0.619 |

These figures come from batched native rollouts. The two fitted players tie on
survival count. The second played more locks and broke B2B less often, while the
first had higher pooled total APP. Neither passes the zero-garbage acceptance run.
The measurements and per-game records are in
`docs/diagnostics/2026-11-29-total-app/comparison01.json` and `comparison02.json`.

## Active-bank geometry residual

The optional `checkpoints/survival_pairs_02_active_geometry` bundle pairs the frozen
`survival_pairs_02` weights with the `trajectory_active02.npz` geometry residual.
The loader checks the residual payload, model shards, index, and objective profile against
the manifest. The residual adds to the attention logits when the board is fully known,
the B2B bank is active, and pending garbage is zero. Exact admission still governs play.

```bash
bundle=checkpoints/survival_pairs_02_active_geometry
uv run survival-first evaluate --controller legacy-attention --checkpoint "$bundle" \
  --geometry-residual "$bundle" --chance 0 --episodes 4 --steps 192
uv run demo --controller legacy-attention --checkpoint "$bundle" \
  --geometry-residual "$bundle" --garbage-chance 0
```

The same parent model can be supplied from `checkpoints/survival_pairs_02` with the
geometry bundle selected explicitly. In a demo duel with an explicitly supplied
`--opponent`, the option applies to the primary player. A self-play duel uses the same
configuration for both sides.

On the 24 development seeds capped at 384 locks, the residual survived 7 games,
made 3 B2B breaks and reached 0.631 total APP. Its parent survived 6 games,
made 4 breaks and reached 0.619. The native rollout records are in
`docs/diagnostics/2026-11-29-total-app/comparison_trajectory_active02.json`.

The evaluation JSON records `hold_uses`, `hold_swaps` and `first_hold_lock`
from the serialized actions that reached the game. Lock numbers start at one.
On zero-garbage seeds 0, 1 and 2, the active geometry bundle used hold on
71/192, 84/192 and 48/144 locks. It survived the first two games, with zero
B2B breaks and zero deadline misses across the three. Use the same bundle for
the policy and its residual.

```bash
P=checkpoints/survival_pairs_02_active_geometry
uv run demo --controller legacy-attention --checkpoint "$P" --geometry-residual "$P" --garbage-chance 0
```

## Single-pass placement attention on eight matched seeds

The distilled checkpoint uses Sold Slear rankings during training. In live play,
QTris enumerates reachable placements, applies the survival and B2B rules, and
chooses keys with one QTris attention pass. MCTS and the training teacher are
absent from this inference path.

Each game starts from reset with zero garbage and a 192-lock cap. Rates pool the
locks actually played. A death forfeits the terminal bank.

| Checkpoint | Survived | Locks | Generated APP | Banked APP | Total APP |
| --- | ---: | ---: | ---: | ---: | ---: |
| `survival_pairs_02` | 5/8 | 1,432 | 741/1,432 = 0.5175 | 209/1,432 = 0.1459 | 0.6634 |
| `survival_pairs_02_active_geometry` | 5/8 | 1,460 | 766/1,460 = 0.5247 | 197/1,460 = 0.1349 | 0.6596 |
| `survival_sold_pc18_distill_01` | 7/8 | 1,514 | 819/1,514 = 0.5410 | 274/1,514 = 0.1810 | 0.7219 |

All three recorded zero B2B breaks, zero deadline misses and zero combo uplift.
The distilled policy used hold 563 times. Its one death came on lock 170 of
seed 1598700229. On seed 1022328764 it generated 119 attack and finished with
45 payable bank, or 0.8542 total APP. Select **Sold-distilled single-pass
attention** in the replay gallery to watch that game.

```bash
uv run demo --replays
uv run demo --controller legacy-attention --checkpoint checkpoints/survival_sold_pc18_distill_01 --garbage-chance 0
```

Per-game results are in
`docs/diagnostics/2026-11-29-total-app/sold_pc18_distill_holdout01.json` and
`docs/diagnostics/2026-11-29-total-app/own_active_geometry_matched08.json`.

An experimental geometry correction fitted on the distilled player's own
continuations survived 7/8 on the same seeds. It saved seed 1598700229, where it
earned 130 generated attack plus 47 bank over 192 locks (0.9219 total APP).
It also introduced a death on seed 2087594791 and a B2B rescue on the final
lock of seed 1022328764. The pooled result was 843 generated and 237 banked
over 1,491 locks (0.7243 total APP), with zero combo uplift. The plain
distilled checkpoint keeps priority under the survival and B2B objectives.
The gallery entry **Distilled attention with fitted active geometry** shows
the 0.9219 game. All eight experimental traces are in
`docs/diagnostics/2026-11-29-total-app/distilled_active_geometry01/evaluation.json`.

## QTris placement attention driving MCTS

The single-pass player measures what the policy has learned by itself. To
measure the contribution of search, load the same placement checkpoint in
first-party QTris PUCT. Attention supplies root and leaf move priors, the
state critic supplies the leaf value, and the risk head guides admission.
The public evaluator reconstructs the board and samples a compatible future
from visible pieces and reveal history. It executes real keys behind the
survival and B2B gate. The default demo supplies its live simulator directly
to MCTS, which also gives search the simulator's hidden bag and RNG.

The comparison uses `survival_sold_pc18_distill_01`, the same eight seeds from
the single-pass comparison, zero garbage and a cap of 192 locks per game.
The 256-simulation arm measures strength with its clock running past 100 ms.
The other fixed-budget search arms stop at the first late decision in each game.

| Player | Caps | Deaths | Deadline stops | B2B breaks | Generated APP | Banked APP | Total APP | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Attention, CPU | 7 | 1 | 0 | 0 | 0.5410 | 0.1810 | 0.7219 | 6.8 |
| Attention, RTX 3080 Ti | 7 | 1 | 0 | 0 | 0.5410 | 0.1810 | 0.7219 | 6.2 |
| 16 simulations, CPU | 1 | 7 | 0 | 1 | 0.3583 | 0.0366 | 0.3949 | 62.3 |
| 96 simulations, RTX 3080 Ti | 6 | 0 | 2 | 0 | 0.7500 | censored | censored | 62.9 |
| 128 simulations, RTX 3080 Ti | 6 | 0 | 2 | 0 | 0.7444 | censored | censored | 81.0 |
| Adaptive search, RTX 3080 Ti (72 ms search budget) | 7 | 0 | 1 | 0 | 0.7376 | censored | censored | 64.4 |
| 256 simulations, RTX 3080 Ti | 8 | 0 | 0 | 0 | 0.7767 | 0.2220 | 0.9987 | 157.9 |

The CPU and GPU attention-only controls matched each seed’s bank trajectory,
attack, deaths and breaks. The adaptive test used up to 128 simulations with
a 72 ms search budget. It recorded one 144.8 ms key return and zero deaths.

The 256-simulation player generated 1,193 attack and finished with 341 payable
bank across 1,536 locks. All 1,536 decisions exceeded 100 ms. Its strongest
saved game generated 155 and finished with 42 payable bank (1.0260 total APP).
Select **QTris attention + MCTS · 256 simulations (over 100 ms)** in
`uv run demo --replays`. Every evaluated arm above earned zero combo uplift.

To reproduce the full-strength public evaluation, use a fresh output path.
Add `--enforce-deadline` for the strict timing comparison.

```bash
D=docs/diagnostics/2026-11-29-total-app
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 \
uv run --no-sync python "$D/public_mcts.py" checkpoints/survival_sold_pc18_distill_01 \
  /tmp/qtris-public-mcts-256.json --device GPU --sims 256 --leaves 8 --steps 192 \
  --seeds 111650951 175187614 2087594791 1598700229 1022328764 713490333 142711992 264105543 --save-keys
uv run --no-sync python "$D/public_mcts_review.py" /tmp/qtris-public-mcts-256.json
```

### Search credit for the payable bank

Use `--total-attack-credit` with the public MCTS evaluator to give each
searched edge its generated attack plus the change in payable bank. A bank
of 4 or more is worth its full counter. On a dying edge its ending value is
zero. Cashing an existing surge moves that amount from the bank to generated
attack exactly once. The search still discounts future edge credits by 0.97
and bootstraps from the original checkpoint’s attack head.

On the same eight 192-lock games, 256 simulations per move generated 1,173
attack plus 395 payable bank, for **1.0208 total APP**. All eight finished
with zero breaks. The original reward gave 1,193 plus 341, or 0.9987.
The new reward gained 34 net credits and one line of combo uplift. Every
256-simulation decision exceeded the live deadline in both arms. Replaying
the unmodified reward on the rebuilt native engine reproduced all 192 keys,
boards and effects on the first matched seed.

For the live GPU test add `--anytime --sims 128 --search-budget-ms 72
--enforce-deadline --freeze-warm-heap`. The dedicated evaluator puts the
warmed Python object graph into the permanent GC generation and leaves
automatic collection enabled for gameplay allocations. Without this option,
a generation-two collection overlapped 109.5 ms of a late 136.1 ms key
return. With it, all eight games finished without a death, break or
deadline miss. The policy generated **1,118 attack plus 377 payable bank
over 1,536 locks** (0.7279 generated, 0.2454 banked, **0.9733 total APP**).
Median latency was 64.6 ms and maximum latency was 68.0 ms. This cohort
earned zero combo uplift. Wall-clock search can complete different numbers
of simulations on repeated runs.

The diagnostic directory contains `distilled_mcts_total256_gpu08.json` for
full strength and `distilled_mcts_total_anytime72_frozen_gpu08.json` for live
play. Both include the public piece vectors, keys, board and scorer effect on
every lock. `public_mcts_review.py` verifies the board, draws and score
independently and can archive the strongest surviving game with `--archive`.

### Live public MCTS demo

Use the distilled checkpoint with the same adaptive search controller as the
live GPU evaluation. The demo picks GPU when TensorFlow sees one and otherwise
uses CPU. It gives search 72 ms, uses total attack credit, and freezes the
warmed object graph while playing. The game loop times through executable key
serialization and stops if a decision exceeds 100 ms.

```bash
uv run demo --controller public-mcts --checkpoint checkpoints/survival_sold_pc18_distill_01 \
  --max-game-steps 192 --seed 111650951
```

Public MCTS supports solo play on the standard board and defaults to zero garbage.
The demo defaults to 128 simulations, eight leaves per round, one OpenMP
and OpenBLAS thread, and two intra-op and one inter-op TensorFlow threads.
It respects thread counts already set in the launch environment.
It reconstructs its search position from the player's observations and
samples a compatible bag from public history. The tested deadline result
applies to the measured GPU, checkpoint and zero-garbage cohort.

### Learning from first-party search

The 256-simulation QTris teacher played 12 new zero-garbage games. All
reached 192 locks and kept B2B. The teacher generated 1,755 attack and
ended with 590 payable bank, or 1.0178 total APP. Real-key replay verified
all 2,304 teacher decisions and their scoring effects. Every decision
exceeded the 100 ms live deadline.

The first training pass allocated nine whole games to fitting and three to
validation. One candidate learned the teacher’s move-visit distribution in
the attention model’s final policy projection. A second candidate fitted its
final value projection on 64-lock returns with discounted generated attack
and bank changes. The unchanged network supplied the bootstrap at the end
of each window. See `public-mcts-training.md` in the diagnostic directory
and `paired_fit.json` in each resulting checkpoint directory.

The unchanged checkpoint and both fitted checkpoints then played eight
fresh games at 128 simulations and eight leaves per round. Each completed
all 1,536 locks with zero deaths, zero breaks and zero combo uplift. Search
continued on late decisions to measure fixed-budget strength.

| Checkpoint | Generated | Payable bank | Total APP | Decisions over 100 ms |
| --- | ---: | ---: | ---: | ---: |
| `survival_sold_pc18_distill_01` (parent) | 1,168 | 391 | 1.0150 | 1 |
| `survival_mcts_total_value_01` | 1,112 | 402 | 0.9857 | 3 |
| `survival_mcts_visit_prior_01` | 1,169 | 394 | 1.0176 | 48 |

The fitted prior gained four credits over the parent across eight games.
The fitted value lost 45, despite lower held-out prediction error. Reports
under `expert128_fresh08_*` include the individual paired results. The
public live reference remains the deadline-enforced parent checkpoint.

The eight 256-simulation total-credit games cleared 599 rows. Of 219 T
pieces locked, 206 made full T-spin clears. The games produced one
two-line perfect clear and one line of combo uplift. The gap to 1.2 was
276 credits. With the same 599 rows, 219 T pieces and single non-T PC2,
even converting every T to a full spin and eliminating multi-row mini and
quad inefficiencies gives a no-combo upper bound of 1,623 credits, or
1.0566 total APP. In this calculation each cleared row contributes two
credits, each full T adds two, the PC2 adds three, and the eight initially
inactive banks cost two credits apiece. It counts ending payable bank as
well as generated attack. Higher-value perfect-clear setups or paid combos
would change this bound.

The search-only `--row-cost 2` experiment charged two credits for each
cleared row when comparing moves. On the same eight seeds at 256/8 it lost
three games and scored (737 generated + 197 payable)/1,390 = 0.6719 total
APP. The live profile uses zero row cost.

### Learning perfect-clear setups

A planner given the entire piece stream searched a library of ten-lock
perfect-clear routes. On 120 consecutive reset seeds it found 56 games
at or above 1.2 total APP over 100 locks. Six more games finished below
target and 58 stalled. On a separate 24-seed panel, four routes reached
200 locks at or above target. The accepted routes replayed through the
game core with their original inputs. The 100-lock individual record
on seed 361318 generated 114 and ended with 29 payable bank. The
200-lock record on seed 361423 generated 208 and ended with 56 payable.

Enumerating legal placements between the same library boards added 39,238
edges. On the same 120 seeds the expanded library found 106 complete
100-lock routes, including 105 at or above 1.2. All 10,500 qualifying
locks passed game-core key replay. The new offline record on seed 361318
generated 117 and stored 29, or 1.46 total APP. These figures use the
full stream. On the four tested public openings the probability of a
completed ten-lock PC rose from 32.0% to 45.4% under the target-first
policy. One of the four realized streams completed, earning 10 credits.

The Sold-distilled parent attention model received only public inputs for this fit.
Fitting its final policy projection to the successful 100-lock routes used
4,000 decisions from 40 seeds. The remaining 1,600 decisions from 16
held-out seeds gave top-choice agreement of 42.25%, up from 38.75%.
Agreement on the first four placements of each cycle was 20.47%, down
from 20.94%. In eight paired zero-garbage games the fitted checkpoint
`survival_oracle_pc_prior_01` generated 1,181 attack and stored 387
payable, tying the parent’s 1,173 plus 395 at 1.0208 total APP. Both
completed 1,536 locks with zero B2B breaks. All decisions in these two
fixed-budget runs exceeded 100 ms.

On seed 32000 the teacher’s trajectory contains eight ten-lock cycles,
one five-lock cycle and one fifteen-lock cycle. After forcing nine
placements in each ten-lock cycle, the parent’s public 256/8 search
completed the perfect clear on three of eight final locks. A public
exact-PC solver completed all eight. Boosting MCTS priors on profitable
immediate PCs also converted all eight at a bonus of two logits per
positive credit above two credits per cleared row. These forced-prefix
comparisons used fixed-budget search without a deadline and measure
finishing a setup already supplied by the teacher. Releasing the parent
after zero, one or three teacher placements yielded no ten-lock PC in
these eight cycles. Releasing it after five or seven supplied placements
gave one PC in eight at either point. With the PC bonus of two, the same
five- and seven-placement releases completed five and seven PCs respectively.

From reset, the bonus increased PCs from one to five across the same eight
development seeds. Both arms cleared 599 rows and earned one line of combo
uplift. The experimental arm reached 1,196 generated + 392 payable over
1,536 locks, or **1.0339 total APP**. Every game survived with zero breaks.
Every decision exceeded 100 ms. The root-only learned afterstate prior
alone scored (1,155 + 395)/1,536 = 1.0091 on the same seeds.

On eight new reset seeds, adaptive search used up to 256 simulations,
16 leaves per round and an 88 ms search budget. With the PC bonus of
two it returned all 1,536 decisions before 100 ms (maximum 83.7 ms),
survived all eight games and kept B2B. Generated attack was 1,141 and
ending payable was 390, for 0.9967 total APP. Without the bonus the
matched result was 1,146 plus 386, or 0.9974, with no misses or breaks
and maximum latency 83.8 ms. The bonus helped the fixed-budget
development panel. On these fresh live games it added two PCs and
one line of combo uplift but lost one total credit.

To play this public live configuration, run the following from the
checkout. Add `--pc-prior-bonus 2` to watch the PC-biased variant.

```sh
uv run demo --controller public-mcts --checkpoint checkpoints/survival_sold_pc18_distill_01 \
  --num-simulations 256 --leaves-per-round 16 --search-budget-ms 88 --seed 465936900
```

### Public PC10 planner with anytime MCTS

The optional PC10 planner combines the closed graph and compiled public reset
table with the anytime QTris fallback. Run it from the Linux checkout.

```sh
uv run demo --controller public-mcts --pc10-planner \
  --checkpoint checkpoints/survival_sold_pc18_distill_01 --seed 1956974593
```

This enables the measured 256-simulation, 16-leaf profile with an 88 ms
fallback allowance. It uses solo standard play and runs
until you close the window, the game ends or the controller misses its key
deadline. Pass `--max-game-steps N` to set a real limit. Every move still
uses the public observation and must serialize within 100 ms. Omitting
`--pc10-planner` keeps the existing demo behavior and defaults.

For a live game with a 15% chance per lock of one to four garbage rows,
run the first command below. It draws the same incoming stream as the
benchmark for the given seed and displays the pending row count. The
public PC10 player uses its survival fallback when garbage is pending.
The gallery includes the experimental expanded-graph replays. The live
command uses the checkout's reference graph.

```sh
uv run demo --controller public-mcts --pc10-planner --checkpoint checkpoints/survival_sold_pc18_distill_01 --garbage-chance 0.15 --seed 915569661
uv run demo --controller legacy-attention --checkpoint checkpoints/survival_sold_pc18_distill_01 --garbage-chance 0.15
uv run demo --controller mcts --checkpoint checkpoints/survival_sold_pc18_distill_01 --num-simulations 128 --garbage-chance 0.15
```

The first launch builds the native planners with `gcc`, `g++` and OpenMP.
The cache lives under `build/pc10/`. The reset table covers all 5,040
visible opening queues. During a cycle, the planner can repair a failed
continuation after four placements or take a move with positive expected
attack credit before handing the board back to attention-guided MCTS.
When the board admits a short perfect-clear finish, the controller checks
the proposed keys against the public position before playing them.

| Zero-garbage games from reset | Realized attack | Payable B2B | Total APP | MCTS alone on the same seeds |
| --- | ---: | ---: | ---: | ---: |
| 16 × 192 pieces | 2,478 | 790 | 1.0638 | 0.9993 |
| 8 fresh × 192 pieces | 1,197 | 394 | 1.0358 | 0.9961 |
| 8 fresh × 512 pieces | 3,312 | 1,087 | 1.0740 | Unmeasured |

All 32 games reached their caps with zero B2B breaks and zero deadline
misses. Seed 1956974593 earned 221 credits over 192 pieces (1.1510 APP).
Run `uv run demo --replays` to watch the archived games.
See `docs/diagnostics/2026-11-29-total-app/closed-book-mcts.md` for
diagnostic options and replayable keys.

A separate experimental opening policy reached 178 realized attack and 50
payable B2B over 192 pieces on seed 1956974593 (1.1875 total APP). Its
eight-game average was 1.0358. The gallery includes this individual replay.
The newer fallback value head earned 1.0602 across sixteen independent
evaluation games. Experiment details and matched comparisons are in
`docs/diagnostics/2026-11-29-total-app/public-opening-return-experiments.md`.

On 55 sampled boards where ordinary MCTS changed the attention model's
first choice, playing the search move earned 0.74 additional realized plus
payable credits over the following 32 pieces under a shared continuation
policy. A larger search budget had an inconclusive benefit. On the
eight-game development panel, retraining the policy on hybrid decisions
earned 1.0443 total APP against the parent's 1.0566. Matched continuations,
live results and rates between empty boards are in
`docs/diagnostics/2026-11-29-total-app/fallback-search-and-learning.md`.

The latest comparison of one versus multiple public bag samples, longer matched
continuations and two successive PC10 cycles is in
`docs/diagnostics/2026-11-29-total-app/continuation-and-search.md`. Eight
full-budget searches improved 32-piece continuations at changed decisions.
The 96-piece comparison had fewer deaths with eight searches and an uncertain
credit difference. Both fork measurements use a shared continuation policy.

The expanded PC10 planner with the original opening set a replay record on seed 915569661.
Its 192 locks generated 193 attack and ended with 54 payable B2B, for 1.28646
total APP. All eight games in its first panel survived, kept B2B and met the
100 ms key deadline. The group earned 1,277 realized plus 397 payable over
1,536 pieces (1.08984 APP). The same eight seeds earned 1.05664 with the
reference controller. One seed gained 57 credits and the other seven lost
six combined. Use `uv run demo --replays` and select the November 30 entry
at 14:14:05 PST. Its source is `public_finish_boundary_retile1500_dev08.json`
under the diagnostic directory.

On the other eight seeds, the expanded planner earned 1,243 realized plus
392 payable (1.06445), ten credits below the reference. Pooled across all
16 games, the expanded planner earned 2,520 plus 789 over 3,072 locks
(1.07715), versus 2,478 plus 790 (1.06380). All 16 expanded runs survived,
preserved B2B and met the key deadline. The record seed accounts for more
than the pooled 41-credit gain.

With its expanded opening table, the same planner reached **1.29167 total APP**
on seed 915569661 (194 generated + 54 payable over 192 locks). Its 18 perfect
clears accounted for 116 of 194 generated attack. In the eight-game development
panel, 71 PCs accounted for 451 of 1,283 generated attack. All eight survived
and accumulated 394 payable B2B, for 1.09180 total APP. In
`uv run demo --replays`, select the November 30 replay at 14:33:30 PST.

With a 15% chance per lock of receiving one to four rows, the same controller
topped out in all eight games, between locks 54 and 180 (median 81). It made
two PCs, generated 564 attack in 761 locks, spent 67 on cancellation and
forfeited its terminal banks. Its realized and total APP were both 0.74113 per
played lock. The same seed that set the record died at lock 115 with no PCs.
The pressure and no-garbage ledgers are in
`docs/diagnostics/2026-11-29-total-app/pc_attack_share_opening1500_dev08.json`.

## Closed2649 PC10 with and without pressure

The closed 2,649-layout planner with the original opening earned 2,539
generated attack plus 800 payable B2B over 3,072 zero-garbage locks
(1.08691 total APP). All 16 games survived the 192-piece cap, with zero
B2B breaks or deadline misses. Its 135 perfect clears generated 869 attack
on those placements (34.2% of generated attack). The same-move scoring
premium attributable to the PC rule was 615 attack (24.2%), holding the
incoming combo and bank fixed and excluding any hypothetical surge. Within
the surviving final chains, 133 of the 800 payable levels were increments
on PC moves; the first difficult clear establishes a chain at level zero.

Across eight separate 512-lock zero-garbage games, closed2649 generated 3,355
attack and finished with 1,064 payable B2B (1.07886 total APP). Every game
survived, preserved B2B and returned its keys within 100 ms. The 96 ten-lock
intervals between successive perfect clears earned 1.25833 total APP across
960 locks. The other 3,136 locks earned 1.02392. The strongest game on this
panel was seed 1438986870 at 1.10547. In `uv run demo --replays`, select
`Closed2649 PC10 + attention MCTS (512 locks)`. The paired results and replay
checks are in `docs/diagnostics/2026-11-29-total-app/closed2649-long-and-coupled-bags.md`.

On the eight development seeds the closed planner earned 1.10221 total APP
without garbage. With the public packet-aware rescue and a 15% chance per
lock of one to four rows, two games survived. The eight games generated 663
attack and banked 104 payable B2B over 915 played locks, for 0.72459 realized
APP and 0.83825 total APP. The two survivors kept B2B through all 192 locks.
The strongest earned 150 generated plus 55 payable on seed 465936900, with
zero perfect clears. The lone pressure PC in the panel came before garbage
first rose. Across the remaining 877 played placements no game made another
PC. The same seeds without garbage made 51 PCs over those placement intervals.
See `pc_matched_exposure_closed2649_dev08.json` and
`public_finish_retile_closed2649_pressure15_certain_dev08_verified.json`
in the diagnostic directory.

The closed2649 pressure profile also searches positions with a known pending
packet queue. QTris attention guides MCTS on public packet sizes and sampled
hole columns. The search admits a preserving root move only when it is safe
for every compatible immediate push. The emergency B2B break decision comes
first. The tree simulates cancellation and rises of queued packets. Newly
arriving garbage is generated by the live game.

The first eight pressure games with pending search produced 1,315 generated
attack plus 163 surviving payable B2B over 1,322 played locks (1.11800 total
APP). Four games reached 192. The two PCs generated 13 attack. The strongest
survivor, seed 1193463149, generated 188 attack plus 57 payable in 192 locks
with zero PCs and no break, for 1.27604 total APP. Select the pending-packet
MCTS entry in `uv run demo --replays` for the exact recorded moves. The
following command plays a new live game with the same controller settings.

```bash
uv run demo --controller public-mcts --pc10-planner closed2649 \
  --checkpoint checkpoints/survival_sold_pc18_distill_01 \
  --garbage-chance 0.15 --seed 1193463149 --max-game-steps 192
```

On the second eight seeds, pending search raised survival from one game to
seven. The pooled matched pressure comparison covers all 16 seeds.

| Queued turns | Reached 192 | Locks played | Generated | Ending payable | Total APP per played lock | Credit per scheduled lock | PCs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact fallback | 3/16 | 1,761 | 1,306 | 157 | 0.83078 | 0.47624 | 7 |
| Attention-guided MCTS | 11/16 | 2,817 | 2,717 | 491 | 1.13880 | 1.04427 | 7 |

Eight of the eleven MCTS survivors kept B2B unbroken. Four survivors
exceeded 1.2 total APP. All four reached the cap with zero perfect clears
and unbroken B2B. Across all 16 games, 43 of 2,717 generated attack (1.6%)
landed on a PC. Re-scoring those seven moves with the same incoming combo
and bank gives 27 attack (1.0%) from the PC scoring rule itself, excluding
a hypothetical surge. Four of the 491 payable terminal levels were built
on PC moves. After the first garbage rise in each
game, the player reached two PCs in 2,683 placements. The matched zero-garbage
games reached 118 PCs across those placement intervals.

Seed 949150041 set the pressure replay record at **1.33854 total APP**.
It generated 201 attack and banked 56 B2B in 192 locks with zero breaks and
zero PCs. Full T-spins generated 100, fifteen quads generated 75, and
non-T spins generated 26. Combo uplift was zero. The maximum serialized
decision time across the 16 pressure runs was 84.39 ms. The
paired independent key verification is
`public_finish_retile_closed2649_pressure15_packets_pooled16_verified.json`.
The replay dropdown entry is `Closed2649 PC10 + pending MCTS (replication)`
at 15:16:34 PST on November 30. Use `--seed 949150041` with the live
command above for that seed and garbage stream. A time-budgeted live search
can choose a different move when it finishes a different number of simulations.
