# Local evidence and feasibility audit

Scope is the local claims in `reports/Designing a surge bot.md`, plus the proposed
planner, learner and evaluation. External bot and paper claims have separate audits.
I inspected source, saved arrays and run records. No gameplay or inference ran.

## Claims checked against the records

- **Opening metrics and goal.** The saved November review matches 1.10438 total and
  .88342 productive APP for the last 500 complete generations (8334–8833) of W&B run
  `ije4srmy`, which ended September 27. These are mean learner generation metrics from
  training duels. Say so and keep the local checkpoint and no-garbage acceptance test
  distinct. The constraints give >1.0 pre-cash no-garbage APP and the training document
  gives >1.1 productive APP. The report's productive-attack interpretation agrees with
  the constraints. No reviewed run passed the combined playstyle test.
  (`~/.agents/rsi/qtris/2026-11-29/review.md:7–11`, `docs/rules/constraints.md`,
  `ATTACK_RISK_TRAINING.md:3–5,140–143`)
- **Scoring and exchange.** The Python and C scorers support the counter, surge, no-clear,
  first-two-clear and flooring claims. On live B2B, the quoted mini single and full
  T-spin double start at 1 and 5 before combo on non-perfect clears. The theoretical
  20-single sequence totals 56 with the chain already live. Charging 20×10/4=50
  pieces assumes a balanced no-garbage cycle with no net change in board cells. Specify
  the 56/50 as arithmetic, with no claim of a reachable 20-link witness. The cancellation,
  timer and exchange order quoted in the report holds under the 1v1 delay-one profile.
  (`Scorer.py:98–142`, `b2b_search.c:802–857`, `_1v1_placement_az.py:94–141`,
  `PyTetrisEnv.py:826–883`)
- **Case178.** Verified 43 vs 39 at 48 and 25 vs 20 at 24, with one attack of combo
  uplift in the forced prefix. The setup also wins with the existing 14-step bootstrapped
  target. The first rejected non-clear got 35 visits and its following required move had
  .015 prior and zero visits within that search. Supplied prefix roots passed the gate.
  State that the result shows missing continuation evidence on a single forced ckpt-636
  replay. Low priors, the learned value, limited budget and weighted backup remain rival
  mechanisms. The other four setup arms lose at 48. The three old fixtures use recorded
  ten-piece prefixes with reconstructed RNG tails. This is neither a prospective
  five-preview discovery test nor a diagnosis of the full training plateau.
  (`docs/diagnostics/2026-09-21-return-horizon/report.md:8–94`)
- **Pressure anchor.** Verified bank 1, empty queue, height 15→13, one tested break
  surviving 40, and two tested keeps dying at 16 and 32. This was under future trace
  traffic. Holding future arrivals out, separate forced-root searches at 128 simulations
  per action changed keep/break tree estimates from .059/.133 to .105/.074. Neither
  arrival diagnostic found a simulated death, and separate trees did not exercise a joint
  final gate. Replace any implication of a proven allocator with this scoped comparison.
  (`docs/diagnostics/2026-09-19-two-goals.md:32–75`,
  `docs/diagnostics/2026-09-19-planning-pressure.md:65–102`)
- **Checkpoint.** The tracked checkpoint snapshot is `ab10da7` and the source HEAD is
  `f78c315`, with an existing local telemetry diff. The checkpoint sidecar specifies
  `productive_attack_recovery_v2`, 256/8, gamma .97, 14-step training target, 24-step risk
  and .10 threshold. The loader overlays zero noise and zero temperature; retain these.
   Its pool-game record ends at 6623, distinct from the later W&B window. SHA256 for the
  shard, index and sidecar respectively is
  `cc207459089a682dabee6c490be6e8734f0030f77bb75290446fcef858f73bb4`,
  `dcffcf7e61bc5be08b481f8b2276a4e91b019780e644e753c30769046616915d`,
  `4d9a7a2c61e8ed10e6388a2a7896c2d377704449c98eb79dc60861596c32bcac`.
  (`checkpoints/1v1_placement_az/ckpt-1325.objective.json`, `demo/loading.py:14–63`)
- **Model and action space.** Recomputed 1,616,922 trainable parameters with hazards.
  The 18-field descriptor includes spin class and landing pose, with no count of cleared
  lines or afterstate effects. The shared scorer has no slot-specific weights. Four
  archived native trees yielded 1,028 nonempty post-pack node rows, all from two roots
  under two depth arms, with maxima 45 no-hold, 41 hold and 81 combined. Two stored
  oracle files yielded 278 + 512 examples, with possible overlap, maxima 44 no-hold,
  42 hold and 82 combined in each, and no duplicate occupied feature vectors. Neither
  source hit the 64-per-branch pack limit. This rules out packing clipping in those
  rows under the audited packers. It does not count candidates missed before packing or
  support a saturation rate for fresh roots. Separate enumerated, packed, admitted,
  visited and selected actions. Record uncapped IDs and exact omitted action effects
  on fresh roots before testing a wider tensor. A matched test for a larger network has
  yet to be run. (`model.md:11–17,38–54`, `b2b_search.c:2775–2855`,
  `data/placement_features.py:76–120`, `models/placement/model.py:42–197`)

## Corrections to the proposed experiment

1. **Reuse the quota and supply a shared exact transition.** The stock CPU beam
   receives a total garbage count, initializes its simulated timer to zero, pushes one
   synthetic slab, uses its own BFS and returns only the chosen root action and move
   keys. It has no retained suffix interface. Beyond its supplied queue it branches on
   remaining bag pieces and ranks surviving lines globally. Use an exact placement and
   queue kernel shared by both beams, with the same candidate set, depth/work budget,
   evaluation and existing rows-cleared quota. The candidate then changes the quota
   within that fixed width and adds a retained suffix. Match transition attempts,
   including replanning and rejected branches. If the combined candidate wins, ablate
   the quota and carryover separately before attributing the gain. Do not use the stock
   speculative maximum as an expected continuation. Evaluate a common root action
   across sampled compatible streams and let the continuation policy see each draw at
   its simulated reveal. Sample from observed bag history and independent RNG, without
   seeding from the live hidden bag. A stored suffix can commit only currently supported
   actions, with break/safety revalidation and replanning on new observations.
   (`b2b_search.c:777–790,1593–1622,1779–1855,1943–1949,2256–2291,2373–2409`,
   `search/cmcts.py:268–298`)
2. **Scope the word exact.** Native MCTS copies at most 32 pending entries and initially
   tests the packed actions for physics terminality. No-legal successor is discovered
   on expansion. The trainer also checks its hole cap before the external exchange push,
   whereas `mcts_apply_step` checks holes after its optional push. Tie one-step safety
   to the selected solo/duel protocol and verify hold timing, path length, rotation spin
   provenance, active/hold/queue, attack/cancellation/waves, next legal set and terminal
   flags against full playback. Include both over-cap queues and terminal edge cases, or
   scope the validated pressure envelope to cases the transition really models. Empty
   hold can consume an extra draw. Match paired streams by draw index, and pair garbage
   by placement in exogenous replay. In duels the same seeds do not force identical
   incoming packets once policy changes. (`b2b_search.c:2723–2819,3153–3171`,
   `pathfinder.c:425–450,808–858`, `search/placement_search.py:77–148`,
   `search/cmcts.py:268–298`, `_1v1_placement_az.py:94–141`)
3. **Freeze pilot bounds and outcomes.** Width 96, 48-placement bank deadline, 24/48
   paired windows and 32×192/768 are proposed, with no empirical optimum. The bank
   deadline needs an explicit initial timestamp and must travel with retained plans.
   Record when the planner is unable to meet both progress and safety, then preserve the
   survival priority. Freeze the best-immediate-clear tie-break before outcomes. Measure
   combo uplift by rescoring the same difficult clear with its original pre-B2B and spin,
   same board and combo disabled. Keep pilot-seed extensions descriptive and reserve
   independent longer seeds if making a confirmatory claim. Compute uncertainty over
   seeds, with a 0/32 exact one-sided 95% upper bound of 8.94% under independent,
   fixed-horizon episodes. Keep future trace estimates and realized outcomes distinct.
   Prespecify the keep and break candidates, risk margin and minimum scenario evidence
   before scoring rates. An inconclusive continuation is unresolved. The pilot's
   emergency rule does not define a voluntary strategic cash-out rule.
4. **Specify the learner's information and backup.** Say width 64 and 16 dimensions per
   head if that is the intended compact block. Feed only pending rows, holes and timers
   available in that deployment interface. The simulator can supply them internally;
   its ordinary observations expose only a total. Encode unknown fields with masks and
   exclude newly revealed hidden pieces and future garbage from pre-action features.
   Keep the existing state-value interface when testing with unchanged MCTS. Train
   candidate residual from target return minus exact immediate productive attack in the
   same units and horizon. Add that immediate reward once. If used in MCTS backup,
   distinguish productive-only prediction from the existing recovery-credited target
   and compare the changed backup separately. Use a small exact-feature shared MLP
   baseline and matched full-network training; varying input features and attention
   together cannot isolate attention. For greedy comparisons apply the same outside
   safety gate to both arms; the current zero-simulation demo bypasses it.
   (`PyTetrisEnv.py:521–528`, `attack_risk.py:38–42,81–109,150–177`,
   `placement_mcts.py:67–81`, `ATTACK_RISK_TRAINING.md:61–91`)
5. **Prevent teacher and outcome leakage.** Keep unscored legal alternatives unknown in
   the loss as well as the report. A zero-probability target under the current all-legal
   softmax pushes its logit down, so mask unknown comparisons or use observed pairwise
   labels and retain measured ties and losses. At intermediate states use only then-visible
   pieces, with fresh compatible draws for verification. Separate planner discovery,
   paired label generation and held-out acceptance by episode/stream to avoid memorizing
   correlated prefix states and selecting wins on the same draws used to verify them.
   Calibrate hazard under a specified continuation policy/distribution; mask unobserved
   futures and report pressure replay separately from opponent-death censoring in duels.
   The prior corrected-label intervention updated only the final Dense layer, and its
   ten-preview teacher differs from the five-preview learner. Lower held-out CE, unchanged
   8/22 exact choices and no qualifying fresh setup bound only that intervention.
   (`attack_risk.py:96–109,150–178`, `docs/diagnostics/2026-09-20-sequence-contract.md:34–42`,
   `docs/diagnostics/2026-09-20-supervision-validation.md:18–72`)
6. **Count inference and transition work.** Current MCTS already applies one transition
   per packed candidate for known death/break, then reapplies selected edges at expansion.
   Reuse those consequences where practical. Warm single-move and batched measurements;
   count transition tests, useful and padded inference rows, calls, terminal backups,
   device transfers and end-to-end median/p95. Include key reconstruction in deployment
   timing. No latency or setup gain follows from parameter count. The previous additional
   successor-value probe measured +26.3% solo and +56.6% for the 16-tree batch at the
   same 256 ordinary simulations. At its historical warmed baseline of 0.151 seconds
   per solo search, one 32×192 MCTS arm alone would take roughly 15 minutes and one
   32×768 arm roughly 62 minutes. These are scope estimates, not benchmarks for the
   proposed planner or ckpt-1325. A repeatable witness needs a full successor invariant modulo
   the increasing bank, including visible queue and remaining bag possibilities. Returning
   to the same bag phase under one sampled stream only motivates a repeatability test.
   (`b2b_search.c:2810–2819,3120–3182`, `placement_mcts.py:50–81`,
   `docs/diagnostics/2026-09-20-successor-scouting.md:64–81`)
