# Source audit of the frozen proposal

- **Opening metrics supported with attribution.** The November 29 notebook entry records
  generations 8334–8833 of W&B run `ije4srmy` averaging 1.10438 total APP and .88342
  productive APP. These are training averages, including pressure and deaths. Label the
  run so readers cannot read the figures as a zero-garbage baseline. The standing floor
  exceeds 1.0, and the training goal exceeds 1.1. The notebook's measurements do not
  establish the target combination. [Notebook](https://claude.ai/code/artifact/b3a10049-6021-4dbf-8346-14c5a829d7cf) · [Constraints](../../docs/rules/constraints.md) · [Training goal](../../ATTACK_RISK_TRAINING.md#L1-L5)
- **TETR.IO chronology supported.** Season 2 launched August 16, 2024, in Beta 1.2.0.
  Display ×4 charges four and ×8 charges eight, paid in three attacks on breaking. The
  preseason briefly used ×3 in 1.1.1 and restored ×4 in 1.1.2. Specify the later changes
  as 1.3.0's flat +1 for a quad or spin that clears existing garbage and 1.5.0's
  All-Mini+ classification of immobile T spins outside the three-corner rule. The same
  1.5.0 patch restored clutch clears, a separate survivability difference.
  [Official patch data](https://tetr.io/about/patchnotes/notes.json)
- **QTris mechanics supported, with an eligibility omission.** Add that the first
  difficult clear changes −1 to 0, so paying the pre-break counter at 4 requires five
  difficult clears since reset and a subsequent ordinary non-spin single, double or
  triple that leaves blocks on the board. Perfect clears preserve the chain. The no-clear,
  combo flooring, one/five pre-combo attack examples on an active chain and cancel-before-
  enqueue ordering all match the code. The ready front entry pushes only on a no-clear,
  and opposing attack then enqueues. A positive net surge splits into three entries
  sharing a hole and timer, including zero-row entries when the net is below three.
  The existing GOTCHAS comparison saying
  Fusion pays four for an all-spin double is too broad for the audited July generator.
  [Local scorer](../../tetrisenv/TetrisEnv/Scorer.py#L98) · [Exchange](../../src/qtris/training/_1v1_placement_az.py#L94) · [Receiver](../../tetrisenv/TetrisEnv/PyTetrisEnv.py#L826)
- **Fusion supported only for the July source and specific paths.** Local Git object
  `7c0d2a4b9511e5b615f3b860cfecd4677e74745d` (July 15, 2026) verifies the generic
  heuristic `board + .50*attack + .15*combo + .10*context`. The bounded context includes
  a chain tier, combo change and other coaching state. Successful default per-child ONNX
  scoring instead uses value plus .10 policy. The generic Tetra League preset uses a
  logarithmic B2B term, a pending-as-cleared-garbage approximation, and adds surge before
  combo. A separate coaching path uses realized attack plus a linear bank delta, with
  release neutral on the surge portion once eligible. Its S2 scorer counts actual cleared
  garbage, applies surge outside combo, and the offline arena enqueues net attack as one
  chunk. In July code non-T generated minis have base one for two lines. The local Git
  object is the auditable primary source. Both GitHub APIs return 404, the old source
  permalink is inaccessible, and the indexed Mosaic README describes a later spine.
  [Pinned code audit and local file locations](bots.md#what-does-fusion-actually-implement-and-what-is-known-about-mochbot) · [Later indexed README](https://github.com/MosaicTETR/fusion)
- **Mochbot live evidence supported, source/model linkage open.** Tetra Channel verifies
  a bot operated by LUKE. The uploader's April 30 custom-room demo reports MochBot
  3.3.1 (3661191), MochEngine2, Veryhigh, 10 PPS, six previews, infinite hold/movement,
  zero gravity and garbage cap one, on TETR.IO Beta 1.7.8. Luke's own August 2025 video
  independently names MochEngine2 and describes a preplan indexing fix, clutch-clear
  support and a Season 2 playstyle revision. That strengthens the reuse precedent and
  confirms separate deployment versions. Neither source links the July code or an
  exported model to this deployment, or establishes the notebook's live APP and
  zero-garbage break claims. [Official account](https://ch.tetr.io/api/users/mochbot) · [Production demo](https://www.youtube.com/watch?v=94IzZxw4Q2k) · [Operator's development demo](https://www.youtube.com/watch?v=rSnOerjp_Aw) · [Operator's project note](https://summer.hackclub.com/projects/3518)
- **Sold Slear needs explicit version and benchmark scope.** The November 21 lab
  snapshot `06ed00b` offers playable development champion 1.4/SPSA v11. Its defaults
  are 2,048 selections, tree reuse with at least 256 fresh selections, queue 14,
  time-based thinking and multithreading off. The 236–20 result is 1.2/SPSA v7 versus a
  deterministic chouhy CC2 port in 256 fixed development CLI matches. The October
  author-posted summary reports 1.072 to 1.105 aggregate APP versus the previous
  tree-reuse version, calls the gain borderline and reports ordinary clears breaking B2B
  to lower height. The post's results section is generated from the author's work, and
  the lab omits the private evidence/runner. The lab defaults are documented, while the
  exact benchmark preview, PPS and realized per-move compute remain unverified. Replace
  the frozen sentence claiming the results use different preview and compute with the
  actual lab defaults and benchmark qualification.
  [Pinned README](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/README.md#L45-L101) · [October report](https://note.com/61bi_234469/n/n480cce89c75a?hl=en)
- **Sold Slear move selection and surge scope supported after clarification.** Champion
  1.4 uses soft B2B/combo terms, amount-only post-tank rescue and a fallback when rank
  zero would top out and that rescue did not fire. The fallback selects the first ranked
  move whose amount-only projection survives. The separate B2B-charge search profile
  enables an uncapped release and credits capped carry value. The search helper releases
  only on a plain non-PC single/double/triple with internal B2B >4, so internal 5
  pays 4. This profile is distinct from the default 1.4 selector. An omitted closer
  pressure analogue is the default-off experimental RG stress rerank: up to six near-top
  candidates get matched fixed-spike search, and an alternative must improve the damage
  proxy, survive its own lock and retain estimated attack. This is implementation
  precedent for a stress probe. The project makes no strength claim for it.
  [Champion configuration](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/src-js/champion-identity.mjs#L94-L157) · [Survival fallback](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/bot/cold-clear-2-s2/src/f14_compat/select.rs#L2628-L2665) · [Release helper](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/bot/cold-clear-2-s2/src/data.rs#L175-L193) · [Distinct charge profile](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/bot/cold-clear-2-s2/src/f14_compat/transport.rs#L490-L498) · [RG implementation](https://github.com/61bi-234469/s2-bot-lab/blob/06ed00b8f8e1361ebfafae0c32a84dcb5933a072/src-js/rg-spike-rerank.mjs#L129-L153)
- **Omitted external comparisons bound the conclusion.** The Cobra co-developer
  describes their deployed bot as Season 1 and their custom all-spin Botris Battle entry
  separately. The 2025 Stanford multiplayer RL project simplifies placements and omits
  tucks and T-spins in its actual model. These give weaker transfer evidence than the S2
  lab. Human Mechanical Heart demonstrations provide a concrete repeatable all-spin
  motif and useful geometry fixture, under different rules and without establishing
  QTris's consecutive-clear productive APP or coverage under all bags. Public sources
  checked yielded no stronger match to the full target.
  [Cobra co-developer](https://opyu.me/) · [Stanford project §6](https://cs224r.stanford.edu/spring_2025/projects/pdfs/224R_Paper__1_.pdf) · [Mechanical Heart demonstration](https://www.youtube.com/watch?v=fDzPkJ0_kfo)
- **Scorer arithmetic and the local setup result supported with scope.** The 20-link
  attack sum is 56 and steady-state charging of 20 cleared rows at 2.5 pieces per row
  gives 50 equivalent placements and 1.12 APP. This is rate arithmetic with the bank
  already active. The mixed 12-link option in the notebook yields 36/32.5 = 1.108 with
  a full T-spin double tail, a plausible motif to test. Forced case 178 at ckpt-636 is
  43 vs 39 at 48, with one combo attack, +2.730 discounted advantage at .97, positive
  advantage on the bootstrapped 14-step target and a later required setup action at
  zero visits inside search. Four alternatives lost by 48. This establishes missed
  continuation exposure in one fixture. Its older captured prefix uses a reconstructed
  paired RNG tail, and the result cannot isolate exploration from network estimates
  as the cause of the wider plateau.
  [Scorer arithmetic in notebook](https://claude.ai/code/artifact/b3a10049-6021-4dbf-8346-14c5a829d7cf) · [Matched horizon evidence](../../docs/diagnostics/2026-09-21-return-horizon/report.md)
- **Pressure fixture supported with a decision caveat.** Bank 1, height 15 to 13 on
  the break. The two keeping arms die at 16 and 32 placements and the break survives
  40. Separately forcing each candidate into a 128-simulation tree with no new arrivals
  reverses estimated risks from .059/.133 to .105/.074. State this was a two-tree
  diagnostic using model estimates. There was no terminal found and no joint gate
  choice was tested. The same-source forecast trials knew future arrival timing and
  amounts. The 10% threshold is a model-dependent reference.
  [Rescue](../../docs/diagnostics/2026-09-19-two-goals.md#L41) · [Risk allocation](../../docs/diagnostics/2026-09-19-planning-pressure.md#L65) · [Gate contract](../../ATTACK_RISK_TRAINING.md#L92)
- **Shielding inference supported after sharpening the state.** Use a winning region of
  full game states under the modeled dynamics, including pieces, queue, hold, timers,
  and any adversary-envelope state, plus an observation-realizable policy. Carr et al.
  compute over belief supports (sets of possible states), which permits one safe action
  for all still-possible states under partial observation. A set of boards alone is
  insufficient and a 24-placement risk curve cannot bound eventual death. The AAAI
  download blocks browser-tool access. The authors' preprint supplies a working link.
  [Alshiekh et al., §3 and §6](https://arxiv.org/abs/1708.08611) · [Carr et al., §3.2](https://arxiv.org/abs/2204.00755)
- **Protocol and statistics checked.** Checkpoint/source pins resolve locally and
  objective JSON agrees with 256/8, gamma .97, N=14, H=24, threshold .10. The loader
  provides no noise and greedy play separately from the saved training settings. The
  hidden bag is documented. Train/evaluation thresholds, width, progress bound, pilot
  sizes, architecture and promotion gates are proposed design choices. Zero observed
  deaths in 32 independent episodes gives `1 - .05^(1/32) = .08937` as the exact
  one-sided 95% binomial upper bound for a frozen policy and fixed sampling population.
  Reused pilot seeds are an extension, with any confirmatory performance claim subject
  to selection of the arms.
  [Saved objective](../../checkpoints/1v1_placement_az/ckpt-1325.objective.json) · [Loader](../../src/qtris/demo/loading.py#L27) · [Hidden bag](../../ATTACK_RISK_TRAINING.md#L159)
- **Model and literature scope supported.** The source and shape audit support
  1,616,922 trainable parameters with risk, 18-element candidate descriptors without
  exact consequences, and only the pending total in the model input. Equal inputs
  cannot distinguish different hidden queue timers or holes through increased width.
  Sutton and Barto §6.6 directly supports known immediate effects via afterstates.
  Gabillon et al. supports action ranking from post-placement features in classical
  line survival with no preview or multiplayer pressure. Ross et al. supports
  collecting expert labels at learner-induced states. If citing the numeric sample
  efficiency in the longer notes, the NeurIPS landing-page abstract says almost
  one-tenth while the paper abstract says almost one-sixth. Cite the actual comparison
  in §3.2.2, 256M vs 1.7B generative samples after eight iterations on the large board.
  A proposed repeating witness should also
  record active/visible sequence and combo at the boundary alongside board, hold and
  bag phase, then demonstrate observation-consistent continuations across all draws
  before making a repeatability claim.
  [Local model audit](model.md) · [Sutton and Barto §6.6](https://www.incompleteideas.net/book/bookdraft2018mar21.pdf) · [Gabillon et al.](https://papers.neurips.cc/paper_files/paper/2013/file/7504adad8bb96320eb3afdd4df6e1f60-Paper.pdf) · [Ross et al.](https://proceedings.mlr.press/v15/ross11a.html)
