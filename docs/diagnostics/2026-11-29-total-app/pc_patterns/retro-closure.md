# Exact edge closure for the PC10 book

The original merged graph joins layouts at equal boards and lock depth. The closure enumerates every native placement on every nonterminal board, tests both key budgets with the actual hold branches, and retains transitions to an existing board at the next depth. It compares each candidate by destination, piece, hold, rows and warm base attack. The latter preserves distinct spin scores when the resulting board is the same. Non-difficult clears and deaths are excluded. Only new edges enter the SHA-bound overlay. The original book is unchanged.

| Graph measurement | Result |
| --- | ---: |
| Nodes, including terminal | 35,105 |
| Native actions enumerated | 12,105,464 |
| Original distinct edges, all reproduced | 238,302 |
| Additional edges | 39,238 |
| Additional difficult-clear edges | 1,804 |
| Additional PC edges | 0 |
| Source boards with additions | 12,455 |
| Single-thread closure time | 26.81 s |
| Overlay size | 246 KiB |

The 433-node depth-stratified pilot found 596 omitted effects and independently replayed 128. The completed overlay repeated a stratified independent replay of 128 new effects. Half the new effects use hold. The closed graph retains the existing first and last layers' edges and changes the possible paths between them. [Compact overlay](retro_closure_full01.json.gz) · [Stratified pilot](retro_closure_sample01.json.gz)

## Known-stream checks

| Matched reset cohort | Original completions | Closed completions | Original target hits | Closed target hits |
| --- | ---: | ---: | ---: | ---: |
| 32 prior Bellman resets, 10 locks | 24 | 28 | 2 | 2 |
| 361200–361319, 100 locks | 62 | 106 | 56 | 105 |

The 100-lock comparison uses the original outcome record and supports the same seed splits. Target hits are full-cap trajectories at or above 1.2 with zero breaks. Mean of qualifying paths rose from 1.2816 on 56 paths to 1.3237 on 105 paths. The strongest newly qualifying path, seed 361208, improved from 94 generated plus 25 payable to 109 plus 32. All 10,500 qualifying locks matched the unmodified Python game core on boards, scores, pieces and survival. These trajectories use future pieces in the offline graph search. [Matched 10-lock study](retro_closure_open32_01.json) · [Matched 100-lock study](retro_closure_open120_01.json) · [Strongest new witness](retro_closure_new_witness01.jsonl) · [All 105 qualifying paths](retro_closure_361200_100.jsonl) · [Full game-core verification](retro_closure_361200_100_keycheck.json)

## Cold public roots

The exact target-first Bellman recurrence resolved all four predeclared reset observations, seeds 361200–361203. There are 840 compatible suffixes per root under a uniform unseen seven-bag model. Full public-policy PC10 coverage increased from 1,076/3,360 to 1,524/3,360. The count reaching 12 credits stayed at 229/3,360 (6.82%). All four selected first key sequences were the same in both arms. The closed root solves took 3.34–4.58 s in Python, above the 100 ms live budget. This is an exact comparison for these four modeled observations. [Cold root counts](retro_closure_public04_01.json)

Following the policy on those four actual resets produced zero PCs with the original graph and one PC with the closed graph. The completion, seed 361200, made 10 generated attack and no payable bank in 10 locks. Both policies stopped within four locks on the remaining three seeds. Actual key replay verified all 37 executed locks. With the memo retained, the 20 subsequent closed-graph decision calls, including abstentions, took 0.0023 ms median and 0.0032 ms maximum. First calls took 3.331–4.574 s, median 4.189 s. These timings cover planner calls and exclude live stepping, bootstrapping and serialization. The test records failed prefixes through abstention and uses no fallback beyond that point. [Actual cold follows and decision timings](retro_closure_public_follow04_01.json)

`retro_close.load_overlay(book, overlay_path, sha256(book_bytes).hexdigest())` adds edges to a freshly loaded `MergedBook` and clears its choice cache. The public caller uses `Bellman(book, profit_first=True).decide(states, visible, remainder, hold, bank, combo, target, nodes=..., seconds=...)`. Apply `policy.action.keys` through exact admission and carry `action.states`, `action.held` and observed scoring to the next decision. Update the bag remainder via `retro_book.revealed` using the one or two pieces exposed by `action.consumed`, and subtract the earned generated and net payable credit from the remaining target. A single retained planner reuses its memo through the 10-lock attempt. The Python method supports cold empty hold and occupied hold at any bank. `retro_warm.NativeWarm` exposes the existing fast occupied-hold payable-bank path.

```sh
P=docs/diagnostics/2026-11-29-total-app/pc_patterns
B=/tmp/qtris-retro-capture192-book.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
.venv/bin/python "$P/retro_capture_book.py" expand "$P/anchor_book_diverse12.json" \
    "$P/retro_capture192.jsonl" "$B" --held-out "$P/retro_warm_survey01.json"
.venv/bin/python "$P/retro_close.py" close "$B" /tmp/pc10-closure.json.gz
.venv/bin/python "$P/retro_close.py" gauge "$B" /tmp/pc10-closure.json.gz \
    /tmp/pc10-closure-report.json --seed 361200 --count 120 --locks 100 \
    --baseline "$P/oracle_book_361200_100_outcomes.json" \
    --paths /tmp/pc10-closure-paths.jsonl
.venv/bin/python "$P/retro_close.py" public "$B" /tmp/pc10-closure.json.gz \
    /tmp/pc10-closure-public.json --seed 361200 --count 4 --seconds 8 --follow
```
