# QTris rating leaderboard

The 1v1 AlphaZero trainer fits a whole-history rating (WHR) model anchored to
the fixed reference, normally `gen_0` at 1500. Rankings show the MAP estimate
and ±1σ Laplace marginal uncertainty. The trajectory shows the most recent 200
fitted learner points on the generation axis, including gaps between sampled
generations. Zero-game players can have prior-based ratings.

The publisher reads the atomic `pool/ratings.json` and a read-only,
newline-complete prefix of `pool/games.jsonl` through the fitted generation.
It checks each player's game total and skips a snapshot if its files change
during the read, the counts disagree or the trainer reports a failed fit.
The page shows the trainer's convergence flag. The publisher does not refit
the model. The fit timestamp comes from the ratings file's
modification time. The publish timestamp tracks the publisher independently.
The page marks each timestamp stale after two hours and keeps the last loaded
results during refresh failures.

The player panel reports W/D/L from the selected player's side. Pool games
are attributed to the checkpoint logged at completion. The trainer can change
the opponent during a game. Greedy evaluation games use the same fixed
reference throughout. Active snapshots are rated rows with a local `.index`
file. The learner and fixed reference are always in the Active view.

The Worker returns the stored payload at `GET /api/leaderboard`. Authenticated
`POST /api/publish` validates version 2 payloads, up to 8 MiB and 32,768 player
rows, before replacing the stored value. Existing unversioned publications stay
readable by the page, with fit age and outcome breakdown unavailable. Use one
publisher per Worker and update the Worker before starting the new publisher.

`scripts/publish_leaderboard.py` uses the Python standard library. The default
poll is every 120 seconds, with at least 300 seconds between writes and a
3,600-second heartbeat for valid unchanged data. It preserves the existing
`LEADERBOARD_URL`, `LEADERBOARD_TOKEN`, and custom HTTP User-Agent. The page
polls every 30 seconds.

## Local checks

From the repository root, run the publisher tests and Worker tests separately.
The Worker tests use an in-memory store and require Node.js with ES module
syntax detection. Neither test reads production credentials or writes remote data.

```bash
uv run --no-sync pytest -q tests/test_leaderboard_publisher.py
node --test leaderboard/test_worker.mjs
```
