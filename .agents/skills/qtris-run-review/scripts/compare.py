"""Compare complete generation windows from the QTris placement trainer."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from statistics import fmean

import wandb

PROJECT = "michaelsherrick/Tetris"
APP_KEYS = ("attack/total_app", "outcomes/app_learner", "outcomes/app")
BANK = "gameplay/avg_b2b"


def series(run, key):
    keys = ["global_step", key]
    sample_limit = 15000
    rows = run.history(keys=keys, samples=sample_limit, pandas=False)
    values = {int(row["global_step"]): row[key] for row in rows}
    if values and (
        len(rows) >= sample_limit or len(values) != max(values) - min(values) + 1
    ):
        values = {
            int(row["global_step"]): row[key]
            for row in run.scan_history(keys=keys, page_size=2500)
        }
    return values


def compare(run, size):
    summary = run.summary
    app = next((key for key in APP_KEYS if key in summary), None)
    result = dict(
        run=run.id,
        name=run.name,
        state=run.state,
        code=run.commit,
        created=run.created_at,
        last_log_utc=datetime.fromtimestamp(
            summary["_timestamp"], timezone.utc
        ).isoformat()
        if "_timestamp" in summary
        else None,
    )
    if not app or BANK not in summary:
        return dict(result, unavailable="Missing total APP or average B2B series")
    keys = [app, BANK]
    for key in (
        "attack/productive_app",
        "attack/surge_app",
        "gameplay/max_b2b",
        "gameplay/chain_run_len",
        "counts/n_deaths",
    ):
        if key in summary:
            keys.append(key)
    metrics = {key: series(run, key) for key in keys}
    generations = sorted(metrics[app].keys() & metrics[BANK].keys())

    def windows(values):
        window = deque()
        total = 0.0
        best_sum = float("-inf")
        best = last = None
        for gen in generations:
            if gen not in values:
                continue
            if window and gen != window[-1] + 1:
                window.clear()
                total = 0.0
            window.append(gen)
            total += values[gen]
            if len(window) > size:
                total -= values[window.popleft()]
            if len(window) == size:
                last = (window[0], gen)
                if total > best_sum:
                    best_sum, best = total, last
        return last, best

    def describe(bounds):
        first, end = bounds
        means = {}
        for key, values in metrics.items():
            if all(g in values for g in range(first, end + 1)):
                means[key] = round(fmean(values[g] for g in range(first, end + 1)), 6)
        return dict(first=first, last=end, means=means)

    last, app_peak = windows(metrics[app])
    peaks = {app: app_peak, BANK: windows(metrics[BANK])[1]}
    if "attack/productive_app" in metrics:
        peaks["attack/productive_app"] = windows(metrics["attack/productive_app"])[1]
    return dict(
        result,
        generations=len(generations),
        app_key=app,
        final=describe(last) if last else None,
        peak={key: describe(bounds) for key, bounds in peaks.items() if bounds},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--since", default="2026-05-01")
    parser.add_argument("--run", help="Limit to one run ID within the project")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    api = wandb.Api(timeout=40)
    if args.run:
        runs = [api.run(f"{PROJECT}/{args.run}")]
    else:
        runs = list(
            api.runs(
                PROJECT,
                filters={"createdAt": {"$gte": args.since}},
                order="-created_at",
            )
        )
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda run: compare(run, args.window), runs))
    print(
        json.dumps(
            dict(
                fetched=datetime.now(timezone.utc).isoformat(),
                project=PROJECT,
                window=args.window,
                runs=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
