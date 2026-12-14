"""Publish fitted 1v1 ratings and measured outcomes to the leaderboard Worker."""

import argparse
import hashlib
import http.client
import json
import math
import os
import time
import urllib.request
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_POOL = "checkpoints/1v1_placement_az/pool"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_USER_AGENT = "qtris-leaderboard-publisher/1.0"
_MAX_SAFE_INT = 2**53 - 1
_MAX_ENTRIES = 32_768
_MAX_BODY_BYTES = 8 * 1024 * 1024
_MAX_LOG_LINE = 64 * 1024


def _load_dotenv(path):
    """Fill os.environ from a simple KEY=VALUE .env file; real env vars still win."""
    try:
        with open(path) as f:
            lines = f.readlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.removeprefix("export ").strip()
        os.environ.setdefault(key, val.strip().strip("\"'"))


def _count(value):
    return type(value) is int and 0 <= value <= _MAX_SAFE_INT


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _log_outcomes(path, gen, learner, anchor, expected):
    outcomes = {pid: {"pool": [0, 0, 0], "eval": [0, 0, 0]} for pid in expected}
    totals = dict.fromkeys(expected, 0)
    epochs = set()
    previous = -1
    try:
        log = path.open("rb")
    except FileNotFoundError:
        if any(expected.values()):
            raise ValueError("missing fitted game log") from None
        return outcomes, epochs

    with log:
        start = os.fstat(log.fileno())
        remaining = start.st_size
        while remaining:
            line = log.readline(min(remaining, _MAX_LOG_LINE + 1))
            if not line or len(line) > _MAX_LOG_LINE:
                raise ValueError("unreadable game log")
            remaining -= len(line)
            if not line.endswith(b"\n"):
                break
            if not line.strip():
                continue
            row = json.loads(line)
            epoch = row["gen"]
            if not _count(epoch) or epoch < previous:
                raise ValueError("invalid game generation")
            if gen is None or epoch > gen:
                break
            previous = epoch
            p1, p2 = row["p1"], row["p2"]
            ctx = row.get("ctx", "pool")
            wins, draws, losses = (row[k] for k in ("wins", "draws", "losses"))
            if (
                p1 == p2
                or learner not in (p1, p2)
                or p1 not in totals
                or p2 not in totals
                or ctx not in ("pool", "eval")
                or (ctx == "eval" and anchor not in (p1, p2))
                or not all(_count(n) for n in (wins, draws, losses))
                or (n := wins + draws + losses) == 0
            ):
                raise ValueError("invalid fitted game record")
            epochs.add(epoch)
            for pid, player_wins, player_losses in (
                (p1, wins, losses),
                (p2, losses, wins),
            ):
                totals[pid] += n
                bucket = outcomes[pid][ctx]
                bucket[0] += player_wins
                bucket[1] += draws
                bucket[2] += player_losses

        current = path.stat()
        if (
            (start.st_dev, start.st_ino) != (current.st_dev, current.st_ino)
            or current.st_size < start.st_size
            or (
                current.st_size == start.st_size
                and current.st_mtime_ns != start.st_mtime_ns
            )
        ):
            raise ValueError("game log changed during read")
        if totals != expected:
            raise ValueError("fitted game counts do not match the log")
    return outcomes, epochs


def _read_payload(pool):
    path = pool / "ratings.json"
    with path.open("rb") as fit:
        before = _signature(os.fstat(fit.fileno()))
        book = json.load(fit)
        if _signature(os.fstat(fit.fileno())) != before:
            raise ValueError("ratings changed during read")
    if book["converged"] is not True:
        raise ValueError("trainer reported an unsuccessful fit")
    gen = book["fitted_at_gen"]
    learner, anchor = book["learner"], book["anchor"]
    records = book["ratings"]
    if (
        (gen is not None and not _count(gen))
        or learner == anchor
        or learner not in records
        or anchor not in records
        or not 2 <= len(records) <= _MAX_ENTRIES
    ):
        raise ValueError("invalid fit metadata")

    expected = {}
    present = {index.stem for index in pool.glob("gen_*.index")}
    entries = []
    for pid, rec in records.items():
        rating, sigma, games = rec["rating"], rec["sigma"], rec["games"]
        if (
            not pid
            or len(pid.encode("utf-8")) > 128
            or not _number(rating)
            or not _number(sigma)
            or not -1e6 <= rating <= 1e6
            or not 0 <= sigma <= 1e6
            or not _count(games)
            or (pid == anchor and (rating != book["init"] or sigma != 0))
        ):
            raise ValueError("invalid fitted player record")
        expected[pid] = games
        entries.append(
            {
                "id": pid,
                "rating": round(rating, 1),
                "sigma": round(sigma, 1),
                "games": games,
                "present": pid in (learner, anchor) or pid in present,
                "is_learner": pid == learner,
                "is_reference": pid == anchor,
            }
        )

    outcomes, epochs = _log_outcomes(
        pool / "games.jsonl", gen, learner, anchor, expected
    )
    trajectory = deque(maxlen=200)
    for epoch, point in zip(sorted(epochs), book["trajectory"], strict=True):
        g, rating, sigma = point
        if (
            not _count(g)
            or g != epoch
            or not _number(rating)
            or not _number(sigma)
            or not -1e6 <= rating <= 1e6
            or not 0 <= sigma <= 1e6
        ):
            raise ValueError("invalid fitted trajectory")
        trajectory.append(point)
    if _signature(path.stat()) != before:
        raise ValueError("ratings replaced during log read")
    for entry in entries:
        entry["outcomes"] = outcomes[entry["id"]]
    entries.sort(key=lambda entry: (-entry["rating"], entry["id"]))
    active_snapshots = (
        e["rating"]
        for e in entries
        if e["present"] and not e["is_learner"] and not e["is_reference"]
    )
    return {
        "version": 2,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fit_at": datetime.fromtimestamp(before[3] / 1e9, UTC).isoformat(
            timespec="seconds"
        ),
        "fit_status": "trainer_converged",
        "gen": gen,
        "best_pool": max(active_snapshots, default=None),
        "trajectory": list(trajectory),
        "entries": entries,
    }


def build_payload(pool_dir):
    """Return the reconciled leaderboard payload or None for an unusable fit."""
    try:
        return _read_payload(Path(pool_dir))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None


def _digest(payload):
    """Hash the displayed results independently of publication and file times."""
    body = {
        key: value
        for key, value in payload.items()
        if key not in ("updated_at", "fit_at")
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def publish(payload, url, token):
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > _MAX_BODY_BYTES:
        raise ValueError("leaderboard payload exceeds the Worker limit")
    req = urllib.request.Request(
        url.rstrip("/") + "/api/publish",
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status


def main():
    ap = argparse.ArgumentParser(
        description="Publish WHR ratings to the leaderboard Worker."
    )
    ap.add_argument(
        "--pool-dir",
        default=DEFAULT_POOL,
        help="dir holding ratings.json, games.jsonl, and gen_*.index",
    )
    ap.add_argument("--url", default=None, help="Worker base URL (or LEADERBOARD_URL)")
    ap.add_argument(
        "--token", default=None, help="publish secret (or LEADERBOARD_TOKEN)"
    )
    ap.add_argument(
        "--env-file",
        default=os.path.join(_REPO_ROOT, ".env"),
        help="dotenv file holding LEADERBOARD_URL / LEADERBOARD_TOKEN",
    )
    ap.add_argument("--once", action="store_true", help="publish once and exit")
    ap.add_argument(
        "--interval", type=int, default=120, help="loop poll seconds (default 120)"
    )
    ap.add_argument(
        "--min-interval",
        type=int,
        default=300,
        help="min seconds between writes, KV free-tier guard (default 300)",
    )
    ap.add_argument(
        "--force-interval",
        type=int,
        default=3600,
        help="publish at least this often even if unchanged, so updated_at stays live",
    )
    args = ap.parse_args()

    # Precedence: explicit flag > already-exported env > .env file.
    _load_dotenv(args.env_file)
    url = args.url or os.environ.get("LEADERBOARD_URL")
    token = args.token or os.environ.get("LEADERBOARD_TOKEN")
    if not url or not token:
        ap.error(
            "set LEADERBOARD_URL and LEADERBOARD_TOKEN (in .env, the environment, "
            "or via --url/--token)."
        )

    last_digest = None
    last_write = 0.0
    while True:
        published = False
        payload = build_payload(args.pool_dir)
        if payload is None:
            print(f"no usable fitted snapshot in {args.pool_dir}, skipping", flush=True)
        else:
            digest = _digest(payload)
            now = time.monotonic()
            stale = last_write and now - last_write >= args.force_interval
            changed = digest != last_digest
            if (changed or stale or args.once) and (
                now - last_write >= args.min_interval or args.once or not last_write
            ):
                try:
                    # URLError/TimeoutError are OSError; HTTPException covers
                    # RemoteDisconnected etc. raised while reading the response.
                    status = publish(payload, url, token)
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    retry = "" if args.once else "; retrying next cycle"
                    print(f"publish failed ({exc}){retry}", flush=True)
                else:
                    published = True
                    last_digest, last_write = digest, now
                    n = len(payload["entries"])
                    print(
                        f"published {n} entries -> {status} at {payload['updated_at']}",
                        flush=True,
                    )

        if args.once:
            raise SystemExit(0 if published else 1)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
