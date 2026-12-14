"""Keep timestamped, independently replayed records for the QTris demo."""

import fcntl
import gzip
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from zlib import error as CompressionError

BUNDLED = Path(__file__).resolve().with_name("best_replays")
FORMAT = "qtris-best-replay-v1"
BOARD_DIGITS = frozenset("012345678")


def _storage():
    if configured := os.environ.get("QTRIS_REPLAY_DIR"):
        return Path(configured).expanduser()
    if (BUNDLED.parents[3] / "pyproject.toml").is_file():
        return BUNDLED
    return (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
        / "qtris/best_replays"
    )


def _timestamp(value):
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Replay timestamps require an explicit timezone")
    return stamp.astimezone(UTC).isoformat(timespec="microseconds")


def _catalog_roots(directory):
    roots = [Path(directory)] if directory is not None else [BUNDLED, _storage()]
    return dict.fromkeys(roots)


def _read_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        record = json.load(handle)
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError(f"Unsupported replay format in {path}")
    return record


def load_catalog(directory=None):
    """Read saved replays newest first, including bundled records."""
    records = {}
    for root in _catalog_roots(directory):
        for path in sorted(root.glob("*.json.gz")):
            records[path.name] = _read_record(path)
    return sorted(
        records.values(), key=lambda r: (r["recorded_at"], r["total_app"]), reverse=True
    )


def _fields(mapping, names, expected):
    for name in names.split():
        value = mapping.get(name)
        if value is not None and not expected(value):
            raise ValueError(f"Invalid {name}")


def _integer(value):
    return type(value) is int


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _validate_for_gallery(record):
    _fields(record, "title category recorded_at source", lambda v: isinstance(v, str))
    _fields(
        record,
        "locks horizon cap cohort_games cohort_survivors",
        lambda v: _integer(v) and v >= 0,
    )
    _fields(record, "seed terminal_payable", _integer)
    _fields(record, "total_app cohort_app", _number)
    _fields(
        record, "died censored completed cohort_censored", lambda v: type(v) is bool
    )
    if stamp := record.get("recorded_at"):
        record["recorded_at"] = _timestamp(stamp)
    _fields(record, "pressure cohort_totals", lambda v: isinstance(v, dict))
    pressure = record.get("pressure") or {}
    _fields(pressure, "chance", lambda v: _number(v) and 0 <= v <= 1)
    _fields(pressure, "law", lambda v: isinstance(v, str))
    _fields(
        record.get("cohort_totals") or {},
        "generated payable locks",
        lambda v: _integer(v) and v >= 0,
    )

    frames = record.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("No replay frames")
    for index, frame in enumerate(frames):
        try:
            _validate_frame(frame)
        except ValueError as exc:
            raise ValueError(f"Frame {index} · {exc}") from exc


def _validate_frame(frame):
    if not isinstance(frame, dict):
        raise ValueError("Invalid frame")
    rows, pieces = frame.get("rows"), frame.get("pieces")
    if (
        not isinstance(rows, list)
        or len(rows) != 24
        or any(
            not isinstance(row, str) or len(row) != 10 or set(row) - BOARD_DIGITS
            for row in rows
        )
    ):
        raise ValueError("Invalid 24×10 board")
    if (
        not isinstance(pieces, list)
        or len(pieces) != 7
        or any(not _integer(piece) or not 0 <= piece <= 7 for piece in pieces)
    ):
        raise ValueError("Invalid active, held or preview piece")
    _fields(frame, "bank combo", lambda v: _integer(v) and v >= -1)
    _fields(frame, "attack payable lines last_attack", lambda v: _integer(v) and v >= 0)
    _fields(frame, "combo_uplift", _integer)
    _fields(frame, "keys", lambda v: isinstance(v, list) and all(map(_integer, v)))
    _fields(frame, "pressure", lambda v: isinstance(v, dict))
    _fields(
        frame.get("pressure") or {},
        "incoming pushed cancelled pending_before pending_after",
        lambda v: _integer(v) and v >= 0,
    )


def load_gallery_catalog(directory=None):
    """Return playable records and individual archive errors."""
    records, errors = {}, []
    for root in _catalog_roots(directory):
        try:
            paths = sorted(root.iterdir())
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append((root, str(exc)))
            continue
        for path in paths:
            if not path.name.endswith(".json.gz"):
                continue
            try:
                record = _read_record(path)
                _validate_for_gallery(record)
            except (
                OSError,
                EOFError,
                ValueError,
                OverflowError,
                CompressionError,
                RecursionError,
            ) as exc:
                errors.append((path, str(exc)))
            else:
                records[path.name] = record
    return sorted(
        records.values(),
        key=lambda r: (
            r.get("recorded_at") or "",
            r["total_app"] if r.get("total_app") is not None else float("-inf"),
        ),
        reverse=True,
    ), errors


def cohort_group(category, seeds, cap, *, scope="zero-garbage"):
    cohort = ",".join(map(str, sorted(seeds)))
    return f"{category}/{scope}/{cap}/cohort/{cohort}"


def individual_group(category, cap, *, scope="zero-garbage"):
    return f"{category}/{scope}/{cap}/individual"


def _scope(pressure):
    if pressure is None:
        return "zero-garbage"
    if pressure.traces or not pressure.chance:
        raise ValueError("Pressure archives require a positive uniform packet law")
    return pressure.name


def _improvements(records, candidates, timestamp):
    return {
        group: score
        for group, score in candidates.items()
        if all(
            r["recorded_at"] > timestamp
            or r["records"].get(group, float("-inf")) < score - 1e-12
            for r in records
        )
    }


def _keys(raw):
    keys = list(map(int, raw))
    while keys and keys[-1] == 11:
        keys.pop()
    if (
        not 1 <= len(keys) <= 15
        or keys[-1] != 10
        or any(key not in range(10) for key in keys[:-1])
    ):
        raise ValueError(
            "Expected a single lock ending with hard drop and trailing padding only"
        )
    return keys


def _verify(seed, steps, pressure):
    import numpy as np

    from qtris.survival.game import MatchedEnv, PressureLaw, surge_potential

    env = MatchedEnv(seed, pressure or PressureLaw(), len(steps))
    pieces = env.public()["pieces"].tolist()
    cols = 1 << np.arange(10)
    generated = productive = breaks = uplift = 0
    frames = []

    def frame(bank, combo, lines, last_attack, bonus, keys):
        return dict(
            rows=["".join(map(str, row)) for row in env._vis_board[-24:]],
            pieces=pieces,
            bank=bank,
            combo=combo,
            attack=generated,
            productive=productive,
            payable=surge_potential(bank),
            lines=lines,
            last_attack=last_attack,
            combo_uplift=bonus,
            keys=keys,
        )

    frames.append(frame(-1, -1, 0, 0, 0, []))
    for number, step in enumerate(steps, 1):
        keys = _keys(step["keys"])
        if "pieces_before" in step and list(step["pieces_before"]) != pieces:
            raise ValueError(f"Public queue differs before lock {number}")
        if pressure is not None:
            pending = int(env.public()["b2b_combo_garbage"][2])
            pushed_before = env._garbage_pushed_rows
        elif "pressure" in step:
            raise ValueError("A pressure trace requires its recorded pressure law")
        lock = env.play(keys)
        pieces = lock.observation["pieces"].tolist()
        combo = int(lock.observation["b2b_combo_garbage"][1])
        effects = [lock.bank, combo, lock.lines, lock.attack, int(lock.died)]
        board = ((env._board != 0) * cols).sum(axis=1)
        if effects != list(step["effect"]) or not np.array_equal(board, step["board"]):
            raise ValueError(f"Replay board or scoring differs at lock {number}")
        if "pieces_after" in step and list(step["pieces_after"]) != pieces:
            raise ValueError(f"Public queue differs after lock {number}")
        if lock.died or (lock.broke and pressure is None):
            raise ValueError(
                f"Record did not preserve survival and B2B at lock {number}"
            )
        generated += lock.attack
        productive += lock.productive
        breaks += int(lock.broke)
        uplift += lock.combo_uplift
        frames.append(
            frame(lock.bank, combo, lock.lines, lock.attack, lock.combo_uplift, keys)
        )
        if pressure is not None:
            waves, hole = env.arrivals[number - 1]
            incoming = sum(waves)
            cancelled = min(pending, lock.attack)
            receipt = dict(
                incoming=incoming,
                hole=hole if incoming else None,
                pending_before=pending,
                pending_after=int(lock.observation["b2b_combo_garbage"][2]),
                cancelled=cancelled,
                pushed=env._garbage_pushed_rows - pushed_before,
                uncancelled=lock.attack - cancelled,
                surge=lock.surge,
                broke=lock.broke,
            )
            if receipt != step.get("pressure"):
                raise ValueError(f"Replay pressure ledger differs at lock {number}")
            frames[-1]["pressure"] = receipt
    ending = frames[-1]["payable"]
    return dict(
        frames=frames,
        locks=len(steps),
        generated=generated,
        terminal_payable=ending,
        total_app=(generated + ending) / len(steps),
        productive_app=productive / len(steps),
        breaks=breaks,
        combo_uplift=uplift,
        died=False,
    )


@contextmanager
def _archive_lock(root):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def archive_replay(
    *,
    title,
    category,
    recorded_at,
    timestamp_source,
    seed,
    steps,
    cohort_app,
    cohort_games,
    source,
    group,
    score,
    directory=None,
    additional_records=None,
    cohort_survivors=None,
    cohort_totals=None,
    pressure=None,
):
    """Verify a complete trace against its pressure law and retain a record."""
    if not steps or category not in {"public", "attention", "offline"}:
        raise ValueError("Expected a complete trace and a supported replay category")
    timestamp = _timestamp(recorded_at)
    scores = {group: float(score), **(additional_records or {})}
    scope = _scope(pressure)
    if any(f"/{scope}/{len(steps)}/" not in key for key in scores):
        raise ValueError(
            "Replay record groups must match its pressure scope and horizon"
        )
    if not all(isfinite(s) for s in scores.values()):
        raise ValueError("Record scores must be finite")
    if cohort_totals is not None:
        generated, payable, locks = (
            cohort_totals[k] for k in ("generated", "payable", "locks")
        )
        if (
            locks <= 0
            or min(generated, payable) < 0
            or cohort_app is None
            or not isclose(
                (generated + payable) / locks, cohort_app, rel_tol=0, abs_tol=1e-12
            )
        ):
            raise ValueError("Cohort totals disagree with cohort APP")
    root = _storage() if directory is None else Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if not _improvements(load_catalog(directory), scores, timestamp):
        return None
    data = _verify(int(seed), steps, pressure)
    individual = individual_group(category, len(steps), scope=scope)
    if individual in scores and not isclose(
        scores[individual], data["total_app"], abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Reported individual APP differs from the replay")
    identity = [
        str(source),
        category,
        title,
        int(seed),
        [f["keys"] for f in data["frames"]],
    ]
    if pressure is not None:
        identity.append(pressure.reference_id)
        data["pressure"] = dict(
            law=scope, chance=pressure.chance, reference_id=pressure.reference_id
        )
    digest = sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[
        :24
    ]
    path = root / f"{digest}.json.gz"
    with _archive_lock(root):
        records = _improvements(load_catalog(directory), scores, timestamp)
        if not records:
            return None
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                old = json.load(handle)
            records = {**old["records"], **records}
        payload = dict(
            format=FORMAT,
            title=title,
            category=category,
            seed=int(seed),
            recorded_at=timestamp,
            timestamp_source=timestamp_source,
            cohort_app=cohort_app,
            cohort_games=cohort_games,
            cohort_survivors=cohort_survivors,
            cohort_totals=cohort_totals,
            source=str(source),
            records=records,
            **data,
        )
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        with NamedTemporaryFile(dir=root, prefix=".pending-", delete=False) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(gzip.compress(raw, mtime=0))
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
    return path


def archive_evaluation(
    games, *, title, cap, source, category="public", directory=None, pressure=None
):
    """Record the strongest complete game and improvements in matched cohort APP."""
    scope = _scope(pressure)
    valid = [
        g
        for g in games
        if g.get("trajectory")
        and len(g["trajectory"]) == cap
        and g["locks"] == cap
        and not g["died"]
        and (pressure is not None or not g["counts"].get("breaks", 0))
    ]
    if not valid:
        return None
    best = max(valid, key=lambda g: (g["counts"]["attack"] + g["payable"], -g["seed"]))
    individual = (best["counts"]["attack"] + best["payable"]) / cap
    group = individual_group(category, cap, scope=scope)
    additional = {}
    cohort_app = None
    cohort_totals = None
    if all(g["died"] or g["locks"] == cap for g in games) and all(
        g["payable"] is not None for g in games
    ):
        generated = sum(g["counts"]["attack"] for g in games)
        payable = sum(g["payable"] for g in games if not g["died"])
        locks = sum(g["locks"] for g in games)
        cohort_totals = dict(generated=generated, payable=payable, locks=locks)
        cohort_app = (generated + payable) / locks
    if len(valid) == len(games):
        matched = cohort_group(category, [g["seed"] for g in valid], cap, scope=scope)
        additional[matched] = cohort_app
    return archive_replay(
        title=title,
        category=category,
        recorded_at=datetime.now(UTC),
        timestamp_source="evaluation completion",
        seed=best["seed"],
        steps=best["trajectory"],
        cohort_app=cohort_app,
        cohort_totals=cohort_totals,
        cohort_games=len(games),
        cohort_survivors=sum(not g["died"] and g["locks"] == cap for g in games),
        source=source,
        group=group,
        score=individual,
        directory=directory,
        additional_records=additional,
        pressure=pressure,
    )
