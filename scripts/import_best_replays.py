"""Backfill the QTris replay gallery from complete historical key traces."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import file_digest
import json
from math import isclose
import os
from pathlib import Path

from qtris.demo.replay_archive import (
    archive_replay,
    cohort_group,
    individual_group,
)


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = ROOT / "docs/diagnostics/2026-11-29-total-app"
PATTERNS = "pc_patterns/"
STUDENT_EVALUATION = "sold_pc18_distill_holdout01.json"
STUDENT_CHECKPOINT = ROOT / "checkpoints/survival_sold_pc18_distill_01"
STUDENT_SEED = 1022328764


@dataclass(frozen=True)
class Source:
    path: str
    title: str
    cap: int
    arm: str | None = None
    category: str = "public"
    format: str = "games"


SOURCES = (
    Source(
        "native_preview_hold01.json",
        "Native five-preview baseline",
        192,
        "baseline",
        format="native",
    ),
    Source(
        "native_384.json",
        "Native five-preview baseline",
        384,
        "baseline",
        format="native",
    ),
    Source("sold_2048_keyplay01.json", "Sold Slear at 2,048 selections", 192),
    Source("sold_768_base01.json", "Sold Slear at 768 selections", 192),
    Source("sold_768_pc01.json", "Sold Slear PC18", 192),
    Source("sold_pc_long01.json", "Sold Slear PC18", 512),
    Source(PATTERNS + "retro_warm_live01.json", "Sold Slear PC18", 320, "sold_pc18"),
    Source(
        PATTERNS + "retro_warm_live01.json",
        "Sold Slear with warm PC book",
        320,
        "warm_bellman",
    ),
    Source(
        PATTERNS + "public_pc_keyplay01.json",
        "Sold Slear with public PC search",
        512,
        "pc_bridge",
    ),
    Source(
        PATTERNS + "public_pc_keyplay_fresh01.json", "Sold Slear PC18", 384, "sold_pc18"
    ),
    Source(
        PATTERNS + "public_pc_keyplay_fresh01.json",
        "Sold Slear with public PC search",
        384,
        "pc_bridge",
    ),
    Source(
        PATTERNS + "public_pc_keyplay_reserve01.json",
        "Sold Slear with PC search and reserve finish",
        512,
        "pc_bridge",
    ),
    Source(
        PATTERNS + "public_pc_keyplay_reserve_fresh01.json",
        "Sold Slear with PC search and reserve finish",
        384,
        "pc_bridge",
    ),
    Source(
        PATTERNS + "published_family_cycle01.jsonl",
        "Curated opening family",
        70,
        format="family",
    ),
    Source(
        PATTERNS + "published_family_sold_public01.json",
        "Sold Slear with public PC search",
        192,
        "baseline",
    ),
    Source(
        PATTERNS + "published_family_sold_public01.json",
        "Sold Slear with public PC search and opening families",
        192,
        "family",
    ),
    Source(
        PATTERNS + "chain100_b.jsonl",
        "Known-stream chain",
        100,
        category="offline",
        format="chain",
    ),
    Source(
        PATTERNS + "chain100_c.jsonl",
        "Known-stream chain",
        100,
        category="offline",
        format="chain",
    ),
    Source(
        PATTERNS + "chain100_joint01.jsonl",
        "Known-stream chain",
        100,
        category="offline",
        format="chain",
    ),
    Source(
        PATTERNS + "oracle_book_361200_100.jsonl",
        "Known-stream PC planner · 100 locks",
        100,
        category="offline",
        format="qualifying_oracle",
    ),
    Source(
        PATTERNS + "oracle_book_361400_200.jsonl",
        "Known-stream PC planner · 200 locks",
        200,
        category="offline",
        format="qualifying_oracle",
    ),
    Source(
        PATTERNS + "retro_closure_361200_100.jsonl",
        "Known-stream PC planner · expanded move library · 100 locks",
        100,
        category="offline",
        format="qualifying_oracle",
    ),
)


def location(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def timestamp(path, explicit=None):
    if explicit is not None:
        return datetime.fromisoformat(explicit), "artifact completion timestamp"
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc), "artifact mtime"


def read(path):
    with path.open() as handle:
        if path.suffix == ".jsonl":
            header, *games = (json.loads(line) for line in handle if line.strip())
            return header, games
        return json.load(handle), None


def source_games(source, header, rows, directory):
    if source.format == "qualifying_oracle":
        if "source_report" in header:
            report = json.loads(
                (directory / Path(header["source_report"]).name).read_text()
            )
            if report["overlay_sha256"] != header["overlay_sha256"]:
                raise ValueError("Cohort and trace use different move libraries")
            count = len(report["outcomes"])
        else:
            count = header["settings"]["games"]
        return [
            g
            for g in rows
            if g["target_at_cap"]
            and (
                g.get("verified_scalar_key_replay")
                or g.get("verified_independent_key_replay")
            )
        ], count
    if source.format == "chain":
        return [g for g in rows if g["reached_cap"] and g["real_replay"]], len(rows)
    if source.format == "family":
        return [g for g in rows if g["verified_real_keys"]], len(rows)
    if source.format == "native":
        games = header[source.arm]["episodes"]
    else:
        games = (header["arms"][source.arm] if source.arm else header)["games"]
    return games, len(games)


def step_fields(event, next_event):
    row = dict(
        keys=event["keys"],
        board=event.get("post_board", event.get("after", event.get("board"))),
        effect=event.get("effect", event.get("effects")),
    )
    before = event.get("pieces_before", event.get("pieces"))
    after = event.get("pieces_after")
    if after is None and before is not None and next_event is not None:
        after = next_event.get("pieces_before", next_event.get("pieces"))
    if before is not None:
        row["pieces_before"] = before
    if after is not None:
        row["pieces_after"] = after
    return row


def completed_game(game, cap):
    if game.get("locks", game.get("completed_locks")) != cap or game.get("died"):
        return None
    events = game.get("trajectory", game.get("events"))
    if events is None:
        events = [event for segment in game["segments"] for event in segment["steps"]]
    if len(events) != cap:
        raise ValueError(f"Incomplete key ledger for seed {game['seed']}")
    steps = [
        step_fields(e, nxt) for e, nxt in zip(events, [*events[1:], None], strict=True)
    ]
    bank = -1
    attack = 0
    for step in steps:
        after, _, _, generated, died = step["effect"]
        if died or after < bank:
            return None
        attack += generated
        bank = after
    payable = bank if bank >= 4 else 0
    if payable != game.get("payable", game.get("terminal_payable")):
        raise ValueError(f"Payable bank differs for seed {game['seed']}")
    total_app = (attack + payable) / cap
    reported = game.get("total_app", game.get("realized_plus_cashable_app"))
    if not isclose(total_app, reported, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Total APP differs for seed {game['seed']}")
    return dict(
        seed=game["seed"],
        steps=steps,
        score=total_app,
        generated=attack,
        payable=payable,
    )


def historical_candidates(diagnostics):
    for source in SOURCES:
        path = diagnostics / source.path
        if not path.is_file():
            print(f"Missing source: {location(path)}")
            continue
        header, rows = read(path)
        games, count = source_games(source, header, rows, path.parent)
        if source.format == "qualifying_oracle":
            checked = json.loads(
                path.with_name(f"{path.stem}_keycheck.json").read_text()
            )
            with path.open("rb") as handle:
                if (
                    checked["source_sha256"]
                    != file_digest(handle, "sha256").hexdigest()
                ):
                    raise ValueError(f"Keycheck refers to a different trace at {path}")
            observed = {
                (
                    g["seed"],
                    g["completed_locks"],
                    g["gross_attack"],
                    g["terminal_payable"],
                )
                for g in games
            }
            expected = {
                (g["seed"], g["locks"], g["generated"], g["payable"])
                for g in checked["rows"]
            }
            if observed != expected:
                raise ValueError(
                    f"Game-core keycheck disagrees with the qualifying traces at {path}"
                )
        complete = [g for row in games if (g := completed_game(row, source.cap))]
        if not complete:
            continue
        candidate = max(complete, key=lambda g: (g["score"], -g["seed"]))
        provenance = location(path)
        if source.arm:
            provenance += f"#{source.arm}"
        if source.format == "qualifying_oracle":
            provenance += (
                f" ({len(complete)}/{count} reached the cap at 1.2+ total APP)"
            )
        elif len(complete) != count:
            provenance += f" ({len(complete)}/{count} complete preserving episodes)"
        stamp, stamp_source = timestamp(path, header.get("finished_at"))
        extra = {}
        cohort_app = None
        cohort_totals = None
        if len(complete) == count and count > 1:
            generated = sum(g["generated"] for g in complete)
            payable = sum(g["payable"] for g in complete)
            locks = source.cap * count
            cohort_totals = dict(generated=generated, payable=payable, locks=locks)
            cohort_app = (generated + payable) / locks
            group = cohort_group(
                source.category, [g["seed"] for g in complete], source.cap
            )
            extra[group] = cohort_app
        yield dict(
            seed=candidate["seed"],
            steps=candidate["steps"],
            score=candidate["score"],
            title=source.title,
            category=source.category,
            recorded_at=stamp,
            timestamp_source=stamp_source,
            cohort_app=cohort_app,
            cohort_totals=cohort_totals,
            cohort_games=count,
            source=provenance,
            group=individual_group(source.category, source.cap),
            additional_records=extra,
        )


def regenerate_attention(diagnostics):
    import numpy as np

    from qtris.survival.experiment import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.legacy_attention import open_legacy_controllers

    class RecordingEnv(MatchedEnv):
        def __init__(self, seed, cap):
            super().__init__(seed, PressureLaw(), cap)
            self.trace = []

        def play(self, keys):
            before = self.public()["pieces"].tolist()
            lock = super().play(keys)
            self.trace.append(
                dict(
                    keys=list(map(int, keys)),
                    board=((self._board != 0) * (1 << np.arange(10)))
                    .sum(axis=1)
                    .tolist(),
                    effect=[
                        lock.bank,
                        int(lock.observation["b2b_combo_garbage"][1]),
                        lock.lines,
                        lock.attack,
                        int(lock.died),
                    ],
                    pieces_before=before,
                    pieces_after=lock.observation["pieces"].tolist(),
                )
            )
            return lock

    path = diagnostics / STUDENT_EVALUATION
    manifest, _ = read(STUDENT_CHECKPOINT / "pilot_manifest.json")
    files = {path: manifest["heldout_sha256"]}
    files.update(
        (STUDENT_CHECKPOINT / name, value)
        for name, value in manifest["model_files_sha256"].items()
    )
    for candidate, expected in files.items():
        with candidate.open("rb") as handle:
            actual = file_digest(handle, "sha256").hexdigest()
        if expected != actual:
            raise ValueError(f"Checkpoint provenance differs for {location(candidate)}")
    historical, _ = read(path)
    old = next(
        g for g in historical["student"]["episodes"] if g["seed"] == STUDENT_SEED
    )
    cap = historical["cap"]
    env = RecordingEnv(STUDENT_SEED, cap)
    with ExitStack() as stack:
        (player,), (checkpoint,) = open_legacy_controllers(stack, STUDENT_CHECKPOINT)
        new = run_episode(player, env, cap)
    differing = [
        key for key in old if key not in {"seed", "timings"} and old[key] != new[key]
    ]
    if differing:
        raise ValueError(
            f"Regeneration differs from historical episode: {', '.join(differing)}"
        )
    stamp, stamp_source = timestamp(path)
    now = datetime.now(timezone.utc)
    provenance = (
        f"{location(path)}#student; recorded evaluation {stamp.isoformat()} ({stamp_source}); "
        f"regenerated from {location(checkpoint)}; all non-timing episode fields matched"
    )
    return dict(
        title="Sold-distilled single-pass attention",
        category="attention",
        recorded_at=now,
        timestamp_source="key trace regeneration completion",
        seed=STUDENT_SEED,
        steps=env.trace,
        cohort_app=historical["student"]["total_app"],
        cohort_totals=dict(
            generated=historical["student"]["realized"],
            payable=historical["student"]["payable_bank"],
            locks=historical["student"]["locks"],
        ),
        cohort_games=len(historical["student"]["episodes"]),
        cohort_survivors=historical["student"]["completed"],
        source=provenance,
        group=individual_group("attention", cap),
        score=new["realized_plus_cashable_app"],
    )


def show(candidate):
    cohort = (
        f"; {candidate['cohort_games']}-game APP {candidate['cohort_app']:.6f}"
        if candidate["cohort_app"] is not None
        else ""
    )
    print(
        f"{candidate['recorded_at'].isoformat()} {candidate['category']} "
        f"{len(candidate['steps'])} locks, seed {candidate['seed']}, "
        f"APP {candidate['score']:.6f}{cohort} {candidate['source']}",
        flush=True,
    )


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, default=DIAGNOSTICS)
    parser.add_argument("--directory", type=Path, help="Destination replay archive")
    parser.add_argument(
        "--dry-run", action="store_true", help="List eligible source replays"
    )
    parser.add_argument(
        "--regenerate-attention",
        action="store_true",
        help="Run CPU attention and match the frozen evaluation ledger",
    )
    args = parser.parse_args()
    candidates = sorted(
        historical_candidates(args.diagnostics), key=lambda g: g["recorded_at"]
    )
    failures = []
    for candidate in candidates:
        show(candidate)
        if not args.dry_run:
            try:
                saved = archive_replay(**candidate, directory=args.directory)
            except ValueError as error:
                failures.append(candidate["source"])
                print(f"  Verification failed: {error}", flush=True)
            else:
                print(
                    f"  Saved {saved.name}" if saved else "  Existing record",
                    flush=True,
                )
    if args.regenerate_attention and not args.dry_run:
        attention = regenerate_attention(args.diagnostics)
        show(attention)
        saved = archive_replay(**attention, directory=args.directory)
        print(f"  Saved {saved.name}" if saved else "  Existing record", flush=True)
    if failures:
        parser.exit(1, f"Verification failed for {len(failures)} source replays\n")


if __name__ == "__main__":
    main()
