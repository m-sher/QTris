"""Apply the frozen public surge rule to two disjoint packet-pressure panels."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from pressure_risk_calibration import (
    CHECKPOINT,
    FIELDS,
    HORIZONS,
    fingerprint,
    head_batches,
    ledger,
)
from pressure_risk_sample import (
    BlockTensorFlow,
    COLS,
    public_helpers,
    replay_positions,
    shapes_and_kicks,
)
from pressure_surge_screen import eligible, geometry_candidate, snapshot


PANELS = ("dev08", "rep08")
SOURCE = "public_finish_retile_closed2649_pressure15_packets_"
WORLD_DOMAIN = "qtris-emergency-surge-replication-v1"


def write(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, separators=(",", ":"))
        stream.write("\n")


def inputs(directory):
    original = json.loads(
        (directory / "live_fork_pressure15_fresh08.json").read_bytes()
    )
    source = dict(
        cap=original["cap"],
        pressure=original["pressure"],
        checkpoints={"selected": original["checkpoints"]["selected"]},
        seeds=[],
        selected=[],
        sources={},
    )
    seen = set(original["seeds"])
    split = {}
    for name in PANELS:
        path = directory / f"{SOURCE}{name}.json"
        verified = directory / f"{SOURCE}{name}_verified.json"
        proof = json.loads(verified.read_bytes())
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        panel = json.loads(raw)
        games = panel["episodes"]
        seeds = panel["seeds"]
        if (
            digest != proof["pressure_sha256"]
            or panel["cap"] != source["cap"]
            or panel["checkpoint_sha256"] != source["checkpoints"]["selected"]
            or any(panel["pressure"][k] != v for k, v in source["pressure"].items())
            or len(set(seeds)) != len(seeds)
            or set(seeds) & seen
            or [game["seed"] for game in games] != seeds
            or sum(len(game["trajectory"]) for game in games)
            != proof["pressure"]["locks"]
        ):
            raise ValueError(
                f"Pressure panel differs from its verified matched input {name}"
            )
        split[name] = seeds
        seen.update(seeds)
        source["seeds"].extend(seeds)
        source["selected"].extend(games)
        source["sources"][name] = dict(
            filename=path.name,
            sha256=digest,
            verified_sha256=fingerprint(verified),
            seeds=seeds,
        )
    return source, split


def prepare(directory, bundle, sample):
    sys.meta_path.insert(0, BlockTensorFlow())
    controller, attention_inputs = public_helpers()
    rules = shapes_and_kicks()
    source, split = inputs(directory)
    rows, tensors = [], []
    counts = {}
    for name, seeds in split.items():
        counts[name] = tally = Counter(played=0, eligible=0, safe_spend=0, geometry=0)
        for game in source["selected"]:
            seed = game["seed"]
            if seed not in seeds:
                continue
            for lock, event, position, slot, before in replay_positions(
                game, controller, rules
            ):
                tally["played"] += 1
                budget = source["cap"] - lock + 1
                if not eligible(position, event, budget):
                    continue
                tally["eligible"] += 1
                safe, candidate = geometry_candidate(position, slot)
                tally["safe_spend"] += safe
                if candidate is None:
                    continue
                tally["geometry"] += 1
                assert (position.features.board @ COLS).tolist() == before
                row = snapshot(seed, lock, position, name, budget, candidate, None)
                assert row["chosen_keys"] == event["keys"]
                rows.append(dict(**row, arm="selected", slot=slot))
                tensors.append(attention_inputs(position))
    assert "tensorflow" not in sys.modules
    write(bundle, source)
    if tensors:
        with sample.open("xb") as dest:
            np.savez_compressed(
                dest,
                **{
                    name: np.concatenate(items, axis=0)
                    for name, items in zip(
                        FIELDS, zip(*tensors, strict=True), strict=True
                    )
                },
            )
    write(
        sample.with_suffix(".json"),
        dict(
            source_sha256=fingerprint(bundle),
            tensor_sha256=fingerprint(sample) if tensors else None,
            source_inputs=source["sources"],
            checkpoint_hashes=source["checkpoints"],
            pressure=source["pressure"],
            horizons=HORIZONS,
            split=split,
            counts=counts,
            rows=rows,
        ),
    )
    print(json.dumps(dict(counts=counts, tensor_rows=len(rows))), flush=True)


def score(sample, curves_path, cohort_path):
    meta = ledger(sample)
    rows = meta["rows"]
    with np.load(sample, allow_pickle=False) as archive:
        arrays = tuple(archive[name] for name in FIELDS)
    chosen, device = [], None
    slots = np.array([row["slot"] for row in rows])
    assert arrays[-1][np.arange(len(rows)), slots].all()
    hashes = meta["checkpoint_hashes"]["selected"]
    for start, curves, device in head_batches(arrays, hashes):
        n = len(curves)
        chosen.append(curves[np.arange(n), slots[start : start + n]])
    forecasts = np.concatenate(chosen, axis=0)
    assert forecasts.shape == (len(rows), 24) and np.isfinite(forecasts).all()
    assert np.all((forecasts >= 0) & (forecasts <= 1)) and np.all(
        np.diff(forecasts, axis=-1) >= -1e-7
    )
    with curves_path.open("xb") as dest:
        np.savez_compressed(
            dest,
            curves=forecasts,
            device=device,
            tensor_sha256=meta["tensor_sha256"],
            ledger_sha256=fingerprint(sample.with_suffix(".json")),
            selected_sha256=json.dumps(hashes, sort_keys=True),
        )
    sites, roots, checked = [], {}, []
    for row, value in zip(rows, forecasts[:, -1], strict=True):
        p = float(value)
        checked.append(dict(seed=row["seed"], lock=row["lock"], chosen_h24=p))
        if p < 0.40:
            continue
        site = {k: v for k, v in row.items() if k not in {"arm", "slot"}}
        site["chosen_h24"] = p
        sites.append(site)
        seed = site["seed"]
        if seed not in roots or roots[seed]["ranking"] > site["ranking"]:
            roots[seed] = site
    write(
        cohort_path,
        dict(
            source_sha256=meta["source_sha256"],
            sample_sha256=meta["tensor_sha256"],
            curves_sha256=fingerprint(curves_path),
            source_inputs=meta["source_inputs"],
            tails=8,
            world_domain=WORLD_DOMAIN,
            split=meta["split"],
            geometry_counts=meta["counts"],
            counts=dict(two_rows_below_all_keeps=len(sites)),
            checked=checked,
            sites=sites,
            roots=list(roots.values()),
        ),
    )


def freeze_worlds(bundle, cohort_path, output):
    import pressure_risk_forks as live
    import verify_pressure_risk_forks as audit

    source = json.loads(bundle.read_bytes())
    cohort = json.loads(cohort_path.read_bytes())
    assert cohort["source_sha256"] == fingerprint(bundle)
    assert cohort["world_domain"] == WORLD_DOMAIN
    games = {game["seed"]: game for game in source["selected"]}
    worlds = []
    for root in cohort["roots"]:
        seed, lock = root["seed"], root["lock"]
        before = root["public"]
        historical = games[seed]["trajectory"][: lock - 1]
        cursor = len(historical) + sum(
            row["keys"][0] == 1 and not row["pieces_before"][1] for row in historical
        )
        raw = tuple(
            audit.PIECES.index(piece)
            for piece in audit.seed_draws(seed, source["cap"] + 9)
        )
        state = audit.State(
            tuple(before["board"]),
            cursor,
            before["pieces"][1],
            before["bank"],
            before["combo"],
        )
        assert state.pieces(raw) == before["pieces"]
        for trial in range(cohort["tails"]):
            with (
                patch.object(audit, "DOMAIN", WORLD_DOMAIN),
                patch.object(live, "DOMAIN", WORLD_DOMAIN),
            ):
                draws, remainder, arrivals, packets = audit.independent_world(
                    seed,
                    lock,
                    trial,
                    raw,
                    state,
                    before["packets"],
                    root["horizon"],
                    source["cap"],
                )
                check = live.world(
                    seed,
                    lock,
                    trial,
                    historical,
                    before["pieces"],
                    root["horizon"],
                    source["cap"],
                )
            assert (tuple(draws), remainder, arrivals) == check and before[
                "bag_remainders"
            ] == [remainder]
            begin = lock - 1
            worlds.append(
                dict(
                    seed=seed,
                    lock=lock,
                    trial=trial,
                    scheduled=root["horizon"],
                    draws=draws,
                    arrivals=arrivals[begin : begin + root["horizon"]],
                    pending_world=packets,
                )
            )
    write(
        output,
        dict(
            domain=WORLD_DOMAIN,
            tails=cohort["tails"],
            source_sha256=fingerprint(bundle),
            cohort_sha256=fingerprint(cohort_path),
            worlds=worlds,
        ),
    )


def read_worlds(bundle, cohort_path, worlds_path):
    source, cohort, plan = (
        json.loads(path.read_bytes()) for path in (bundle, cohort_path, worlds_path)
    )
    assert plan["domain"] == cohort["world_domain"] == WORLD_DOMAIN
    assert plan["source_sha256"] == cohort["source_sha256"] == fingerprint(bundle)
    assert plan["cohort_sha256"] == fingerprint(cohort_path)
    assert plan["tails"] == cohort["tails"] == 8
    assert all(
        fingerprint(CHECKPOINT / name) == digest
        for name, digest in source["checkpoints"]["selected"].items()
    )
    expected = [
        (root["seed"], root["lock"], trial, root["horizon"])
        for root in cohort["roots"]
        for trial in range(plan["tails"])
    ]
    worlds = plan["worlds"]
    assert [
        tuple(row[k] for k in ("seed", "lock", "trial", "scheduled")) for row in worlds
    ] == expected
    assert all(not row["pending_world"] for row in worlds)
    assert len({tuple(row["draws"]) for row in worlds}) == len(worlds)
    return (
        source,
        cohort,
        {(row["seed"], row["lock"], row["trial"]): row for row in worlds},
    )


def run_games(bundle, cohort_path, worlds_path, output):
    import pressure_risk_forks as live

    _, cohort, _ = read_worlds(bundle, cohort_path, worlds_path)
    argv = [
        sys.argv[0],
        str(bundle),
        str(cohort_path),
        str(output),
        "--tails",
        str(cohort["tails"]),
    ]
    with patch.object(live, "DOMAIN", WORLD_DOMAIN), patch.object(sys, "argv", argv):
        live.main()


def verify_games(bundle, cohort_path, worlds_path, raw_path, sample, curves, output):
    import verify_pressure_risk_forks as audit

    source, cohort, worlds = read_worlds(bundle, cohort_path, worlds_path)
    receipt = json.loads(raw_path.read_bytes())
    assert receipt["cohort_sha256"] == fingerprint(cohort_path)
    for row in receipt["rows"]:
        expected = worlds[row["seed"], row["lock"], row["trial"]]
        assert all(
            row[k] == expected[k]
            for k in ("scheduled", "draws", "arrivals", "pending_world")
        )
    with patch.object(audit, "DOMAIN", WORLD_DOMAIN):
        result = audit.verify(source, cohort, receipt, allow_partial=False)
    result["spend_screen"] = audit.verify_spend_screen(source, cohort, sample, curves)
    with np.load(curves, allow_pickle=False) as forecast:
        checked = [
            dict(seed=site["seed"], lock=site["lock"], chosen_h24=float(risk))
            for site, risk in zip(
                ledger(sample)["rows"], forecast["curves"][:, -1], strict=True
            )
        ]
    assert checked == cohort["checked"]
    assert [site for site in checked if site["chosen_h24"] >= 0.40] == [
        {field: site[field] for field in ("seed", "lock", "chosen_h24")}
        for site in cohort["sites"]
    ]
    result.update(
        source_sha256=fingerprint(bundle),
        cohort_sha256=fingerprint(cohort_path),
        worlds_sha256=fingerprint(worlds_path),
        receipt_sha256=fingerprint(raw_path),
    )
    assert "tensorflow" not in sys.modules
    write(output, result)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name, fields in (
        ("prepare", ("source_dir", "bundle", "sample")),
        ("score", ("sample", "curves", "cohort")),
        ("worlds", ("bundle", "cohort", "output")),
        ("run", ("bundle", "cohort", "worlds", "output")),
        ("verify", ("bundle", "cohort", "worlds", "raw", "sample", "curves", "output")),
    ):
        sub = commands.add_parser(name)
        for field in fields:
            sub.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        if (
            args.bundle.exists()
            or args.sample.exists()
            or args.sample.with_suffix(".json").exists()
        ):
            parser.error("Expected fresh prepared paths")
        prepare(args.source_dir, args.bundle, args.sample)
    elif args.mode == "score":
        if args.curves.exists() or args.cohort.exists():
            parser.error("Expected fresh scored output paths")
        score(args.sample, args.curves, args.cohort)
    elif args.mode == "worlds":
        freeze_worlds(args.bundle, args.cohort, args.output)
    elif args.mode == "run":
        run_games(args.bundle, args.cohort, args.worlds, args.output)
    else:
        verify_games(
            args.bundle,
            args.cohort,
            args.worlds,
            args.raw,
            args.sample,
            args.curves,
            args.output,
        )


if __name__ == "__main__":
    main()
