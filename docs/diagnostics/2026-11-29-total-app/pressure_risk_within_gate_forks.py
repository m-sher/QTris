"""Freeze and replay public within-gate risk contrasts on independent matched tails."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

import pressure_risk_forks as runner
import verify_pressure_risk_forks as verifier


DOMAIN = "qtris-within-gate-h24-v1"
HORIZON = 48
TAILS = 4


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, document):
    with path.open("x") as output:
        json.dump(document, output, indent=2, allow_nan=False)
        output.write("\n")


def normalize(value):
    return json.loads(json.dumps(value))


def freeze(source_path, cohort_path, older_path, target):
    source, cohort, older = (
        json.loads(path.read_bytes()) for path in (source_path, cohort_path, older_path)
    )
    if cohort["source_sha256"] != digest(source_path):
        raise ValueError("Cohort differs from the archived pressure receipt")
    assert (
        older["source_sha256"] == cohort["source_sha256"] and older["domain"] != DOMAIN
    )
    selected = {(r["seed"], r["lock"]) for r in cohort["roots"]}
    previous = {}
    for row in older["rows"]:
        key = row["seed"], row["lock"]
        if key in selected:
            previous.setdefault(key, []).append(
                [row["draws"], row["arrivals"], row["pending_world"]]
            )
    games = {g["seed"]: g for g in source["selected"]}
    environment, rules = verifier.pressure_environment(), verifier.shapes_and_kicks()
    cap = source["cap"]
    worlds = []
    checked = 0
    with (
        patch.object(runner, "DOMAIN", DOMAIN),
        patch.object(verifier, "DOMAIN", DOMAIN),
    ):
        for root in cohort["roots"]:
            seed, lock = root["seed"], root["lock"]
            game = games[seed]
            raw = tuple(
                verifier.PIECES.index(p) for p in verifier.seed_draws(seed, cap + 9)
            )
            prefix = game["trajectory"][: lock - 1]
            factual = game["trajectory"][lock - 1]
            assert factual["keys"] == root["chosen_keys"]
            source_arrivals = verifier.original_arrivals(seed, cap)
            env = environment(seed, source_arrivals)
            obs = env._reset().observation
            state = verifier.State()
            for i, event in enumerate(prefix):
                state, obs, _, _ = verifier.key_record(
                    event, state, raw, env, obs, source_arrivals[i], rules
                )
                checked += 1
            state_pieces = state.pieces(raw)
            lengths = [n for n, _ in state.packets]
            known = root["public"]
            assert (
                state_pieces == known["pieces"]
                and list(state.board) == known["board"]
                and state.bank == known["bank"]
                and state.combo == known["combo"]
                and lengths == known["packets"]
                and sum(lengths) == known["pending"]
            )
            verifier.hard_admission(root, state, raw, lengths, rules)
            for trial in range(TAILS):
                scheduled = min(HORIZON, root["horizon"], cap - lock + 1)
                draws, mask, arrivals, packets = verifier.independent_world(
                    seed, lock, trial, raw, state, lengths, scheduled, cap
                )
                production_draws, production_mask, production_arrivals = runner.world(
                    seed, lock, trial, prefix, state_pieces, scheduled, cap
                )
                assert (
                    list(production_draws),
                    production_mask,
                    production_arrivals,
                ) == (list(draws), mask, arrivals)
                hidden = Random(str((DOMAIN + "/holes", seed, lock, trial)))
                assert packets == [(n, hidden.randrange(10), 1) for n in lengths]
                assert mask in known["bag_remainders"]
                arrivals = normalize(arrivals[lock - 1 : lock - 1 + scheduled])
                packet_world = normalize(packets)
                for prior_draws, prior_arrivals, prior_packets in previous.get(
                    (seed, lock), ()
                ):
                    assert [list(draws), arrivals, packet_world] != [
                        prior_draws,
                        prior_arrivals,
                        prior_packets,
                    ]
                    assert draws != prior_draws and arrivals != prior_arrivals
                worlds.append(
                    dict(
                        seed=seed,
                        lock=lock,
                        trial=trial,
                        split=root["split"],
                        scheduled=scheduled,
                        draws=list(draws),
                        arrivals=arrivals,
                        pending_world=packet_world,
                    )
                )
    assert "tensorflow" not in sys.modules
    write(
        target,
        dict(
            domain=DOMAIN,
            horizon=HORIZON,
            tails=TAILS,
            source_sha256=digest(source_path),
            cohort_sha256=digest(cohort_path),
            prior_receipt_sha256=digest(older_path),
            checked_prefix_keys=checked,
            overlap_with_original=[list(key) for key in sorted(previous)],
            worlds=worlds,
        ),
    )


def read_plan(plan_path, source, cohort):
    plan = json.loads(plan_path.read_bytes())
    if (
        plan["domain"] != DOMAIN
        or plan["horizon"] != HORIZON
        or plan["tails"] != TAILS
        or plan["source_sha256"] != digest(source)
        or plan["cohort_sha256"] != digest(cohort)
    ):
        raise ValueError("Prospective world plan and run inputs differ")
    roots = json.loads(cohort.read_bytes())["roots"]
    expected = [(r["seed"], r["lock"], i) for r in roots for i in range(TAILS)]
    assert [(r["seed"], r["lock"], r["trial"]) for r in plan["worlds"]] == expected
    return plan


def run(source, cohort, plan_path, target):
    read_plan(plan_path, source, cohort)
    argv = [
        sys.argv[0],
        str(source),
        str(cohort),
        str(target),
        "--horizon",
        str(HORIZON),
        "--tails",
        str(TAILS),
    ]
    with patch.object(runner, "DOMAIN", DOMAIN), patch.object(sys, "argv", argv):
        runner.main()


def verify(source, cohort, plan_path, raw_path, target):
    frozen = read_plan(plan_path, source, cohort)
    worlds = {(r["seed"], r["lock"], r["trial"]): r for r in frozen["worlds"]}
    source_data, cohort_data, raw = (
        json.loads(path.read_bytes()) for path in (source, cohort, raw_path)
    )
    assert raw["source_sha256"] == digest(source)
    assert raw["cohort_sha256"] == digest(cohort)
    for row in raw["rows"]:
        expected = worlds[row["seed"], row["lock"], row["trial"]]
        for key in ("split", "scheduled", "draws", "arrivals", "pending_world"):
            if row[key] != expected[key]:
                raise ValueError("Played continuation differs from the frozen world")
    with patch.object(verifier, "DOMAIN", DOMAIN):
        result = verifier.verify(source_data, cohort_data, raw, False)
    result.update(
        world_plan_sha256=digest(plan_path),
        receipt_sha256=digest(raw_path),
        source_sha256=digest(source),
        cohort_sha256=digest(cohort),
        domain=DOMAIN,
    )
    write(target, result)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, parameters in (
        ("freeze", ("source", "cohort", "older", "output")),
        ("run", ("source", "cohort", "plan", "output")),
        ("verify", ("source", "cohort", "plan", "raw", "output")),
    ):
        command = modes.add_parser(mode)
        for parameter in parameters:
            command.add_argument(parameter, type=Path)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Expected a fresh output")
    if a.mode == "freeze":
        freeze(a.source, a.cohort, a.older, a.output)
    elif a.mode == "run":
        run(a.source, a.cohort, a.plan, a.output)
    else:
        verify(a.source, a.cohort, a.plan, a.raw, a.output)


if __name__ == "__main__":
    main()
