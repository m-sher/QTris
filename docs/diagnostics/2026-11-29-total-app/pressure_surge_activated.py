"""Freeze and test the actual spends from the independent long pressure panel."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from unittest.mock import patch

from pressure_risk_calibration import fingerprint
from pressure_surge_live import enable_patterns, public_spend, read
from pressure_surge_replication import freeze_worlds, read_worlds, run_games, write


DOMAIN = "qtris-emergency-surge-activated512-v1"


def verify_roots(source, roots, audit, rules):
    games = {game["seed"]: game for game in source["selected"]}
    environment = audit.pressure_environment()
    count = 0
    for root in roots:
        seed, lock, cap = root["seed"], root["lock"], source["cap"]
        draws = tuple(
            audit.PIECES.index(piece) for piece in audit.seed_draws(seed, cap + 9)
        )
        arrivals = audit.original_arrivals(seed, cap)
        game = games[seed]["trajectory"]
        env = environment(seed, arrivals)
        observation = env._reset().observation
        state = audit.State()
        for i, event in enumerate(game[: lock - 1]):
            state, observation, _, _ = audit.key_record(
                event, state, draws, env, observation, arrivals[i], rules
            )
            assert not env._episode_ended
            count += 1
        public = root["public"]
        assert list(state.board) == public["board"]
        assert state.pieces(draws) == list(public["pieces"])
        assert (state.bank, state.combo) == (public["bank"], public["combo"])
        assert not state.packets and not public["packets"] and not public["pending"]
        audit.hard_admission(root, state, draws, (), rules)
        _, _, facts, _ = audit.key_record(
            game[lock - 1], state, draws, env, observation, arrivals[lock - 1], rules
        )
        assert facts["broke"] and facts["surge"] == root["bank"]
    return dict(
        prefix_locks=count,
        factual_spend_keys=len(roots),
        both_first_keys=2 * len(roots),
    )


def prepare(raw_path, verified_path, bundle, cohort_path, worlds_path):
    enable_patterns()
    from mcts_pc_options import lock_keys
    from pressure_risk_sample import (
        BlockTensorFlow,
        chosen_slot,
        public_helpers,
        replay_positions,
    )
    from pressure_surge_screen import snapshot
    import verify_pressure_risk_forks as audit

    sys.meta_path.insert(0, BlockTensorFlow())
    raw, verified = read(raw_path), read(verified_path)
    assert fingerprint(raw_path) == verified["source_sha256"]
    assert raw["cap"] == 512 and raw["seeds"] == verified["seeds"]
    source = dict(
        cap=raw["cap"],
        pressure=raw["pressure"],
        checkpoints={"selected": raw["checkpoint"]},
        seeds=raw["seeds"],
        selected=raw["surge"],
        live_sha256=fingerprint(raw_path),
        live_verified_sha256=fingerprint(verified_path),
    )
    controller, _ = public_helpers()
    rules = audit.shapes_and_kicks()
    bot = controller(single_packet_limit=4)
    roots = []
    for game, audited in zip(
        source["selected"], verified["surge"]["games"], strict=True
    ):
        assert game["seed"] == audited["seed"]
        all_spends = {record["lock"]: record for record in audited["activations"]}
        if not all_spends:
            continue
        found = 0
        for lock, event, position, _, _ in replay_positions(game, controller, rules):
            if lock not in all_spends:
                continue
            spent = all_spends[lock]
            assert event["decision_reason"] == "anytime_emergency_surge"
            slot = chosen_slot(position, lock_keys(spent["chosen_keys"]), rules)
            p = spent["chosen_h24"]
            details = public_spend(position, slot, p, event["keys"], bot)
            assert details == {k: spent[k] for k in details}
            room = source["cap"] - lock + 1
            root = snapshot(game["seed"], lock, position, "live512", room, details, p)
            root.update(factual_spend=True, horizon=min(48, room))
            roots.append(root)
            found += 1
        assert found == len(all_spends)
    assert roots and "tensorflow" not in sys.modules
    checked = verify_roots(source, roots, audit, rules)
    write(bundle, source)
    write(
        cohort_path,
        dict(
            source_sha256=fingerprint(bundle),
            live_sha256=source["live_sha256"],
            live_verified_sha256=source["live_verified_sha256"],
            split={"live512": source["seeds"]},
            tails=8,
            world_domain=DOMAIN,
            checked=checked,
            roots=roots,
        ),
    )
    with patch("pressure_surge_replication.WORLD_DOMAIN", DOMAIN):
        freeze_worlds(bundle, cohort_path, worlds_path)
        read_worlds(bundle, cohort_path, worlds_path)
    assert "tensorflow" not in sys.modules


def run(source, cohort, worlds, output):
    with patch("pressure_surge_replication.WORLD_DOMAIN", DOMAIN):
        run_games(source, cohort, worlds, output)


def verify(bundle, cohort_path, worlds_path, raw_path, output):
    from verify_pressure_risk_forks import verify as audit

    with patch("pressure_surge_replication.WORLD_DOMAIN", DOMAIN):
        source, cohort, worlds = read_worlds(bundle, cohort_path, worlds_path)
    receipt = json.loads(raw_path.read_bytes())
    assert receipt["cohort_sha256"] == fingerprint(cohort_path)
    for row in receipt["rows"]:
        expected = worlds[row["seed"], row["lock"], row["trial"]]
        assert all(
            row[k] == expected[k]
            for k in ("scheduled", "draws", "arrivals", "pending_world")
        )
    with patch("verify_pressure_risk_forks.DOMAIN", DOMAIN):
        result = audit(source, cohort, receipt, allow_partial=False)
    assert "tensorflow" not in sys.modules
    write(
        output,
        dict(
            **result,
            source_sha256=fingerprint(bundle),
            cohort_sha256=fingerprint(cohort_path),
            worlds_sha256=fingerprint(worlds_path),
            receipt_sha256=fingerprint(raw_path),
        ),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="mode", required=True)
    for mode, func, args in (
        ("prepare", prepare, ("raw", "verified", "bundle", "cohort", "worlds")),
        ("run", run, ("bundle", "cohort", "worlds", "output")),
        ("verify", verify, ("bundle", "cohort", "worlds", "played", "output")),
    ):
        selected = command.add_parser(mode)
        for name in args:
            selected.add_argument(name, type=Path)
        selected.set_defaults(func=func, names=args)
    args = parser.parse_args()
    args.func(*(getattr(args, name) for name in args.names))


if __name__ == "__main__":
    main()
