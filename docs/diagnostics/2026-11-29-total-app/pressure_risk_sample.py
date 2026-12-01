"""Freeze exact public attention inputs and censor masks for executed pressure actions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import landing, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import lock_keys


ARMS = ("selected", "paired_fit")
HORIZONS = (6, 12, 24)
NEURAL = {"anytime_mcts", "anytime_prior"}
FIELDS = ("boards", "pieces", "counters", "placements", "legal")
COLS = 1 << np.arange(10)


class BlockTensorFlow:
    def find_spec(self, fullname, *_):
        if fullname.split(".")[0] == "tensorflow":
            raise RuntimeError("Pressure input preparation cannot load TensorFlow")


def public_helpers():
    engine = core().__init__.__globals__
    package = ModuleType("TetrisEnv")
    package.__path__ = [str(Path(engine["__file__"]).parent)]
    for name in ("PieceType", "RotationSystem", "spawn_envelope_blocked"):
        setattr(package, name, engine[name])
    environment = ModuleType("TetrisEnv.PyTetrisEnv")
    for name in ("SPAWN_ROW", "SPAWN_ENVELOPE", "DEATH_HEIGHT_CAP"):
        setattr(environment, name, engine[name])
    with patch.dict(
        sys.modules, {package.__name__: package, environment.__name__: environment}
    ):
        from qtris.survival.controller import Controller
        from qtris.survival.legacy_attention import attention_inputs

    return Controller, attention_inputs


def chosen_slot(position, keys, rules):
    matches = [i for i, action in enumerate(position.candidates) if action.keys == keys]
    if not matches and position.features.known.all():
        pieces = position.observation.pieces
        hold = keys[0] == 1
        piece = (pieces[1] or pieces[2]) if hold else pieces[0]
        board = tuple(map(int, position.features.board @ COLS))
        pose, _ = landing(board, piece, keys[hold:], rules)
        matches = [
            i
            for i, action in enumerate(position.candidates)
            if action.placement == pose and action.is_hold == hold
        ]
    if len(matches) != 1:
        raise ValueError("The executed key must map to a unique public legal class")
    return matches[0]


def replay_positions(game, controller, rules):
    bot = controller(single_packet_limit=4)
    before, bank, combo = [0] * 40, -1, -1
    for index, event in enumerate(game["trajectory"], 1):
        pending = event["pressure"]["pending_before"]
        visible = (np.asarray(before[-24:])[:, None] & COLS) != 0
        observation = dict(
            board=visible[..., None],
            pieces=event["pieces_before"],
            b2b_combo_garbage=[bank, combo, pending],
        )
        position = bot.collect(observation)
        slot = chosen_slot(position, lock_keys(event["keys"]), rules)
        chosen = position.candidates[slot]
        bot.commit(position, chosen)
        yield index, event, position, slot, before
        before, bank, combo = event["board"], *event["effect"][:2]


def capture(game, arm, controller, attention_inputs, rules):
    trajectory = game["trajectory"]
    if len(trajectory) != game["locks"] or game["own_death"] != bool(
        trajectory[-1]["effect"][4]
    ):
        raise ValueError("Pressure source has an incomplete or mislabeled key ledger")
    for index, event, position, slot, before in replay_positions(
        game, controller, rules
    ):
        observed = position.observation
        pending = observed.pending
        row = dict(
            arm=arm,
            seed=game["seed"],
            lock=index,
            reason=event["decision_reason"],
            pending=pending,
            neural=event["decision_reason"] in NEURAL,
        )
        if position.coverage_complete and position.features.known.all():
            exact = (position.features.board @ COLS).tolist()
            if exact != before or sum(position.pending_packets or ()) != pending:
                raise ValueError(
                    "Public reconstruction disagrees with the verified event ledger"
                )
            inputs = attention_inputs(position)
            assert inputs[-1][0, slot]
            remaining = len(trajectory) - index + 1
            lethal = [game["own_death"] and remaining <= h for h in HORIZONS]
            row.update(
                slot=slot,
                observed=[
                    death or remaining >= h
                    for death, h in zip(lethal, HORIZONS, strict=True)
                ],
                death=lethal,
                locks_to_death=remaining if game["own_death"] else None,
                height=next((40 - i for i, value in enumerate(exact) if value), 0),
                active_bank=observed.b2b >= 0,
                certain_all=all(
                    action.certainly_dies for action in position.candidates
                ),
                certain_played=position.candidates[slot].certainly_dies,
            )
            yield row, inputs
        else:
            yield {**row, "missing": "incomplete_public_coverage"}, None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ledger = args.output.with_suffix(".json")
    if args.output.suffix != ".npz" or args.output.exists() or ledger.exists():
        parser.error("Expected a fresh .npz path with a corresponding .json ledger")
    payload = args.source.read_bytes()
    digest = sha256(payload).hexdigest()
    verified = json.loads(
        args.source.with_name(args.source.stem + "_verified.json").read_bytes()
    )
    if verified["source_sha256"] != digest:
        raise ValueError("Source differs from the independent pressure replay")
    source = json.loads(payload)
    sys.meta_path.insert(0, BlockTensorFlow())
    controller, attention_inputs = public_helpers()
    rules = shapes_and_kicks()
    rows, tensors, missing = [], [], []
    counts = Counter()
    for arm in ARMS:
        if [game["seed"] for game in source[arm]] != source["seeds"]:
            raise ValueError("Expected the matched source's original seed order")
        for game in source[arm]:
            for row, inputs in capture(game, arm, controller, attention_inputs, rules):
                counts[arm] += 1
                if inputs is None:
                    missing.append(row)
                else:
                    rows.append(row)
                    tensors.append(inputs)
    if "tensorflow" in sys.modules:
        raise RuntimeError("Unevaluated input sample loaded TensorFlow")
    with args.output.open("xb") as dest:
        np.savez_compressed(
            dest,
            **{
                name: np.concatenate(items, axis=0)
                for name, items in zip(FIELDS, zip(*tensors, strict=True), strict=True)
            },
        )
    with ledger.open("x") as dest:
        json.dump(
            dict(
                source_sha256=digest,
                tensor_sha256=sha256(args.output.read_bytes()).hexdigest(),
                checkpoint_hashes=source["checkpoints"],
                pressure=source["pressure"],
                horizons=HORIZONS,
                counts=counts,
                missing=missing,
                rows=rows,
            ),
            dest,
            separators=(",", ":"),
        )
        dest.write("\n")


if __name__ == "__main__":
    main()
