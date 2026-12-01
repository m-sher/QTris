"""Freeze the physically distinct margins mined from the timed trace repertoire."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from hybrid_recovery_forks import PIECES, State, action_effect, advance, natural
from hybrid_recovery_forks import revealed, seed_draws, shapes_and_kicks


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("consensus", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--panel", required=True)
    args = p.parse_args()
    census = json.loads(args.consensus.read_bytes())
    digest = sha256(args.source.read_bytes()).hexdigest()
    assert census["sources"][args.source.name] == digest
    source = json.loads(args.source.read_bytes())
    games = {g["seed"]: g for g in source["episodes"]}
    rules = shapes_and_kicks()
    roots = []
    for row in census["panels"][args.panel]:
        if not row["roots"]:
            continue
        site = row["roots"][0]
        seed, lock = site["seed"], site["lock"]
        raw = tuple(PIECES.index(p) for p in seed_draws(seed, source["cap"] + 9))
        state = State()
        for e in games[seed]["trajectory"][: lock - 1]:
            state, *_ = advance(state, e, raw, rules)
        assert (state.board, state.pieces(raw), state.bank, state.combo) == (
            tuple(site["before_board"]),
            site["pieces"],
            site["bank"],
            site["combo"],
        )
        public = dict(
            board=state.board,
            pieces=state.pieces(raw),
            bank=state.bank,
            combo=state.combo,
            pending=0,
            remainder=revealed(0, raw[: state.cursor + 6]),
        )
        actions = {}
        for role, k in (("actual", "chosen_keys"), ("alternative", "alternate_keys")):
            keys = list(site[k]) + [11] * (15 - len(site[k]))
            after, _, _, effect = action_effect(state, natural(keys), raw, rules)
            assert not effect[4] and after.bank >= state.bank
            actions[role] = dict(
                keys=list(keys) + [11] * (15 - len(keys)),
                board=after.board,
                hold=after.held,
                effect=effect,
                pieces_after_known=after.pieces(raw)[:-1],
            )
        roots.append(dict(seed=seed, lock=lock, public=public, actions=actions))
    with args.output.open("x") as stream:
        json.dump(
            dict(
                source_sha256=digest,
                consensus_sha256=sha256(args.consensus.read_bytes()).hexdigest(),
                arm="episodes",
                horizon=32,
                tails=8,
                roots=roots,
            ),
            stream,
            indent=2,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
