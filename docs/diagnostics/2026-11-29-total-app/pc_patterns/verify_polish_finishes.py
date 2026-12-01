"""Replay local finish replacements and stitch them through the archived games."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import lock_keys
from replayed_finish import D, PANELS

sys.path.insert(0, str(D))
from hybrid_recovery_forks import State, action_effect, advance


def digest(contents):
    return sha256(contents).hexdigest()


def archived_states(game, raw, rules):
    states = [State()]
    for event in game["trajectory"]:
        states.append(advance(states[-1], event, raw, rules)[0])
    return states


def local_changes(game, changes, states, raw, rules, include_book):
    trace = game["trajectory"]
    patched = {}
    for proposal in sorted(changes, key=lambda p: p["lock"]):
        first = proposal["lock"] - 1
        entry = proposal["entry"] - 1
        size = proposal["length"]
        stop = first + size
        source = proposal.get("source", "finisher")
        if source == "finisher":
            receipts = [
                r
                for r in game["book"]["fallback_finishes"]
                if r["start"] == proposal["entry"]
                and r["start"] + r["length"] - 1 == stop
                and r["completed"]
            ]
            reasons = {"public_pc_finish"}
        elif source == "book" and include_book:
            receipts = [
                r
                for r in game["book"]["attempts"]
                if r["start_lock"] + 4 == proposal["entry"]
                and r["start_lock"] + 9 == stop
                and r["mature"]
                and r["completed"]
                and r["locks"] == 10
            ]
            reasons = {"pc_book_warm", "pc_repair"}
        else:
            raise ValueError("Unrecognized finish source")
        if (
            len(receipts) != 1
            or not 0 < entry <= first < stop <= len(trace)
            or size != len(proposal["keys"])
            or not 2 <= size <= 6
            or any(e["decision_reason"] not in reasons for e in trace[entry:stop])
        ):
            raise ValueError("Proposed route does not replace the recorded handoff")

        here = states[first]
        if here.bank < 4 or not here.held:
            raise ValueError("Expected a mature start with an occupied hold")
        extra = 0
        for i, packed in enumerate(proposal["keys"], first):
            keys = lock_keys(packed)
            if i in patched or not keys or len(keys) > 15:
                raise ValueError("Overlapping or unserializable replacement")
            patched[i] = keys
            after, _, _, effect = action_effect(here, keys, raw, rules)
            if effect[-1] or after.bank < here.bank:
                raise ValueError("Replacement dies or spends the mature chain")
            extra += effect[3] - trace[i]["effect"][3]
            here = after
        then = states[stop]
        bank_gain = here.bank - then.bank
        if (
            any(then.board)
            or here.board != then.board
            or (here.held, here.cursor) != (then.held, then.cursor)
            or here.combo < then.combo
            or (extra, bank_gain) != (proposal["generated_gain"], proposal["bank_gain"])
            or min(extra, bank_gain) < 0
            or extra + bank_gain == 0
        ):
            raise ValueError("Independent first-phase score or handoff disagrees")
    return patched


def stitch(game, raw, patched, rules):
    state = State()
    trace = []
    breaks = []
    last_original = -1
    for i, old in enumerate(game["trajectory"]):
        keys = patched.get(i, lock_keys(old["keys"]))
        after, _, _, effect = action_effect(state, keys, raw, rules)
        if i not in patched and (
            list(after.board) != old["board"]
            or after.pieces(raw) != old["pieces_after"]
            or after.combo < old["effect"][1]
        ):
            raise ValueError("Stitch changed a later archived board, hold or queue")
        if (state.bank >= 0 > after.bank) != (last_original >= 0 > old["effect"][0]):
            raise ValueError("Stitch changes the recorded B2B break schedule")
        if bool(effect[-1]) != bool(old["effect"][-1]):
            raise ValueError("Stitch changes the recorded survival outcome")
        if state.bank >= 0 > after.bank:
            breaks.append(i + 1)
        trace.append(
            dict(
                keys=[*keys, *[11] * (15 - len(keys))],
                board=list(after.board),
                effect=effect,
                pieces_before=state.pieces(raw),
                pieces_after=after.pieces(raw),
            )
        )
        state, last_original = after, old["effect"][0]
    cashable = (
        None if game["censored"] else 0 if game["own_death"] else payable(state.bank)
    )
    return {
        **game,
        "trajectory": trace,
        "realized_attack": sum(row["effect"][3] for row in trace),
        "terminal_bank": state.bank,
        "cashable_terminal_surge_potential": cashable,
        "breaks": len(breaks),
    }


def totals(games):
    return dict(
        games=len(games),
        locks=sum(g["locks"] for g in games),
        generated=sum(g["realized_attack"] for g in games),
        payable=sum(g["cashable_terminal_surge_potential"] or 0 for g in games),
        deaths=sum(g["own_death"] for g in games),
        censored=sum(g["censored"] for g in games),
        breaks=sum(g["breaks"] for g in games),
        forfeited=sum(payable(g["terminal_bank"]) for g in games if g["own_death"]),
    )


def verify(receipt, include_book, environment, rules):
    original_games, stitched_games = [], []
    changes_by_game = []
    counts = Counter()
    for name in PANELS:
        payload = (D / (name + ".json")).read_bytes()
        panel = json.loads(payload)
        recorded = receipt["panels"][name]
        if (
            digest(payload) != recorded["sha256"]
            or digest(payload)
            != json.loads((D / (name + "_verified.json")).read_bytes())["source_sha256"]
        ):
            raise ValueError("Source differs from the archived independent replay")
        edits = defaultdict(list)
        for row in recorded["changes"]:
            edits[row["seed"]].append(row)
        counts.update(recorded["counts"])
        for game in panel["selected"]:
            seed = game["seed"]
            raw = tuple(map(PIECES.index, seed_draws(seed, panel["cap"] + 9)))
            states = archived_states(game, raw, rules)
            patched = local_changes(
                game, edits.pop(seed, []), states, raw, rules, include_book
            )
            revised = stitch(game, raw, patched, rules)
            assert verify_keys(game, environment, rules) == game["locks"]
            assert verify_keys(revised, environment, rules) == revised["locks"]
            original_games.append(game)
            stitched_games.append(revised)
            if patched or game["own_death"]:
                changes_by_game.append(
                    dict(
                        seed=seed,
                        source=name,
                        locked=len(patched),
                        changed_keys=sum(
                            keys != lock_keys(game["trajectory"][i]["keys"])
                            for i, keys in patched.items()
                        ),
                        before=totals([game]),
                        after=totals([revised]),
                    )
                )
        if edits:
            raise ValueError("Edits refer to a seed absent from the named archive")
    assert "tensorflow" not in sys.modules
    return dict(
        counts=counts,
        observed=totals(original_games),
        stitched=totals(stitched_games),
        audit_games=changes_by_game,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("finisher_receipt", "book_receipt", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = {}
    environment, rules = core(), shapes_and_kicks()
    for name, path in (
        ("finisher", args.finisher_receipt),
        ("book_and_finisher", args.book_receipt),
    ):
        contents = path.read_bytes()
        source = json.loads(contents)
        include_book = name == "book_and_finisher"
        if bool(source.get("include_book")) != include_book:
            raise ValueError("Unexpected receipt scope")
        result[name] = dict(
            source_sha256=digest(contents),
            **verify(source, include_book, environment, rules),
        )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
