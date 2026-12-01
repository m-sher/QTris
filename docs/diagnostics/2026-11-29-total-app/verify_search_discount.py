"""Replay the paired public games and compare credit on terminal seed pairs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "pc_patterns"))
from chain_audit import payable, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from paired_seed_bootstrap import bootstrap


def summarize(games):
    locks = sum(g["locks"] for g in games)
    generated = sum(g["realized_attack"] for g in games)
    bank = sum(g["cashable_terminal_surge_potential"] or 0 for g in games)
    censored = sum(g["censored"] for g in games)
    return dict(
        locks=locks,
        generated=generated,
        resolved_payable=bank,
        censored=censored,
        deaths=sum(g["own_death"] for g in games),
        breaks=sum(g["breaks"] for g in games),
        misses=sum(g["misses"] for g in games),
        combo_uplift=sum(g["combo_uplift"] for g in games),
        total_app=(generated + bank) / locks if locks and not censored else None,
        perfect_clears=sum(
            bool(event["effect"][2] and not any(event["board"]))
            for g in games
            for event in g["trajectory"]
        ),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    trial = json.loads(raw)
    rules, env = shapes_and_kicks(), core()
    out = dict(source_sha256=sha256(raw).hexdigest())
    arms = tuple(trial.get("arms", ("gamma_097", "gamma_100")))
    assert len(arms) == 2
    for arm in arms:
        games = trial[arm]
        assert [g["seed"] for g in games] == trial["seeds"]
        for game in games:
            assert verify_keys(game, env, rules) == game["locks"]
            censored = not game["own_death"] and game["locks"] < trial["cap"]
            assert censored == game["censored"]
            bank = (
                None
                if censored
                else 0
                if game["own_death"]
                else payable(game["terminal_bank"])
            )
            assert bank == game["cashable_terminal_surge_potential"]
        out[arm] = summarize(games)
    pairs = []
    for ref, candidate in zip(*(trial[arm] for arm in arms), strict=True):

        def credit(g):
            return g["realized_attack"] + g["cashable_terminal_surge_potential"]

        gain = (
            None
            if ref["censored"] or candidate["censored"]
            else credit(candidate) - credit(ref)
        )
        pairs.append(dict(seed=ref["seed"], gain=gain))
    deltas = [p["gain"] for p in pairs if p["gain"] is not None]
    out.update(
        pairs=pairs,
        resolved_pairs=len(deltas),
        delta_scheduled_app=sum(deltas) / (len(deltas) * trial["cap"])
        if deltas
        else None,
        paired_seed_95=bootstrap(deltas, len(deltas) * trial["cap"])
        if deltas
        else None,
    )
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
