"""Check candidate support for the public high-stack hole filter on saved keys."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from qtris.survival.controller import Controller, _fallback_order
from qtris.survival.game import MatchedEnv, PressureLaw
from qtris.survival.high_stack_protection import MIN_HEIGHT, excluded_actions
from visible_survival_follow import core, landing, lock_keys, real_replay
from visible_survival_follow import shapes_and_kicks
from visible_survival_audit import height, holes


COLUMNS = 1 << np.arange(10, dtype=np.uint16)


def qualifying_roots(trajectory):
    return [
        i
        for i in range(1, len(trajectory))
        if height(trajectory[i - 1]["board"]) >= MIN_HEIGHT
        and trajectory[i - 1]["effect"][0] >= 4
    ]


def selected_candidate(position, event, board, rules):
    keys = lock_keys(event["keys"])
    active, hold, preview = position.observation.pieces[:3]
    swap = keys[0] == 1
    played = (hold or preview) if swap else active
    pose, _ = landing(board, played, keys[swap:], rules)
    (candidate,) = (
        c for c in position.candidates if c.is_hold == swap and c.placement == pose
    )
    return candidate


def audit(game, rules):
    saved = game["trajectory"]
    qualified = set(qualifying_roots(saved))
    if not qualified:
        return []
    bot = Controller(max_holes=50)
    env = MatchedEnv(game["seed"], PressureLaw(), len(saved))
    replay_env = core()
    records = []
    before = [0] * 40
    for i, event in enumerate(saved):
        public = env.public()
        position = bot.collect(public)
        assert position.coverage_complete and position.features.known.all()
        assert position.observation.pieces == tuple(event["pieces_before"])
        assert (position.features.board @ COLUMNS).tolist() == before
        candidate = selected_candidate(position, event, before, rules)
        if i in qualified:
            start = perf_counter()
            excluded = excluded_actions(position, bot._holes.count_holes, start + 0.003)
            elapsed = (perf_counter() - start) * 1000
            before_holes = holes(before)
            after_holes = holes(tuple(event["board"]))
            peak = height(event["board"])
            row = dict(
                lock=i + 1,
                remaining_peak=height(before),
                remaining_holes=before_holes,
                chosen_keys=candidate.keys,
                chosen_height=peak,
                chosen_holes=after_holes,
                chosen_effect=event["effect"],
                chosen_excluded=candidate.keys in excluded,
                choices=len(position.candidates),
                excluded=excluded,
                ms=elapsed,
            )
            if row["chosen_excluded"]:
                alternatives = []
                for c in position.candidates:
                    if (
                        c.possibly_dies
                        or not c.is_keep
                        or c.keys in excluded
                        or c.attack_bounds[0] < candidate.attack_bounds[0]
                        or c.b2b_bounds[0] < candidate.b2b_bounds[0]
                    ):
                        continue
                    board = (c.after.board @ COLUMNS).tolist()
                    if height(board) <= peak and holes(board) <= before_holes:
                        alternatives.append(c)
                substitute = min(alternatives, key=_fallback_order)
                (checked,) = real_replay(game, i, [substitute.keys], rules, replay_env)
                assert (
                    checked["effect"][0] == substitute.b2b_bounds[0]
                    and checked["effect"][3] == substitute.attack_bounds[0]
                    and checked["board"] == (substitute.after.board @ COLUMNS).tolist()
                    and checked["hold"] == substitute.after.pieces[1]
                    and not checked["break_bank"]
                )
                row.update(
                    substitutes=len(alternatives),
                    replacement=dict(
                        keys=substitute.keys,
                        height=checked["height"],
                        holes=checked["holes"],
                        effect=checked["effect"],
                        hold=checked["hold"],
                    ),
                )
            records.append(row)
        bot.commit(position, candidate)
        actual = env.play(np.asarray(event["keys"], dtype=np.int64))
        before = ((env._board != 0) @ COLUMNS).tolist()
        assert before == event["board"]
        assert actual.observation["pieces"].tolist() == event["pieces_after"]
        assert [
            actual.bank,
            int(actual.observation["b2b_combo_garbage"][1]),
            actual.lines,
            actual.attack,
            int(actual.died),
        ] == event["effect"]
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    rules = shapes_and_kicks()
    panels = []
    for path in args.reports:
        source = path.read_bytes()
        data = json.loads(source)
        assert not data.get("pressure")
        names = ("puct_15", "puct_30") if "puct_15" in data else ("episodes",)
        for name in names:
            records = []
            for game in data[name]:
                roots = audit(game, rules)
                if roots:
                    records.append(dict(seed=game["seed"], roots=roots))
            panels.append(
                dict(
                    source=path.name,
                    source_sha256=sha256(source).hexdigest(),
                    name=name,
                    games=len(data[name]),
                    roots=records,
                )
            )
            print(path.name, name, sum(len(r["roots"]) for r in records), flush=True)
    with args.out.open("x") as out:
        json.dump(dict(panels=panels), out, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
