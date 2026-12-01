"""Replay the optional same-handoff improvement on archived public finish roots."""

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


class EnvironmentMetadata:
    def reset(self):
        return self._reset()

    def step(self, keys):
        return self._step(keys)


def time_step(last=False, **fields):
    return SimpleNamespace(is_last=lambda: last, **fields)


with patch.dict(
    sys.modules,
    {
        "tensorflow": SimpleNamespace(cast=np.asarray, int64=np.int64),
        "tf_agents.environments": SimpleNamespace(
            py_environment=SimpleNamespace(PyEnvironment=EnvironmentMetadata)
        ),
        "tf_agents.specs": SimpleNamespace(
            array_spec=SimpleNamespace(
                ArraySpec=SimpleNamespace, BoundedArraySpec=SimpleNamespace
            )
        ),
        "tf_agents.trajectories": SimpleNamespace(
            time_step=SimpleNamespace(
                TimeStep=object,
                restart=time_step,
                transition=time_step,
                termination=lambda **fields: time_step(last=True, **fields),
            )
        ),
    },
):
    from public_mcts_closed_book import ClosedBookMCTS, board_word, exact_action
    from qtris.survival.controller import Controller
    from qtris.survival.game import MatchedEnv, PressureLaw, serialize
    from qtris.survival.live_pc10 import archived_repair, open_live_pc10
    from visible_survival_follow import core, real_replay, restore, shapes_and_kicks

    from column_pc_repair import ColumnPC, RepairStep
    from fallback_finish import FallbackFinish, _finish_route
    from mcts_pc_options import lock_keys

D = Path(__file__).resolve().parent
BUDGET = 0.008


class RecordingSolver:
    def __init__(self, solver, transform=None):
        self.solver = solver
        self.transform = transform
        self.statuses = []

    def solve(self, *args, **kwargs):
        result = self.solver.solve(*args, **kwargs)
        if self.transform:
            result = self.transform(result)
        self.statuses.append(result.status)
        return result


def installed_route(finish, game, entry, start, length):
    trajectory = game["trajectory"]
    event = trajectory[start]
    active, held, *preview = event["pieces_before"]
    queue = (active, *preview)
    previous = trajectory[start - 1]
    board = tuple(previous["board"])
    before = board[next(i for i, row in enumerate(board) if row) :]
    bank, combo = previous["effect"][:2]
    end = entry + length
    steps = [
        RepairStep(
            lock_keys(row["keys"]),
            tuple(row["board"]),
            row["pieces_after"][1],
            *row["effect"][:4],
        )
        for row in trajectory[start:end]
    ]
    finish.route.extend(_finish_route(steps, before, queue, held, bank, combo))
    segment = trajectory[entry:end]
    assert not any(steps[-1].board)
    credit = sum(row["effect"][3] for row in segment) + (
        steps[-1].bank - trajectory[entry - 1]["effect"][0]
    )
    finish.events.append(
        dict(
            start=entry + 1,
            length=length,
            credit=credit,
            played=start - entry,
            completed=False,
        )
    )
    return credit


def prepared(game, index, cap, rules):
    env = MatchedEnv(game["seed"], PressureLaw(), cap)
    bot = Controller()
    restore(bot, env, game["trajectory"][:index], rules)
    return bot, env


def compare(choice):
    if choice is None:
        return None
    candidate, reason, action, effect = choice
    return candidate.keys, reason, action, effect


def traced_choice(
    finish, position, index, remaining, match=exact_action, budget=BUDGET
):
    began = perf_counter()
    choice = finish.choose(
        position, index + 1, remaining, began + budget, match, board_word
    )
    keys = serialize(choice[0].keys) if choice else None
    return choice, keys, (perf_counter() - began) * 1000


def verify_follow(game, start, entry, total, finish, bot, env, rules, core_type):
    route = []
    timings = []
    checks = []
    for index in range(start, entry + total):
        position = bot.collect(env.public())
        choice, keys, spent = traced_choice(
            finish, position, index, entry + total - index
        )
        assert choice is not None and spent < 100
        chosen, reason, action, effect = choice
        assert reason == "public_pc_finish"
        bot.commit(position, chosen)
        observed = env.play(keys)
        assert (observed.bank, observed.lines, observed.attack, observed.died) == (
            effect[0],
            effect[2],
            effect[3],
            bool(effect[-1]),
        )
        route.append(chosen.keys)
        checks.append((list(action.board), effect, action.held))
        timings.append(spent)
    replay = real_replay(game, start, route, rules, core_type)
    for real, (word, effect, held) in zip(replay, checks, strict=True):
        assert real["board"] == [0] * (40 - len(word)) + word
        assert (
            real["effect"] == effect and real["hold"] == held and not real["break_bank"]
        )
    return replay, timings, route


def load_legacy(path):
    spec = spec_from_file_location("prior_fallback_finish", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FallbackFinish


def check_root(game, cap, case, solver, rules, core_type, legacy_cls):
    start = case["lock"] - 1
    entry = case["entry"] - 1
    length = start - entry + case["length"]
    bot, env = prepared(game, start, cap, rules)
    results = {}
    choices = {}
    for name, cls, opt in (
        ("prior", legacy_cls, {}),
        ("default", FallbackFinish, {}),
        ("polish", FallbackFinish, dict(polish=True)),
    ):
        recording = RecordingSolver(solver)
        finish = cls(recording, **opt)
        original_credit = installed_route(finish, game, entry, start, length)
        after, timings, keys = verify_follow(
            game, start, entry, length, finish, bot.fork(), env.fork(), rules, core_type
        )
        last = after[-1]
        handoff = (
            last["board"],
            last["hold"],
            last["effect"][0],
            last["effect"][1],
            sum(state["effect"][3] for state in after),
        )
        results[name] = dict(
            event=finish.events[0],
            established_credit=original_credit,
            generated=handoff[-1],
            bank=handoff[2],
            combo=handoff[3],
            hold=handoff[1],
            keys=keys,
            latencies_ms=timings,
            calls=recording.statuses,
        )
        choices[name] = handoff
    assert results["default"]["event"] == results["prior"]["event"]
    assert results["default"]["keys"] == results["prior"]["keys"]
    assert choices["default"] == choices["prior"] and not results["default"]["calls"]
    prior, improved = choices["default"], choices["polish"]
    assert prior[:2] == improved[:2] and all(
        a <= b for a, b in zip(prior[2:], improved[2:])
    )
    gain = improved[2] - prior[2] + improved[4] - prior[4]
    assert results["polish"]["event"]["credit"] == original_credit + gain
    earned = results["polish"]["event"].get("polishes", [])
    assert sum(event["generated_gain"] + event["bank_gain"] for event in earned) == gain

    if start == entry:
        position = bot.collect(env.public())
        fresh = {}
        for name, cls, opt in (
            ("prior", legacy_cls, {}),
            ("default", FallbackFinish, {}),
            ("polish", FallbackFinish, dict(polish=True)),
        ):
            record = RecordingSolver(solver)
            finish = cls(record, **opt)
            choice, _, spent = traced_choice(finish, position, start, cap - start)
            fresh[name] = dict(
                spent_ms=spent,
                reason=choice[1] if choice else None,
                events=finish.events,
                calls=record.statuses,
                keys=choice[0].keys if choice else None,
            )
        assert fresh["prior"]["keys"] == fresh["default"]["keys"]
        assert fresh["prior"]["events"] == fresh["default"]["events"]
        results["fresh"] = fresh
    return dict(seed=game["seed"], lock=start + 1, gain=gain, results=results)


def rejection_checks(game, cap, case, solver, rules):
    start = case["lock"] - 1
    entry = case["entry"] - 1
    length = start - entry + case["length"]
    bot, env = prepared(game, start, cap, rules)
    position = bot.collect(env.public())
    original = FallbackFinish(solver)
    installed_route(original, game, entry, start, length)
    expected = traced_choice(original, position, start, case["length"])[0]
    assert expected
    checked = {}
    for mode in ("too_late", "timeout", "invalid_plan", "early_empty", "wrong_key"):

        def early_empty(result):
            first, second, *rest = result.plan.steps
            steps = (first, replace(second, board=(0,) * 40), *rest)
            return replace(result, plan=replace(result.plan, steps=steps))

        transform = {
            "timeout": lambda result: replace(result, status="deadline"),
            "invalid_plan": lambda result: replace(
                result, plan=replace(result.plan, steps=())
            ),
            "early_empty": early_empty,
        }.get(mode)
        recording = RecordingSolver(solver, transform)
        candidate = FallbackFinish(recording, polish=True)
        installed_route(candidate, game, entry, start, length)
        matches = []

        def match(pos, action, effect):
            result = exact_action(pos, action, effect)
            matches.append(result)
            if mode == "wrong_key" and len(matches) == 2:
                chosen, ledger = result
                wrong = (10,) if chosen.keys != (10,) else (2, 10)
                return replace(chosen, keys=wrong), ledger
            return result

        actual, _, spent = traced_choice(
            candidate,
            position,
            start,
            case["length"],
            match,
            budget=0.0009 if mode == "too_late" else BUDGET,
        )
        assert compare(actual) == compare(expected)
        assert candidate.route == original.route and candidate.events == original.events
        assert len(matches) == (2 if mode == "wrong_key" else 1)
        assert len(recording.statuses) == int(mode != "too_late")
        checked[mode] = dict(calls=recording.statuses, ms=spent, retained=True)
    return checked


def native_deadline(source, solver, rules):
    for game in source["selected"]:
        for attempt in game["book"]["fallback_finishes"]:
            if not attempt["completed"] or attempt["length"] < 2:
                continue
            index = attempt["start"] - 1
            before = game["trajectory"][index - 1]
            bank, combo = before["effect"][:2]
            active, held, *preview = game["trajectory"][index]["pieces_before"]
            result = solver.solve(
                before["board"],
                (active, *preview),
                held,
                bank,
                combo,
                locks=attempt["length"],
                min_credit=attempt["credit"] + 1,
                deadline=perf_counter() + 0.007,
            )
            if result.status != "deadline":
                continue
            bot, env = prepared(game, index, source["cap"], rules)
            position = bot.collect(env.public())
            recording = RecordingSolver(solver)
            incumbent = FallbackFinish(solver)
            challenged = FallbackFinish(recording, polish=True)
            for arm in (incumbent, challenged):
                installed_route(arm, game, index, index, attempt["length"])
            expected = traced_choice(incumbent, position, index, attempt["length"])[0]
            actual, _, spent = traced_choice(
                challenged, position, index, attempt["length"]
            )
            assert recording.statuses == ["deadline"]
            assert expected and compare(expected) == compare(actual)
            assert (
                challenged.route == incumbent.route
                and challenged.events == incumbent.events
            )
            return dict(
                seed=game["seed"],
                lock=index + 1,
                ms=spent,
                calls=recording.statuses,
                retained=True,
            )
    raise AssertionError("Archive contains no exercised native deadline")


def check_wiring(solver):
    assert signature(open_live_pc10).parameters["polish_finish"].default is False
    for options in ({}, {"polish_finish": True}):
        args = SimpleNamespace(fallback_finish=True, **options)
        player = ClosedBookMCTS(Controller(), None, None, args, repair=solver)
        player.reset()
        try:
            assert player.finish.polish == bool(options)
        finally:
            player.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    proof = (D / "pc_patterns/polish_finishes01.json").read_bytes()
    notes = json.loads(proof)
    digest = notes["library_sha256"]
    library = archived_repair(D.parents[2] / "build" / "pc10", digest)
    assert sha256(library.read_bytes()).hexdigest() == digest
    rules, game_core = shapes_and_kicks(), core()
    solver, legacy = ColumnPC(library), load_legacy(a.previous)
    check_wiring(solver)
    changes = []
    fallback = None
    for name, panel in notes["panels"].items():
        data = (D / (name + ".json")).read_bytes()
        assert sha256(data).hexdigest() == panel["sha256"]
        source = json.loads(data)
        for case in panel["changes"]:
            game = next(g for g in source["selected"] if g["seed"] == case["seed"])
            changed = check_root(
                game, source["cap"], case, solver, rules, game_core, legacy
            )
            changes.append(dict(panel=name, **changed))
            if fallback is None and changed["gain"] > 0:
                fallback = rejection_checks(game, source["cap"], case, solver, rules)
            print(case["seed"], case["lock"], changed["gain"], flush=True)
    assert fallback is not None
    source = json.loads((D / "live_fork_weighted_fresh512_08.json").read_bytes())
    fallback["native_deadline"] = native_deadline(source, solver, rules)
    assert "tensorflow" not in sys.modules
    a.output.write_text(
        json.dumps(
            dict(
                library_sha256=digest,
                prototype_sha256=sha256(proof).hexdigest(),
                previous_sha256=sha256(a.previous.read_bytes()).hexdigest(),
                changes=changes,
                fallback=fallback,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
