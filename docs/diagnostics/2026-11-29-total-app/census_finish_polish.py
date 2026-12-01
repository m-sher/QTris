"""Census public finish polishing and replay unchanged keys after each handoff."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from verify_finish_polish import (
    BUDGET,
    D,
    ColumnPC,
    Controller,
    FallbackFinish,
    MatchedEnv,
    PressureLaw,
    RecordingSolver,
    archived_repair,
    core,
    installed_route,
    lock_keys,
    real_replay,
    restore,
    shapes_and_kicks,
    traced_choice,
)

SOURCE_SHA = "870111000bb32a4955fdde469464ecacc8545a65ee3cfb31f7fbbe66cff98b53"
ARMS = ("selected", "paired_fit")


def signature(route):
    return [(item[-2].board, item[-2].held, item[-1]) for item in route]


class ExactArchivedCommitment(FallbackFinish):
    def __init__(self, solver, incumbent):
        super().__init__(solver, polish=True)
        self.incumbent = incumbent
        self.entry_matches = None

    def _polish(self, position, lock, queue, deadline, match):
        if self.entry_matches is None:
            self.entry_matches = signature(self.route) == self.incumbent
        if self.entry_matches:
            return super()._polish(position, lock, queue, deadline, match)
        return None


def probe(game, entry, length, index, position, solver, remaining):
    recorder = RecordingSolver(solver)
    finish = FallbackFinish(recorder, polish=True)
    installed_route(finish, game, entry, index, length)
    if index == entry:
        finish = ExactArchivedCommitment(recorder, signature(finish.route))
    choice, keys, elapsed = traced_choice(finish, position, index, remaining)
    polishes = finish.events[-1].get("polishes", []) if finish.events else []
    late = elapsed > 1000 * BUDGET
    if not late and index != entry:
        assert choice is not None
    trial = dict(
        lock=index + 1,
        ms=elapsed,
        status=recorder.statuses,
        matched_entry=finish.entry_matches if index == entry else None,
        event_credit=finish.events[-1]["credit"] if finish.events else None,
        changes=list(polishes) if not late else [],
        late=late,
    )
    return trial, finish, choice, keys


def emit_path(start, end, finish, choice, keys, bot, env):
    decisions = []
    elapsed = []
    for index in range(start, end):
        position = bot.collect(env.public())
        if index != start:
            choice, keys, ms = traced_choice(finish, position, index, end - index)
            assert ms <= 1000 * BUDGET
            elapsed.append(ms)
        assert choice is not None and choice[1] == "public_pc_finish"
        candidate, _, _, effect = choice
        bot.commit(position, candidate)
        observed = env.play(keys)
        assert (observed.bank, observed.attack, observed.lines, observed.died) == (
            effect[0],
            effect[3],
            effect[2],
            False,
        )
        decisions.append(tuple(map(int, lock_keys(keys))))
    assert finish.events[-1]["completed"]
    return decisions, elapsed


def fixed_key_replay(game, replacements, rules, environment):
    trace = game["trajectory"]
    keys = [lock_keys(event["keys"]) for event in trace]
    start = min(r["start"] for r in replacements)
    changed_slots = set()
    for patch in replacements:
        a, b = patch["start"], patch["end"]
        assert not changed_slots.intersection(range(a, b))
        changed_slots.update(range(a, b))
        keys[a:b] = patch["keys"]
    replay = real_replay(game, start, keys[start:], rules, environment, legal=False)
    handoffs = {p["end"] for p in replacements}
    for i, actual in enumerate(replay, start):
        factual = trace[i]
        if i not in changed_slots or i + 1 in handoffs:
            assert actual["board"] == factual["board"]
            assert actual["hold"] == factual["pieces_after"][1]
        assert actual["effect"][-1] == factual["effect"][-1]
        assert not actual["break_bank"]
    generated = sum(x["effect"][3] for x in trace[:start]) + sum(
        x["effect"][3] for x in replay
    )
    bank = replay[-1]["effect"][0]
    assert not game["own_death"] and not game["censored"] and len(trace) == 512
    return replay, dict(
        start=start + 1,
        follow_locks=len(replay),
        generated=generated,
        generated_gain=generated - game["realized_attack"],
        payable=bank,
        bank_gain=bank - game["terminal_bank"],
        credit_gain=generated - game["realized_attack"] + bank - game["terminal_bank"],
    )


def scan_game(game, cap, solver, rules, environment):
    path = game["trajectory"]
    roots = {}
    attempts = []
    incomplete = []
    for attempt in game["book"]["fallback_finishes"]:
        if not attempt["completed"]:
            incomplete.append(attempt)
            continue
        entry = attempt["start"] - 1
        length = attempt["length"]
        end = entry + length
        assert attempt["played"] == length and 1 <= length <= 6
        assert not any(path[end - 1]["board"])
        assert all(
            event["decision_reason"] == "public_pc_finish" for event in path[entry:end]
        )
        assert all(i not in roots for i in range(entry, end - 1))
        row = dict(
            entry=entry + 1, length=length, baseline_credit=attempt["credit"], trials=[]
        )
        attempts.append(row)
        for i in range(entry, end - 1):
            roots[i] = row
    bot = Controller()
    env = MatchedEnv(game["seed"], PressureLaw(), cap)
    accepted = []
    for index, event in enumerate(path):
        if index in roots:
            row = roots[index]
            entry = row["entry"] - 1
            end = entry + row["length"]
            position = bot.collect(env.public())
            trial, finish, choice, keys = probe(
                game,
                entry,
                row["length"],
                index,
                position,
                solver,
                cap - index,
            )
            row["trials"].append(trial)
            if trial["changes"] and "replacement" not in row:
                decisions, spent = emit_path(
                    index, end, finish, choice, keys, bot.fork(), env.fork()
                )
                replacement = dict(start=index, end=end, keys=decisions)
                replay, tail = fixed_key_replay(game, [replacement], rules, environment)
                final = replay[end - index - 1]
                initial = path[index - 1]["effect"][0]
                old = path[index:end]
                after = replay[: end - index]
                generated = sum(x["effect"][3] for x in after)
                generated_gain = generated - sum(x["effect"][3] for x in old)
                bank_gain = final["effect"][0] - old[-1]["effect"][0]
                settled = finish.events[-1]
                assert generated_gain >= 0 and bank_gain >= 0
                assert final["effect"][1] >= old[-1]["effect"][1]
                assert final["effect"][0] >= initial
                assert (
                    generated_gain + bank_gain
                    == settled["credit"] - row["baseline_credit"]
                )
                assert settled["played"] == row["length"]
                row["replacement"] = dict(
                    keys=decisions,
                    start=index + 1,
                    end=end,
                    generated_gain=generated_gain,
                    bank_gain=bank_gain,
                    continued_ms=spent,
                    polishes=settled["polishes"],
                    terminal_combo=final["effect"][1],
                    terminal_hold=final["hold"],
                    tail=tail,
                )
                accepted.append(replacement)
        restore(bot, env, [event], rules)
    assert env._step_num == game["locks"]
    if accepted:
        _, stitched = fixed_key_replay(game, accepted, rules, environment)
    else:
        stitched = dict(
            generated=game["realized_attack"],
            payable=game["terminal_bank"],
            generated_gain=0,
            bank_gain=0,
            credit_gain=0,
            follow_locks=0,
        )
    return dict(
        seed=game["seed"],
        locks=game["locks"],
        attempts=attempts,
        incomplete=incomplete,
        stitched=stitched,
    )


def verified_inputs():
    path = D / "live_fork_survival_confirm512_16.json"
    source = path.read_bytes()
    data = json.loads(source)
    assert sha256(source).hexdigest() == SOURCE_SHA
    prior = json.loads(path.with_name(path.stem + "_verified.json").read_bytes())
    assert prior["source_sha256"] == SOURCE_SHA
    plan = json.loads(path.with_name(path.stem + "_plan.json").read_bytes())
    assert (
        plan["fingerprints"] == data["fingerprints"] and plan["seeds"] == data["seeds"]
    )
    assert len(set(data["seeds"])) == 16 and data["cap"] == 512
    real_checkpoints = {}
    for arm in ARMS:
        checkpoint = D.parents[2] / data["arms"][arm]
        fingerprint = {
            name: sha256((checkpoint / name).read_bytes()).hexdigest()
            for name in data["fingerprints"][arm]
        }
        assert fingerprint == data["fingerprints"][arm]
        assert [g["seed"] for g in data[arm]] == data["seeds"]
        real_checkpoints[arm] = fingerprint
    discovery = json.loads((D / "pc_patterns/polish_finishes01.json").read_bytes())
    discovery_seeds = {}
    for panel, receipt in discovery["panels"].items():
        raw = (D / (panel + ".json")).read_bytes()
        assert sha256(raw).hexdigest() == receipt["sha256"]
        seeds = json.loads(raw)["seeds"]
        assert not set(data["seeds"]) & set(seeds)
        discovery_seeds[panel] = seeds
    proof = json.loads((D / "public_finish_retile_closed2649_dev08.json").read_bytes())
    assert proof["repair_library_sha256"] == discovery["library_sha256"]
    return data, real_checkpoints, discovery_seeds, discovery["library_sha256"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output path")
    data, fingerprints, discovery_seeds, library_sha = verified_inputs()
    library = archived_repair(D.parents[2] / "build" / "pc10", library_sha)
    solver = ColumnPC(library)
    assert sha256(library.read_bytes()).hexdigest() == library_sha
    rules, environment = shapes_and_kicks(), core()
    receipt = dict(
        source_sha256=SOURCE_SHA,
        strict_library_sha256=library_sha,
        fingerprints=fingerprints,
        discovery_seeds=discovery_seeds,
        games=[],
    )
    partial = args.output.with_suffix(".partial")
    for arm in ARMS:
        for game in data[arm]:
            row = scan_game(game, data["cap"], solver, rules, environment)
            row["arm"] = arm
            receipt["games"].append(row)
            partial.write_text(json.dumps(receipt, separators=(",", ":")) + "\n")
            print(
                arm,
                game["seed"],
                len(row["attempts"]),
                row["stitched"]["credit_gain"],
                flush=True,
            )
    assert "tensorflow" not in sys.modules
    partial.rename(args.output)


if __name__ == "__main__":
    main()
