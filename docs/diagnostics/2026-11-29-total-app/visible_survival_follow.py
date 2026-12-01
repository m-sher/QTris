"""Check a proved zero-pressure rescue in the live controller from the original public prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from qtris.survival.game import MatchedEnv, PressureLaw, timed_choice
from qtris.survival.live_pc10 import open_live_pc10

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import landing, payable, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import lock_keys
from visible_survival_audit import real_replay


def restore(bot, game, events, rules):
    columns = 1 << np.arange(10)
    for event in events:
        obs = game.public()
        position = bot.collect(obs)
        assert position.features.known.all() and position.coverage_complete
        assert obs["pieces"].tolist() == event["pieces_before"]
        keys = lock_keys(event["keys"])
        active, hold, preview = obs["pieces"][:3]
        swap = keys[0] == 1
        piece = (hold or preview) if swap else active
        before = tuple(map(int, position.features.board @ columns))
        pose, _ = landing(before, piece, keys[swap:], rules)
        (candidate,) = (
            c for c in position.candidates if c.placement == pose and c.is_hold == swap
        )
        bot.commit(position, candidate)
        step = game.play(np.asarray(event["keys"], dtype=np.int64))
        assert step.observation["pieces"].tolist() == event["pieces_after"]
        assert ((game._board != 0) @ columns).tolist() == event["board"]
        combo = int(step.observation["b2b_combo_garbage"][1])
        assert [step.bank, combo, step.lines, step.attack, int(step.died)] == event[
            "effect"
        ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--follow-locks", type=int, default=6)
    args = p.parse_args()
    if args.follow_locks < 6:
        p.error("Replay requires at least six follow locks")
    data = args.trace.read_bytes()
    raw = json.loads(data)
    (src,) = (g for g in raw["episodes"] if g["own_death"])
    prefix = src["locks"] - 6
    cap = prefix + args.follow_locks
    rules = shapes_and_kicks()
    results = []
    for enabled in (False, True):
        with open_live_pc10(
            Path(raw["checkpoint"]),
            cap=cap,
            planner="closed2649",
            known_zero_garbage=enabled,
        ) as bot:
            library = bot.args.visible_survival_library
            assert (library is not None) == enabled
            assert (bot.visible_survival is not None) == enabled
            env = MatchedEnv(src["seed"], PressureLaw(0), cap)
            restore(bot.fallback, env, src["trajectory"][:prefix], rules)
            bot.reasons.extend(["archived"] * prefix)
            trace = [dict(e) for e in src["trajectory"][:prefix]]
            timings = []
            bank = src["trajectory"][prefix - 1]["effect"][0]
            breaks = 0
            for lock in range(prefix + 1, cap + 1):
                before = env.public()
                choice, keys, elapsed = timed_choice(bot, before)
                if keys is None:
                    raise ValueError(f"No timely action at {lock}: {elapsed}")
                step = env.play(keys)
                after = step.observation
                effect = [
                    step.bank,
                    int(after["b2b_combo_garbage"][1]),
                    step.lines,
                    step.attack,
                    int(step.died),
                ]
                trace.append(
                    dict(
                        keys=keys.tolist(),
                        board=((env._board != 0) @ (1 << np.arange(10))).tolist(),
                        effect=effect,
                        pieces_before=before["pieces"].tolist(),
                        pieces_after=after["pieces"].tolist(),
                        decision_reason=choice.reason,
                    )
                )
                breaks += int(bank >= 0 and step.bank < 0)
                bank = step.bank
                timings.append(elapsed)
                if step.died:
                    break
            died = bool(trace[-1]["effect"][-1])
            result = dict(
                seed=src["seed"],
                locks=len(trace),
                trajectory=trace,
                own_death=died,
                censored=False,
                realized_attack=sum(e["effect"][3] for e in trace),
                breaks=breaks,
                terminal_bank=bank,
                cashable_terminal_surge_potential=0 if died else payable(bank),
            )
            real_replay(result, len(trace), [], rules, core(), legal=False)
            queries = bot.report(trace).get("visible_survival_queries")
            if enabled:
                assert len(trace) >= prefix + 6 and not any(
                    e["effect"][4] for e in trace[prefix : prefix + 6]
                )
                assert all(
                    e["decision_reason"] == "visible_survival_rescue"
                    for e in trace[prefix : prefix + 6]
                )
                assert queries and (queries[0]["lock"], queries[0]["status"]) == (
                    prefix + 1,
                    2,
                )
            else:
                assert queries is None and "visible_survival_rescue" not in bot.reasons
            results.append(
                dict(
                    enabled=enabled,
                    locks=len(trace),
                    died=died,
                    generated=result["realized_attack"],
                    payable=result["cashable_terminal_surge_potential"],
                    breaks=breaks,
                    timings=timings,
                    certificates=queries,
                    library_sha256=sha256(library.read_bytes()).hexdigest()
                    if enabled
                    else None,
                    suffix=trace[prefix:],
                )
            )
    with args.output.open("x") as output:
        json.dump(
            dict(
                source_sha256=sha256(data).hexdigest(),
                prefix=prefix,
                cap=cap,
                runs=results,
            ),
            output,
        )


if __name__ == "__main__":
    main()
