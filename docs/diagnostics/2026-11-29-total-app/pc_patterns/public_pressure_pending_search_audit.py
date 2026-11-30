"""Audit matched pressure games with public packet-length search enabled."""

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import sys

import numpy as np

from mcts_pc_options import digest, lock_keys
from paired_seed_bootstrap import bootstrap
from public_pressure_verify import (
    pc_attack,
    pc_profile,
    pressure_environment,
    replay,
    summarize,
)
from chain_audit import shapes_and_kicks
from retro_reentry import load_rollout


def read(path):
    return json.loads(path.read_bytes())


def physical(event):
    return event["board"], event["effect"], event["pieces_after"][1]


def verify_settings(old, new):
    varies = {"episodes", "control_episodes", "pressure"}
    assert {k: v for k, v in old.items() if k not in varies} == {
        k: v for k, v in new.items() if k not in varies
    }
    old_law, new_law = old["pressure"], new["pressure"]
    varies = {"search_pending_packets", "fallback_source_sha256"}
    assert {k: v for k, v in old_law.items() if k not in varies} == {
        k: v for k, v in new_law.items() if k not in varies
    }
    assert not old_law.get("search_pending_packets")
    assert new_law["search_pending_packets"] is True
    assert new_law["single_packet_limit"] == 4


def percentile(values):
    return np.percentile(values, (50, 95, 99, 100)).tolist() if values else None


def pending_search(game):
    waiting = deque()
    lengths, zero_times, admitted, reasons = [], [], [], Counter()
    bank = -1
    for lock, (event, sims, ms) in enumerate(
        zip(
            game["trajectory"],
            game["completed_simulations_by_decision"],
            game["timings"][: game["locks"]],
            strict=True,
        ),
        1,
    ):
        pressure = event["pressure"]
        assert sum(waiting) == pressure["pending_before"]
        lengths.append(tuple(waiting))
        next_bank, _, lines, attack, died = event["effect"]
        reason = event["decision_reason"]
        if reason == "anytime_mcts":
            assert sims > 0
        if sims:
            assert reason in {"anytime_mcts", "anytime_prior", "anytime_exact_fallback"}
        if waiting:
            reasons[reason] += 1
            if sims:
                assert 1 <= len(waiting) <= 32 and all(1 <= n <= 4 for n in waiting)
                admitted.append(
                    dict(
                        lock=lock,
                        packets=tuple(waiting),
                        simulations=sims,
                        reason=reason,
                        key_ms=ms,
                        keys=lock_keys(event["keys"]),
                        generated=attack,
                        lines=lines,
                        broke=bank >= 0 and next_bank < 0,
                        died=bool(died),
                    )
                )
        else:
            zero_times.append(ms)
        while waiting and attack >= waiting[0]:
            attack -= waiting.popleft()
        if waiting:
            waiting[0] -= attack
            if not lines:
                waiting.popleft()
        incoming = pressure["pending_after"] - sum(waiting)
        assert 0 <= incoming <= 4
        if incoming:
            waiting.append(incoming)
        bank = next_bank
    return lengths, zero_times, admitted, reasons


def first_change(old, new, lengths):
    zero_before_change = [[], []]
    for i, (a, b, packets) in enumerate(
        zip(old["trajectory"], new["trajectory"], lengths), 1
    ):
        assert a["pieces_before"] == b["pieces_before"]
        assert a["pressure"]["pending_before"] == b["pressure"]["pending_before"]
        times = [g["timings"][i - 1] for g in (old, new)]
        if physical(a) != physical(b):
            return dict(
                lock=i,
                packets=packets,
                before=a["pieces_before"],
                reasons=[e["decision_reason"] for e in (a, b)],
                keys=[lock_keys(e["keys"]) for e in (a, b)],
                simulations=[
                    g["completed_simulations_by_decision"][i - 1] for g in (old, new)
                ],
                key_ms=times,
            ), zero_before_change
        if not packets:
            for side, elapsed in zip(zero_before_change, times, strict=True):
                side.append(elapsed)
    return None, zero_before_change


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "packets", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--also", nargs=2, type=Path, metavar=("BASELINE", "PACKETS"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Expected a fresh verification output")
    old, new = map(read, (args.baseline, args.packets))
    verify_settings(old, new)
    result = dict(inputs={k: digest(getattr(args, k)) for k in ("baseline", "packets")})
    panel_sizes = [len(old["seeds"])]
    if args.also:
        other_old, other_new = map(read, args.also)
        verify_settings(other_old, other_new)
        panel_sizes.append(len(other_old["seeds"]))
        result["inputs"].update(
            other_baseline=digest(args.also[0]), other_packets=digest(args.also[1])
        )
        for a, b in ((old, other_old), (new, other_new)):
            varied = {"episodes", "control_episodes", "seeds", "pressure"}
            assert {k: v for k, v in a.items() if k not in varied} == {
                k: v for k, v in b.items() if k not in varied
            }
            assert all(
                b["pressure"][k] == a["pressure"][k] for k in ("law", "reference_id")
            )
            assert set(a["seeds"]).isdisjoint(b["seeds"])
            a["seeds"].extend(b["seeds"])
            a["episodes"].extend(b["episodes"])
    chance, cap, deadline = new["pressure"]["chance"], new["cap"], new["deadline_ms"]
    rules, env, engine = shapes_and_kicks(), pressure_environment(), load_rollout()
    reasons = (Counter(), Counter())
    games = old["episodes"], new["episodes"]
    rows = [[], []]
    no_pending, matched_zero = [[], []], [[], []]
    paired, deltas = [], []
    for seed, left, right in zip(old["seeds"], *games, strict=True):
        assert left["seed"] == right["seed"] == seed
        details = []
        for arm, game in enumerate((left, right)):
            row = replay(game, env, rules, engine, cap, chance, deadline)
            row.update(pc_attack(game["trajectory"]))
            packets, times, admitted, pending_reasons = pending_search(game)
            details.append((packets, admitted))
            no_pending[arm].extend(times)
            reasons[arm].update(pending_reasons)
            rows[arm].append(row)
        assert not details[0][1]
        changed, zero_time = first_change(left, right, details[0][0])
        for side, values in zip(matched_zero, zero_time, strict=True):
            side.extend(values)
        a, b = rows[0][-1], rows[1][-1]
        delta = (
            None
            if a["censored"] or b["censored"]
            else (b["generated"] + b["cashable"] - a["generated"] - a["cashable"])
        )
        deltas.append(delta)
        paired.append(
            dict(
                seed=seed,
                first_divergence=changed,
                gain=delta,
                baseline=a,
                packets=b,
                pending_search=details[1][1],
            )
        )
    for arm, label in enumerate(("baseline", "packets")):
        result[label] = dict(
            summary=summarize(rows[arm], games[arm], cap),
            pc_profile=pc_profile(rows[arm]),
            pending_reasons=reasons[arm],
            zero_pending_key_ms=percentile(no_pending[arm]),
            matched_zero_pending_prefix_locks=len(matched_zero[arm]),
            matched_zero_pending_prefix_key_ms=percentile(matched_zero[arm]),
        )
    panels, start = [], 0
    for count in panel_sizes:
        end = start + count
        panels.append(
            dict(
                baseline=summarize(rows[0][start:end], games[0][start:end], cap),
                packets=summarize(rows[1][start:end], games[1][start:end], cap),
                paired_seed_scheduled_app_95=bootstrap(deltas[start:end], cap * count),
            )
        )
        start = end
    result["panels"] = panels
    result["paired_seed_scheduled_app_95"] = bootstrap(deltas, cap * len(paired))
    result["pairs"] = paired
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print({k: v for k, v in result.items() if k != "pairs"}, flush=True)


if __name__ == "__main__":
    main()
