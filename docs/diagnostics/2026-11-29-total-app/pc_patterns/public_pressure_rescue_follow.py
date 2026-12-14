"""Continue the revised public rescue from factual pressure death states."""

import argparse
from collections import deque
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from chain_audit import FULL, landing, payable, score, shapes_and_kicks
from column_pc_repair import ColumnPC
from mcts_pc_options import lock_keys
from public_pressure_verify import COLS, holes, move_board, occupies_spawn_or_height
from public_pressure_verify import pending_change, pressure_events
from retro_boundary_retile import digest, graph
from retro_transforms import load_transforms
from retro_utility import NativeUtility, load_utility
from retro_warm import PackedBook, load_library

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from public_mcts_closed_book import ClosedBookMCTS, OpeningTable
from qtris.survival import controller
from qtris.survival.game import MatchedEnv, PressureLaw, timed_choice
from qtris.survival.geometry_residual import checkpoint_hashes
from qtris.survival.public_mcts import PublicMCTSController, anytime_from_fixed
from qtris.survival.public_mcts import freeze_warm_heap
from qtris.training.attack_risk import resolve_checkpoint


TAIL = 32


def restore(bot, game, path, rules):
    for event in path:
        obs = game.public()
        position = bot.collect(obs)
        keys = lock_keys(event["keys"])
        choices = [c for c in position.candidates if c.keys == keys]
        if not choices:
            active, hold, preview, *_ = obs["pieces"]
            placed = (hold or preview) if keys[0] == 1 else active
            board = list(map(int, (game._board != 0) @ COLS))
            move, _ = landing(board, int(placed), keys[int(keys[0] == 1) :], rules)
            choices = [
                c
                for c in position.candidates
                if c.placement == move and c.is_hold == (keys[0] == 1)
            ]
        assert len(choices) == 1, (game._step_num + 1, keys, len(choices))
        bot.commit(position, choices[0])
        result = game.play(np.asarray(event["keys"], dtype=np.int64))
        assert not result.died
        assert not np.any(result.observation["pieces"] != event["pieces_after"])
        assert ((game._board != 0) @ COLS).tolist() == event["board"]
        combo = int(result.observation["b2b_combo_garbage"][1])
        assert event["effect"] == [result.bank, combo, result.lines, result.attack, 0]
        assert obs["pieces"].tolist() == event["pieces_before"]


def step(player, game, arrivals, rules):
    obs = game.public()
    decision, keys, elapsed = timed_choice(player, obs)
    if keys is None:
        return None, elapsed, "deadline" if elapsed > 100 else "no_keys"
    lock = game._step_num + 1
    board = list(map(int, (game._board != 0) @ COLS))
    active, hold, preview, *_ = map(int, obs["pieces"])
    bank, combo, pending = map(int, obs["b2b_combo_garbage"])
    plain_keys = lock_keys(keys.tolist())
    placed = (hold or preview) if plain_keys[0] == 1 else active
    locked, lines, spin, _ = move_board(board, active, placed, plain_keys, rules)
    after, _, _ = score(lines, spin, bool(lines and not any(locked)), bank, combo)
    new_bank, new_combo, attack = after
    arrived, hole = arrivals[lock - 1]
    queue = deque((int(rows), int(col)) for rows, col, _ in game._garbage_queue)
    before, cancel, pushed, col, remaining = pending_change(
        queue, attack, lines, arrived, hole
    )
    assert before == pending
    projected = locked[pushed:] + [FULL ^ (1 << col)] * pushed
    top_before = occupies_spawn_or_height(locked)
    top_after = occupies_spawn_or_height(projected)
    enclosed = holes(projected)
    dies = top_before or top_after or enclosed > 50
    played = game.play(keys)
    assert [new_bank, new_combo, remaining] == played.observation[
        "b2b_combo_garbage"
    ].tolist()
    assert (played.attack, played.lines, played.died) == (attack, lines, dies)
    assert ((game._board != 0) @ COLS).tolist() == projected
    receipt = dict(
        lock=lock,
        keys=plain_keys,
        reason=decision.reason,
        serialized_ms=elapsed,
        board=projected,
        pieces_before=obs["pieces"].tolist(),
        pieces_after=played.observation["pieces"].tolist(),
        effect=[new_bank, new_combo, lines, attack, int(dies)],
        incoming=arrived,
        hole=hole if arrived else None,
        pending=before,
        pushed=pushed,
        cancelled=cancel,
        broke=played.broke,
        surge=played.surge,
        death=dict(top_before=top_before, top_after=top_after, holes=enclosed)
        if dies
        else None,
    )
    return receipt, elapsed, "death" if dies else None


def run(player, seed_row, fatal, law, actual, rules):
    seed, cap = seed_row["seed"], actual["cap"]
    game = MatchedEnv(seed, law, cap)
    arrivals = list(pressure_events(seed, cap, law.chance))
    path = seed_row["trajectory"]
    player.reset()
    restore(player.fallback, game, path[:-1], rules)
    player.reasons = [r["decision_reason"] for r in path[:-1]]
    pos = player.fallback.collect(game.public())
    chosen, reason = player.fallback.select_fallback(pos)
    stable = dict(
        reason=reason,
        fully_known=bool(pos.features.known.all()),
        coverage_complete=pos.coverage_complete,
        pending_packets=pos.pending_packets,
        safe_keeps=sum(c.is_keep and not c.possibly_dies for c in pos.candidates),
        uncertain_keeps=sum(
            c.is_keep and c.possibly_dies and not c.certainly_dies
            for c in pos.candidates
        ),
        safe_breaks=sum(c.breaks and not c.possibly_dies for c in pos.candidates),
        keys=chosen.keys if chosen else None,
    )
    assert fatal["lock"] == game._step_num + 1 and reason == "immediate_rescue"
    assert pos.pending_packets and pos.pending_packets[0] == fatal["final_push"]
    assert stable["safe_breaks"] and not (
        stable["safe_keeps"] or stable["uncertain_keeps"]
    )
    before_bank = game._scorer._b2b
    horizon = min(cap, fatal["lock"] + TAIL)
    records, timings = [], []
    stop = None
    while game._step_num < horizon and not stop:
        row, elapsed, stop = step(player, game, arrivals, rules)
        timings.append(elapsed)
        if row is not None:
            records.append(row)
    first = records[0] if records else None
    if first and first["reason"] == "immediate_rescue":
        assert tuple(first["keys"]) == tuple(stable["keys"]) and not first["death"]
        assert first["broke"] and first["effect"][2] > 0 and not first["pushed"]
    final_bank = int(game._scorer._b2b)
    return dict(
        seed=seed,
        original_fatal_lock=fatal["lock"],
        previous_fatal=fatal,
        original_keys=lock_keys(path[-1]["keys"]),
        stable_gate=stable,
        last_lock=game._step_num,
        locks_gained=game._step_num - fatal["lock"],
        follow_horizon=horizon - fatal["lock"],
        stop=stop or ("original_cap" if horizon == cap else "32_lock_cap"),
        initial_bank=before_bank,
        final_bank=final_bank,
        generated=sum(r["effect"][3] for r in records),
        cashable=0
        if stop == "death"
        else payable(final_bank)
        if game._step_num == cap and not stop
        else None,
        breaks=sum(r["broke"] for r in records),
        surge=sum(r["surge"] for r in records),
        incoming=sum(r["incoming"] for r in records),
        cancelled=sum(r["cancelled"] for r in records),
        pushed=sum(r["pushed"] for r in records),
        timing_ms=max(timings),
        turns=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "actual",
        "verified",
        "checkpoint",
        "book",
        "closure",
        "overlay",
        "opening",
        "library",
        "repair",
        "salvage",
        "output",
    ):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Expected a fresh output")
    raw = json.loads(args.actual.read_bytes())
    audit = json.loads(args.verified.read_bytes())
    assert audit["pressure_sha256"] == digest(args.actual)
    for name, setting in (
        ("book", "book"),
        ("closure", "overlay"),
        ("overlay", "boundary_overlay"),
        ("opening", "opening_table"),
        ("library", "library"),
        ("repair", "repair_library"),
        ("salvage", "salvage_library"),
    ):
        assert digest(getattr(args, name)) == raw[setting + "_sha256"]
    assert (
        checkpoint_hashes(resolve_checkpoint(args.checkpoint))
        == raw["checkpoint_sha256"]
    )
    fixed = PublicMCTSController(
        args.checkpoint, raw["sims"], raw["leaves"], f"/{raw['device']}:0"
    )
    fixed.searcher.cfg.total_attack_credit = raw["total_attack_credit"]
    fixed.searcher.cfg.pc_prior_bonus = raw["pc_prior_bonus"]
    book = graph(args)
    load_transforms(book, args.overlay, raw["book_sha256"], raw["overlay_sha256"])
    packed = PackedBook(book)
    opening = OpeningTable(
        args.opening,
        book,
        raw["book_sha256"],
        raw["overlay_sha256"],
        transforms_sha=raw["boundary_overlay_sha256"],
    )
    lib = load_library(args.library)
    salvage = partial(
        NativeUtility,
        load_utility(args.salvage),
        packed,
        rate=1,
        bonus=0,
        cache_bits=raw["cache_bits"],
    )
    settings = SimpleNamespace(
        steps=raw["cap"],
        cache_bits=raw["cache_bits"],
        nodes=raw["planner_nodes"],
        planner_ms=raw["planner_ms"],
        decision_ms=raw["decision_ms"],
        anytime_book=raw["anytime_book"],
        warm_credit_target=raw["warm_credit_target"],
        fallback_finish=raw["fallback_finish"],
        finish_ms=raw["finish_ms"],
        prefetch_forced_exit=raw["prefetch_forced_exit"],
    )
    law = PressureLaw(raw["pressure"]["chance"])
    assert law.reference_id == raw["pressure"]["reference_id"]
    rules = shapes_and_kicks()
    selected = {
        r["seed"]: r["death"]
        for r in audit["rows"]
        if r["death"]
        and r["death"]["final_push"]
        and r["death"]["alternatives"]["robust"]
    }
    assert len(selected) == 5
    output = dict(
        source_sha256=digest(args.actual),
        original_verification_sha256=digest(args.verified),
        controller_sha256=sha256(Path(controller.__file__).read_bytes()).hexdigest(),
        scope="factual fatal root with up to 32 subsequent locks",
        rows=[],
    )
    for game in raw["episodes"]:
        if game["seed"] not in selected:
            continue
        fallback = anytime_from_fixed(
            fixed,
            raw["fallback_ms"],
            worlds=raw["worlds"],
            single_packet_limit=4,
        )
        player = ClosedBookMCTS(
            fallback, packed, lib, settings, opening, ColumnPC(args.repair), salvage
        )
        try:
            with freeze_warm_heap():
                row = run(player, game, selected[game["seed"]], law, raw, rules)
        finally:
            player.close()
            fallback.close()
        output["rows"].append(row)
        args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")
        print(
            {k: v for k, v in row.items() if k not in ("turns", "previous_fatal")},
            flush=True,
        )


if __name__ == "__main__":
    main()
