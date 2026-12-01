"""Replay public MCTS key traces independently and archive the strongest complete game."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from pc_patterns.chain_audit import FULL, PIECES, landing, payable, score, seed_draws
from pc_patterns.chain_audit import shapes_and_kicks


def verify(game, rules):
    trace = game["trajectory"]
    draws = tuple(map(PIECES.index, seed_draws(game["seed"], len(trace) + 8)))
    board = [0] * 40
    bank = combo = -1
    draw = hold = generated = productive = breaks = 0
    for step in trace:
        assert step["pieces_before"] == [draws[draw], hold, *draws[draw + 1 : draw + 6]]
        keys = step["keys"]
        keys = keys[: keys.index(10) + 1]
        piece = draws[draw]
        if keys[0] == 1:
            keys = keys[1:]
            piece = hold or draws[draw + 1]
            draw += int(hold == 0)
            hold = step["pieces_before"][0]
        draw += 1
        descriptor, cells = landing(board, piece, keys, rules)
        for y, x in cells:
            board[y] |= 1 << x
        n = board.count(FULL)
        board = [0] * n + [r for r in board if r != FULL]
        previous = bank
        (bank, combo, attack), _, difficult = score(
            n, descriptor[-1], n > 0 and not any(board), bank, combo
        )
        assert step["effect"][:4] == [bank, combo, n, attack]
        assert step["board"] == board
        assert step["pieces_after"] == [draws[draw], hold, *draws[draw + 1 : draw + 6]]
        generated += attack
        productive += attack * difficult
        breaks += int(previous >= 0 > bank)
    assert (generated, productive, breaks, len(trace)) == (
        game["realized_attack"],
        game["productive_attack"],
        game["breaks"],
        game["locks"],
    )
    expected_bank = (
        None if game["censored"] else 0 if game["own_death"] else payable(bank)
    )
    assert game["cashable_terminal_surge_potential"] == expected_bank


def review(source, archive):
    data = json.loads(source.read_text())
    games = data["episodes"]
    rules = shapes_and_kicks()
    for game in games:
        verify(game, rules)
    locks = sum(g["locks"] for g in games)
    generated = sum(g["realized_attack"] for g in games)
    banked = sum(g["cashable_terminal_surge_potential"] or 0 for g in games)
    censored = sum(g["censored"] for g in games)
    total = (generated + banked) / locks if locks and not censored else None
    times = [t for game in games for t in game["timings"]]
    misses = sum(t > 100 for t in times)
    result = dict(
        games=len(games),
        survived=sum(g["stop_reason"] == "cap" for g in games),
        breaks=sum(g["breaks"] for g in games),
        censored=censored,
        generated=generated,
        banked=banked,
        locks=locks,
        total_app=total,
        combo_uplift=sum(g["combo_uplift"] for g in games),
        median_ms=median(times),
        over_100_ms=misses,
        decisions=len(times),
    )
    if archive:
        from qtris.demo.replay_archive import (
            archive_replay,
            cohort_group,
            individual_group,
        )

        valid = [g for g in games if g["stop_reason"] == "cap" and not g["breaks"]]
        if valid:
            best = max(valid, key=lambda g: g["realized_plus_cashable_app"])
            budget = "over-budget" if best["misses"] else "within-budget"
            label = "over 100 ms" if best["misses"] else "within 100 ms"
            workload = (
                f"up to {data['sims']} simulations"
                if data.get("anytime")
                else f"{data['sims']} simulations"
            )
            group = individual_group(f"public/qtris-mcts/{budget}", best["locks"])
            objective = (
                " (total attack reward)" if data.get("total_attack_credit") else ""
            )
            if data.get("row_cost"):
                objective += f" (row cost {data['row_cost']:g})"
            if data.get("pc_prior_bonus"):
                objective += f" (PC prior {data['pc_prior_bonus']:g})"
            if prior := data.get("oracle_afterstate_prior"):
                objective += f" (afterstate prior {prior['weight']:g})"
                if data.get("oracle_graph_prior") or prior.get("graph"):
                    objective += " (PC graph)"
            if (
                data.get("controller")
                == "public closed-book PC10 with anytime QTris MCTS fallback"
            ):
                objective += " (PC10 planner)"
                if data.get("opening_table_sha256"):
                    objective += " (public opening table)"
                if data.get("warm_credit_target") == 0:
                    objective += " (completion-first warm cycles)"
                if data.get("prefetch_forced_exit"):
                    objective += " (forced-draw prefetch)"
                if data.get("repair_library_sha256"):
                    objective += " (public six-lock repair)"
                if data.get("salvage_library_sha256"):
                    objective += " (book salvage)"
                if data.get("fallback_finish"):
                    objective += " (short PC finishes)"
                if data.get("guided_finish_library_sha256"):
                    objective += " (static-guided finishes)"
                if data.get("finish_ms", 8) != 8:
                    objective += f" ({data['finish_ms']:g} ms finish search)"
                if data.get("warm_entry_bonus") is not None:
                    objective += " (stopping-value opening)"
                if data.get("prefix_overlay_sha256"):
                    objective += " (expanded openings)"
                if data.get("fallback_return_prior_sha256"):
                    objective += " (empty-return prior)"
                if data.get("worlds", 1) > 1:
                    objective += f" ({data['worlds']} public bags)"
            cohort_records = {}
            if len(valid) == len(games) and total is not None:
                cohort_budget = "over-budget" if misses else "within-budget"
                matched = cohort_group(
                    f"public/qtris-mcts/{cohort_budget}",
                    [g["seed"] for g in games],
                    best["locks"],
                )
                cohort_records[matched] = total
            checkpoint = Path(data["checkpoint"])
            model_name = (
                checkpoint.name if checkpoint.is_dir() else checkpoint.parent.name
            )
            path = archive_replay(
                title=f"QTris attention + MCTS · {workload}{objective} ({label}) · {model_name}",
                category="public",
                recorded_at=datetime.fromtimestamp(
                    source.stat().st_mtime, timezone.utc
                ),
                timestamp_source="evaluation report completion",
                seed=best["seed"],
                steps=best["trajectory"],
                cohort_app=total,
                cohort_games=len(games),
                cohort_survivors=result["survived"],
                cohort_totals=(
                    dict(generated=generated, payable=banked, locks=locks)
                    if total is not None
                    else None
                ),
                source=source,
                group=group,
                additional_records=cohort_records,
                score=best["realized_plus_cashable_app"],
            )
            if path:
                result["replay"] = str(path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    print(json.dumps(review(args.source, args.archive), indent=2))
