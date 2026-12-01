"""Measure whether a one-lock deferral can convert a nonclearing T into a full spin."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from chain_audit import landing, shapes_and_kicks
from mcts_pc_options import digest, independent_step, lock_keys, public_roots
from public_streak_teacher import native_step
from retro_reentry import load_rollout


T = 6


def full_t(batch, slot, pieces):
    move = batch.moves[slot]
    return (
        pieces[int(move[0])] == T
        and move[4] == 2
        and batch.effects[slot, 2] > 0
        and not batch.effects[slot, 4]
        and any(batch.boards[slot])
    )


def audit_root(engine, rules, board, bank, combo, pieces, mask, factual):
    root = engine.enumerate([board], [pieces], [bank], [combo])
    direct = [i for i in range(len(root.moves)) if full_t(root, i, pieces)]
    for i in direct:
        independent_step(board, *pieces[:2], bank, combo, native_step(root, i), rules)
    first = [
        i
        for i, move in enumerate(root.moves)
        if pieces[int(move[0])] != T
        and root.next_pieces[i, 1] == T
        and not root.effects[i, 4]
        and root.effects[i, 0] >= bank
    ]
    out = dict(direct=len(direct), deferrals=len(first), routes=[])
    if not first:
        return out
    queues = root.next_pieces[first].copy()
    remainder = mask or 127
    queues[:, -1] = (remainder & -remainder).bit_length()
    post = engine.enumerate(
        root.boards[first], queues, root.effects[first, 0], root.effects[first, 1]
    )
    original_credit = (
        sum(e["effect"][3] for e in factual) + factual[1]["effect"][0] - bank
    )
    original_rows = sum(e["effect"][2] for e in factual)
    for k, i in enumerate(first):
        if queues[k, 0] == T:
            continue
        for j in range(post.offsets[k], post.offsets[k + 1]):
            if not full_t(post, j, queues[k]) or not post.moves[j, 0]:
                continue
            first_step = native_step(root, i)
            after, b, c, held = independent_step(
                board, *pieces[:2], bank, combo, first_step, rules
            )
            assert held == T
            last = native_step(post, j)
            move, _ = landing(after, T, lock_keys(last["keys"])[1:], rules)
            assert move[-1] == 2
            _, end, _, reserve = independent_step(
                after, pieces[2], held, b, c, last, rules
            )
            gain = (
                first_step["effect"][3]
                + last["effect"][3]
                + end
                - bank
                - original_credit
            )
            row_change = first_step["effect"][2] + last["effect"][2] - original_rows
            out["routes"].append(
                dict(
                    keys=[first_step["keys"], last["keys"]],
                    generated=[first_step["effect"][3], last["effect"][3]],
                    bank_change=end - bank,
                    credit_gain=gain,
                    extra_rows=row_change,
                    stock_adjusted_gain=gain - 3 * row_change,
                    same_hold=bool(reserve == factual[1]["pieces_after"][1]),
                )
            )
    return out


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    a = p.parse_args()
    engine, rules = load_rollout(), shapes_and_kicks()
    reports = []
    for path in a.inputs:
        x = json.loads(path.read_bytes())
        for arm in x.get("arms", ["episodes"]):
            totals = Counter()
            rows = []
            for game in x[arm]:
                if game["own_death"] or game["breaks"] or game["censored"]:
                    totals["excluded_games"] += 1
                    continue
                tape = game["trajectory"]
                for i, board, bank, combo, pieces, mask in public_roots(game, rules):
                    event = tape[i]
                    if (
                        i + 1 == len(tape)
                        or not any(board)
                        or bank < 4
                        or not pieces[1]
                        or event["decision_reason"] != "anytime_mcts"
                    ):
                        continue
                    totals["mature_fallback"] += 1
                    keys = lock_keys(event["keys"])
                    if pieces[int(keys[0] == 1)] != T:
                        continue
                    desc, _ = landing(board, T, keys[int(keys[0] == 1) :], rules)
                    totals["played_T"] += 1
                    if event["effect"][2]:
                        totals[f"T_clear_spin_{desc[-1]}"] += 1
                        continue
                    totals["nonclear_T"] += 1
                    result = audit_root(
                        engine, rules, board, bank, combo, pieces, mask, tape[i : i + 2]
                    )
                    rows.append(dict(seed=game["seed"], lock=i + 1, **result))
                    totals["immediate_full"] += bool(result["direct"])
                    totals["can_defer"] += bool(result["deferrals"])
                    routes = result["routes"]
                    totals["full_after_deferring_occupied_T"] += bool(routes)
                    totals["stock_gain"] += any(
                        r["stock_adjusted_gain"] > 0 for r in routes
                    )
                    totals["same_stock_hold_gain"] += any(
                        r["credit_gain"] > 0 and r["same_hold"] and r["extra_rows"] == 0
                        for r in routes
                    )
            reports.append(
                dict(
                    file=path.name,
                    sha256=digest(path),
                    arm=arm,
                    totals=totals,
                    nonclears=rows,
                )
            )
    a.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
