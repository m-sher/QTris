"""Count safe public alternatives to spending a T on an unscored build."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from chain_audit import PIECES, landing, score, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import lock_keys, public_roots
from pc10_early_pc5 import output, read, replay
from pressure_geometry_forks import cost
from pressure_preterminal_audit import fast_holes, height
from public_streak_teacher import native_step, piece_queue
from retro_reentry import load_rollout
from retro_retile_closure import digest

T = PIECES.index("T")


def selected_piece(active, held, move):
    return held if move["keys"][0] == 1 else active


def strongest_next_t(engine, moves, visible):
    batch = engine.enumerate(
        [m["board"] for m in moves],
        [piece_queue((*visible[1:], 1), m["hold"]) for m in moves],
        [m["effect"][0] for m in moves],
        [m["effect"][1] for m in moves],
    )
    choices = []
    for j, move in enumerate(moves):
        offset, end = batch.offsets[j : j + 2]
        placement = batch.moves[offset:end]
        b, _, rows, attack, died = batch.effects[offset:end].T
        piece = np.where(placement[:, 0], move["hold"], visible[1])
        eligible = np.flatnonzero(
            (died == 0)
            & (b > move["effect"][0])
            & (piece == T)
            & (placement[:, 4] == 2)
            & (rows > 0)
            & batch.boards[offset:end].any(axis=1)
        )
        if len(eligible):
            i = min(
                eligible, key=lambda k: (-attack[k], batch.board_cost[offset + k], k)
            )
            choices.append(native_step(batch, offset + i))
        else:
            choices.append(None)
    return choices


def metrics(board):
    return height(board), fast_holes(tuple(board)), cost(tuple(board))


def enumerate_reserve(engine, position, observed, visible, hold, bank, combo):
    possible = engine.enumerate(
        [position], [piece_queue(visible, hold)], [bank], [combo]
    )
    choices = np.flatnonzero(
        (possible.next_pieces[:, 1] == T)
        & np.all(possible.effects == observed["effect"], axis=1)
    )
    baseline = metrics(observed["board"])
    alternatives = []
    for i in choices:
        move = native_step(possible, i)
        if selected_piece(visible[0], hold, move) == T:
            continue
        if all(a <= b for a, b in zip(metrics(move["board"]), baseline, strict=True)):
            alternatives.append(move)
    if not alternatives:
        return None, None
    original, *following = strongest_next_t(engine, [observed, *alternatives], visible)
    proofs = [(a, b) for a, b in zip(alternatives, following, strict=True) if b]
    best = (
        max(proofs, key=lambda p: (p[1]["effect"][3], -cost(tuple(p[0]["board"]))))
        if proofs
        else None
    )
    return alternatives[0], best if original is None else None


def scan(source, engine, rules, env):
    totals, witnesses = Counter(), []
    for game in source["episodes"]:
        raw = tuple(map(PIECES.index, seed_draws(game["seed"], game["locks"] + 16)))
        cursor = 0
        for i, board, bank, combo, pieces, mask in public_roots(game, rules):
            event = game["trajectory"][i]
            active, hold, *queue = pieces
            keys = lock_keys(event["keys"])
            visible = active, *queue
            if raw[cursor : cursor + 6] != visible:
                raise ValueError(
                    "Source public piece order differs from the sampled tape"
                )
            before = cursor
            cursor += 1 + int(keys[0] == 1 and not hold)
            if (
                not any(board)
                or not hold
                or bank < 4
                or event["decision_reason"] != "anytime_mcts"
            ):
                continue
            totals["eligible_mature_fallback"] += 1
            placed = selected_piece(active, hold, {"keys": keys})
            after_bank, _, rows, attack, _ = event["effect"]
            totals["generated"] += attack
            totals["bank_growth"] += after_bank - bank
            totals["rows"] += rows
            spin = 0
            if rows:
                pose, _ = landing(board, placed, keys[int(keys[0] == 1) :], rules)
                spin = pose[-1]
                (_, _, expected), base, difficult = score(
                    rows, spin, not any(event["board"]), bank, combo
                )
                if not difficult or expected != attack:
                    raise ValueError(
                        "Ordinary fallback lacks an independently checked difficult clear"
                    )
                totals["paid_combo_locks"] += int(attack > base)
                totals["combo_uplift"] += attack - base
            if placed != T:
                continue
            totals["T_placed"] += 1
            if rows:
                label = (
                    "T_pc"
                    if not any(event["board"])
                    else "T_full"
                    if spin == 2
                    else "T_mini"
                )
                totals[f"{label}_{rows}"] += 1
            else:
                totals["T_nonclear"] += 1
            if event["effect"][2] or event["pieces_after"][1] == T:
                continue
            totals["T_spent_without_rows_and_none_held"] += 1
            observed = dict(
                keys=keys,
                board=event["board"],
                effect=event["effect"],
                hold=event["pieces_after"][1],
            )
            reserve, ready = enumerate_reserve(
                engine, board, observed, visible, hold, bank, combo
            )
            if reserve is None:
                continue
            alternative = list(ready) if ready else [reserve]
            replay(
                env,
                game["seed"],
                (visible, mask, hold, bank, combo),
                raw[before:],
                alternative,
                board,
                rules,
            )
            totals["geometry_and_score_matched_T_reserve"] += 1
            totals["strict_new_next_full_T_available"] += bool(ready)
            witnesses.append(
                dict(
                    seed=game["seed"],
                    lock=i + 1,
                    public=[visible, mask, hold, bank, combo],
                    initial=board,
                    original=observed,
                    alternative=alternative,
                )
            )
    return dict(totals=totals, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("rep", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh report path")
    engine, rules, env = load_rollout(), shapes_and_kicks(), core()
    result = {}
    for name in ("dev", "rep"):
        path = getattr(args, name)
        result[name] = dict(
            source_sha256=digest(path), **scan(read(path), engine, rules, env)
        )
        print(name, result[name]["totals"])
    output(args.out, result)


if __name__ == "__main__":
    main()
