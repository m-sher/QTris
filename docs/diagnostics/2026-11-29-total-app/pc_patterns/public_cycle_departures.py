"""Locate lost ten-lock returns along deployed choices using public conditional chances."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from retro_book import revealed, score_lock
from terminal_tsd_pc2_public import (
    NativePublic,
    P,
    ROOT,
    PackedBook,
    board_key,
    closed2649,
    core,
    load_library,
    masks,
    native_library,
    offers,
    query,
    real_replay,
)


def exact(planner, node, queue, mask, hand, bank, combo, target):
    act, ev = query(
        planner,
        (node,),
        queue,
        mask,
        hand,
        bank,
        combo,
        target,
        ms=3000,
        nodes=12000000,
    )
    if ev["stopped"]:
        raise RuntimeError(f"Unresolved public probability: {ev['stopped']}")
    return act, Fraction(ev["target_suffixes"], ev["total_future_suffixes"])


def replay_alternative(planner, game, i, remaining, context, target, rules, env):
    node, raw, mask, hand, bank, combo = context
    keys, states = [], []
    credit = 0
    for j in range(remaining):
        shown = raw[j : j + 6]
        act, probability = exact(
            planner, node, shown, mask, hand, bank, combo, target - credit
        )
        if not probability:
            break
        old = bank
        bank, combo, attack = score_lock(bank, combo, act.lines, act.base)
        credit += attack + payable(bank) - payable(old)
        hand, node = act.held, act.states[0]
        keys.append(act.keys)
        states.append((act.board, hand, bank, combo, attack))
        mask = revealed(mask, [raw[j + 6]])
    if keys:
        checked = real_replay(game, i, keys, rules, env)
        for s, r in zip(states, checked, strict=True):
            assert (
                board_key(r["board"]),
                r["hold"],
                *r["effect"][:2],
                r["effect"][3],
            ) == s
    return dict(
        keys=keys,
        credit=credit,
        completed=len(keys) == remaining and not states[-1][0],
        met=len(keys) == remaining and credit >= target and not states[-1][0],
    )


def factual_first_probability(
    planner, index, event, queue, mask, bank, combo, remaining, target
):
    act, hold, *_ = event["pieces_before"]
    after_hand = event["pieces_after"][1]
    swap = event["keys"][0] == 1
    assert act == queue[0] and after_hand == (act if swap else hold)
    after = board_key(event["board"])
    new_bank, new_combo, lines, attack, _ = event["effect"]
    for (dest, n, base), _ in planner.book.edges.get(
        (index, hold if swap else act, swap), ()
    ):
        if (planner.book.nodes[dest][1], n) != (after, lines):
            continue
        if score_lock(bank, combo, n, base) != (new_bank, new_combo, attack):
            continue
        need = target - attack - payable(new_bank) + payable(bank)
        if remaining == 1:
            return Fraction(int(not after and need <= 0))
        values = [
            exact(
                planner,
                dest,
                (*queue[1:], p),
                revealed(mask, [p]),
                after_hand,
                new_bank,
                new_combo,
                need,
            )[1]
            for p in offers(mask)
        ]
        return sum(values) / len(values)
    return None


def game_audit(game, planner, indices, rules, env):
    trace = game["trajectory"]
    tape = tuple(PIECES.index(p) for p in seed_draws(game["seed"], len(trace) + 24))
    positions = []
    cursor = 0
    for e, mask in zip(trace, masks(trace), strict=True):
        raw = tape[cursor : cursor + 18]
        visible = e["pieces_before"]
        assert visible == [raw[0], visible[1], *raw[1:6]]
        positions.append((raw, mask))
        cursor += 1 + int(e["keys"][0] == 1 and not visible[1])
    roots = []
    for start in range(1, len(trace) - 9):
        prev = trace[start - 1]
        initial_bank = prev["effect"][0]
        if (
            any(prev["board"])
            or initial_bank < 4
            or not trace[start]["pieces_before"][1]
        ):
            continue
        earned = 0
        choices = []
        alternatives = {}
        for depth in range(10):
            i = start + depth
            e = trace[i]
            before = trace[i - 1]
            node = indices.get((depth, board_key(before["board"])))
            bank, combo = before["effect"][:2]
            left = 10 - depth
            raw, mask = positions[i]
            hand = e["pieces_before"][1]
            if node is not None:
                action, pbest = exact(
                    planner, node, raw[:6], mask, hand, bank, combo, 12 - earned
                )
                factual = factual_first_probability(
                    planner, node, e, raw[:6], mask, bank, combo, left, 12 - earned
                )
                assert factual is None or factual <= pbest
                row = dict(
                    depth=depth,
                    reason=e["decision_reason"],
                    best=str(pbest),
                    actual=str(factual) if factual is not None else None,
                    suggested_keys=action.keys if action else None,
                )
                choices.append(row)
                if pbest:
                    kind = "missing" if factual is None else "covered"
                    if kind not in alternatives and (
                        factual is None or pbest - factual >= Fraction(1, 10)
                    ):
                        ctx = node, raw, mask, hand, bank, combo
                        alternatives[kind] = dict(
                            depth=depth,
                            prefix=earned,
                            route=replay_alternative(
                                planner, game, i, left, ctx, 12 - earned, rules, env
                            ),
                        )
            nb, _, _, attack, _ = e["effect"]
            earned += attack + payable(nb) - payable(bank)
        last = trace[start + 9]
        roots.append(
            dict(
                lock=start + 1,
                completed=not any(last["board"]),
                credit=earned,
                choices=choices,
                alternatives=alternatives,
            )
        )
    return dict(seed=game["seed"], roots=roots)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    raw = args.source.read_bytes()
    src = json.loads(raw)
    book, proof = closed2649()
    ids = {node: i for i, node in enumerate(book.nodes)}
    so = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    result = dict(
        source=sha256(raw).hexdigest(),
        book=proof,
        native=sha256(so.read_bytes()).hexdigest(),
        arms={},
    )
    rules, env = shapes_and_kicks(), core()
    with NativePublic(load_library(so), PackedBook(book)) as planner:
        for arm in ("selected", "paired_fit"):
            rows = result["arms"][arm] = []
            for game in src[arm]:
                rows.append(game_audit(game, planner, ids, rules, env))
                tmp = args.output.with_suffix(".partial")
                tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                tmp.replace(args.output)
                print(arm, game["seed"], len(rows[-1]["roots"]), flush=True)


if __name__ == "__main__":
    main()
