"""Compare public search budgets with matched first actions and common future bags."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from branches import Rollouts, World
from improve_pairs import reveal
from pc_patterns.chain_audit import FULL, assert_live, landing, score, shapes_and_kicks
from study_archive import legal_tail


def effect(world, keys, rules):
    active, held, next_piece = map(int, world.pieces[:3])
    board = list(map(int, world.board))
    swap = keys[0] == 1
    kind = (held or next_piece) if swap else active
    pose, cells = landing(board, kind, keys[1:] if swap else keys, rules)
    for y, x in cells:
        board[y] |= 1 << x
    lines = board.count(FULL)
    board = [0] * lines + [r for r in board if r != FULL]
    (bank, combo, attack), _, _ = score(
        lines, pose[-1], lines > 0 and not any(board), world.bank, world.combo
    )
    return board, (bank, combo, lines, attack), active if swap else held


def first_slot(world, keys, batch, i, rules):
    board, score, hold = effect(world, keys, rules)
    low, high = batch.offsets[i : i + 2]
    slots = np.flatnonzero(
        np.all(batch.boards[low:high] == board, axis=1)
        & np.all(batch.effects[low:high, :4] == score, axis=1)
        & (batch.next_pieces[low:high, 1] == hold)
        & (batch.effects[low:high, 4] == 0)
        & (batch.moves[low:high, 0] == int(keys[0] == 1))
    )
    if not len(slots):
        raise ValueError("Public first choice lacks its certified rollout outcome")
    return low + slots[0]


def advance(world, batch, idx, rules):
    keys = [int(k) for k in batch.keys[idx] if k != 11]
    board, scoring, hold = effect(world, keys, rules)
    assert tuple(batch.effects[idx, :4]) == scoring
    np.testing.assert_array_equal(batch.boards[idx], board)
    raw = [
        int(world.pieces[0]),
        *map(int, world.pieces[2:]),
        *map(int, world.tail[world.offset : world.offset + 8]),
    ]
    used = 1 + int(keys[0] == 1 and world.pieces[1] == 0)
    world.play(batch, idx)
    assert [*world.pieces] == [raw[used], hold, *raw[used + 1 : used + 6]]
    if not world.died:
        assert_live(board)


def inputs(source, normal, deep, pair_only=False):
    def rmap(report):
        return {(r["seed"], r["lock"]): r for r in report["rows"]}

    baseline, extended = map(rmap, (normal, deep))
    assert baseline.keys() == extended.keys()
    roots = []
    for game in source["episodes"]:
        board = np.zeros(40, np.uint16)
        bank = combo = -1
        mask = None
        for lock, step in enumerate(game["trajectory"], 1):
            pieces = step["pieces_before"]
            if mask is None:
                mask = reveal(0, [pieces[0], *pieces[2:]])
            identity = (game["seed"], lock)
            if identity in baseline:
                a, b = baseline[identity], extended[identity]
                assert a["prior_keys"] == b["prior_keys"]
                keys = [tuple(a["selected_keys"]), tuple(b["selected_keys"])]
                if not pair_only:
                    keys.insert(0, tuple(a["prior_keys"]))
                if len(set(keys)) > 1:
                    roots.append(
                        (identity, board.copy(), pieces, bank, combo, mask, keys)
                    )
            board = np.asarray(step["board"], np.uint16)
            bank, combo = step["effect"][:2]
            use = 1 + int(step["keys"][0] == 1 and pieces[1] == 0)
            mask = reveal(mask, step["pieces_after"][-use:])
    return roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "baseline", "deep", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--tails", type=int, default=4)
    p.add_argument("--pair-only", action="store_true")
    args = p.parse_args()
    src, baseline, deep = (
        json.loads(path.read_bytes())
        for path in (args.source, args.baseline, args.deep)
    )
    digest = sha256(args.source.read_bytes()).hexdigest()
    assert digest == baseline["source_sha256"] == deep["source_sha256"]
    rules = shapes_and_kicks()
    roots = inputs(src, baseline, deep, args.pair_only)
    player = Rollouts(src["checkpoint"], guard=True)
    outputs = []
    n = 0
    for start in range(0, len(roots), 6):
        worlds = []
        metadata = []
        for (seed, lock), board, pieces, bank, combo, mask, keys in roots[
            start : start + 6
        ]:
            for trial in range(args.tails):
                raw = legal_tail(mask, [956203, seed, lock, trial], args.horizon + 8)
                for selected in dict.fromkeys(keys):
                    w = World(
                        board.copy(), np.asarray(pieces, np.int64), bank, combo, raw
                    )
                    metadata.append(
                        dict(
                            seed=seed,
                            lock=lock,
                            trial=trial,
                            arms=[i for i, k in enumerate(keys) if k == selected],
                            keys=selected,
                            initial_bank=bank,
                            initial_stock=sum(map(int.bit_count, map(int, board))),
                        )
                    )
                    worlds.append(w)
        for j in range(args.horizon):
            living = [i for i, w in enumerate(worlds) if not w.died]
            if not living:
                break
            current = [worlds[i] for i in living]
            if j == 0:
                batch = player.engine.enumerate(
                    [w.board for w in current],
                    [w.pieces for w in current],
                    [w.bank for w in current],
                    [w.combo for w in current],
                )
                moves = [
                    first_slot(w, metadata[i]["keys"], batch, k, rules)
                    for k, (w, i) in enumerate(zip(current, living))
                ]
            else:
                batch, moves = player.decide(current)
            for idx, w, i in zip(moves, current, living, strict=True):
                advance(w, batch, idx, rules)
                n += 1
                if j + 1 in {8, 16, 32, args.horizon} or w.died:
                    outputs.append(
                        dict(**metadata[i], requested_horizon=j + 1, **w.summary())
                    )
        print(min(start + 6, len(roots)), len(roots), n, flush=True)
    names = [
        baseline.get("comparison_arm", "archived simulation budget"),
        deep.get("comparison_arm", f"{deep['fixed_sims']} simulations"),
    ]
    if not args.pair_only:
        names.insert(0, "highest attention prior")
    report = dict(
        source_sha256=digest,
        baseline_sha256=sha256(args.baseline.read_bytes()).hexdigest(),
        deep_sha256=sha256(args.deep.read_bytes()).hexdigest(),
        arms=names,
        searched_roots=len(baseline["rows"]),
        discordant_roots=len(roots),
        tails=args.tails,
        horizon=args.horizon,
        independently_replayed_locks=n,
        rows=outputs,
    )
    with args.output.open("x") as f:
        json.dump(report, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
