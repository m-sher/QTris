"""Audit the native six-lock proof against scalar reachability and real keys."""

import argparse
from collections import deque
import ctypes as ct
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from chain_audit import FULL, PIECES, ROTATE, SHIFT, blocked, landing, score, seed_draws
from chain_audit import shapes_and_kicks
from known_book_keycheck import core
from pressure_preterminal_audit import fast_holes, height
from public_pressure_verify import holes, occupies_spawn_or_height
from retro_reentry import load_rollout
from zero_visible_rescue import search as archived_search


class LockPath(ct.Structure):
    _fields_ = [
        ("rotation", ct.c_int8),
        ("column", ct.c_int8),
        ("row", ct.c_int8),
        ("spin", ct.c_int8),
        ("length", ct.c_int8),
        ("keys", ct.c_int8 * 15),
    ]


class Native:
    def __init__(self, library):
        module = ct.CDLL(str(library.resolve()))
        self.solve = module.visible_survival_c
        self.solve.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            *([ct.c_int] * 4),
            ct.c_double,
            ct.c_int64,
            ct.POINTER(ct.c_int64),
            *([ct.c_void_p] * 4),
        ]
        self.solve.restype = ct.c_int
        self.enum = module.enumerate_lock_paths_c
        self.enum.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_bool,
            ct.c_bool,
            ct.c_int,
            ct.POINTER(LockPath),
        ]
        self.enum.restype = ct.c_int

    def run(self, board, raw, hold, bank, combo, *, ms=18, cap=1_000_000, max_holes=50):
        board = np.array(board, dtype=np.uint16)
        pieces = np.array(raw, dtype=np.int32)
        buffers = [
            np.full(shape, 99, dtype)
            for shape, dtype in (
                ((6, 40), np.uint16),
                ((6, 5), np.int32),
                ((6, 15), np.int8),
                ((6,), np.int8),
            )
        ]
        nodes = ct.c_int64(-1)
        start = perf_counter()
        status = self.solve(
            board.ctypes.data,
            pieces.ctypes.data,
            hold,
            bank,
            combo,
            max_holes,
            ms / 1000,
            cap,
            ct.byref(nodes),
            *(buffer.ctypes.data for buffer in buffers),
        )
        elapsed = 1000 * (perf_counter() - start)
        route = [b.tolist() for b in buffers] if status == 2 else None
        if status in (-1, 1):
            assert all((buffer == 99).all() for buffer in buffers)
        return dict(status=status, nodes=nodes.value, ms=elapsed, route=route)

    def locks(self, board, piece, swap, rules):
        b = np.array(board, dtype=np.uint16)
        paths = (LockPath * 6400)()
        found = set()
        for direct in (False, True):
            n = self.enum(b.ctypes.data, piece, 17, 3, swap, direct, len(paths), paths)
            assert n >= 0
            for path in paths[:n]:
                keys = tuple(path.keys[: path.length])
                assert (keys[0] == 1) == swap
                pose, cells = landing(board, piece, keys[swap:], rules)
                assert pose == (path.rotation, path.column, path.row, path.spin)
                found.add((tuple(sorted(cells)), path.spin))
        return found


def scalar_locks(board, piece, swap, rules):
    shapes, kicks, i_kicks = rules
    shapes = shapes[piece]
    kicks = i_kicks if piece == 1 else kicks

    @cache
    def fits(y, x, r):
        return all(not blocked(board, y + dy, x + dx) for dy, dx in shapes[r])

    @cache
    def drop(y, x, r):
        while fits(y + 1, x, r):
            y += 1
        return y

    def spin(y, x, r, kick):
        if piece == 6:
            corners = [
                blocked(board, y + dy, x + dx)
                for dy, dx in ((0, 0), (0, 2), (2, 2), (2, 0))
            ]
            front = corners[r] + corners[(r + 1) % 4]
            back = sum(corners) - front
            if front == 2 and back or front == 1 and back == 2 and kick > 2:
                return 2
            return int(front == 1 and back == 2)
        return (
            3
            if all(
                not fits(y + dy, x + dx, r)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            else 0
        )

    initial = (17, 3, 0, -1)
    if not fits(*initial[:3]):
        return {}
    pending = deque([(initial, (1,) if swap else ())])
    seen = {initial}
    found = {}
    while pending:
        (y, x, r, kick), keys = pending.popleft()
        down = drop(y, x, r)
        footprint = tuple(sorted((down + dy, x + dx) for dy, dx in shapes[r]))
        rotate_lock = spin(y, x, r, kick) if y == down and kick >= 0 else 0
        found.setdefault((footprint, rotate_lock), (*keys, 10))
        if len(keys) == 14:
            continue
        for key in range(2, 10):
            next_y, next_x, next_rotation = y, x, r
            next_kick = -1
            if key in ROTATE:
                turned = (r + ROTATE[key]) % 4
                for dy, dx in ((0, 0), *kicks[r, turned]):
                    ny, nx = y + int(dy), x + int(dx)
                    if fits(ny, nx, turned):
                        next_y, next_x, next_rotation = ny, nx, turned
                        next_kick = abs(int(dy)) + abs(int(dx))
                        break
            elif key == 9:
                next_y = down
            else:
                _, dx, distance = SHIFT[key]
                for _ in range(distance):
                    if not fits(y, next_x + dx, r):
                        break
                    next_x += dx
            if key not in ROTATE and (next_y, next_x) == (y, x) and kick >= 0:
                next_kick = 0
            state = (next_y, next_x, next_rotation, next_kick)
            if state not in seen:
                seen.add(state)
                pending.append((state, (*keys, key)))
    return found


def place(board, cells, spin, bank, combo):
    after = list(board)
    for y, x in cells:
        assert not after[y] & (1 << x)
        after[y] |= 1 << x
    lines = after.count(FULL)
    after = (0,) * lines + tuple(row for row in after if row != FULL)
    (bank, combo, attack), _, _ = score(
        lines, spin, bool(lines and not any(after)), bank, combo
    )
    return after, (bank, combo, lines, attack)


def scalar_proof(native, board, raw, hold, bank, combo, rules, max_holes=50):
    compared = []

    @cache
    def locks(board, piece, swap):
        rows = scalar_locks(board, piece, swap, rules)
        native_rows = native.locks(board, piece, swap, rules)
        if native_rows != rows.keys():
            raise ValueError(
                (piece, swap, native_rows - rows.keys(), rows.keys() - native_rows)
            )
        compared.append(len(rows))
        return rows.items()

    @cache
    def walk(board, hold, bank, combo, ply, mode):
        if ply == len(raw):
            return ()
        active = raw[ply]
        for swap in range(1 + (hold != active)):
            piece, following = (hold, active) if swap else (active, hold)
            for (cells, spin), keys in locks(board, piece, swap):
                after, result = place(board, cells, spin, bank, combo)
                if occupies_spawn_or_height(after) or fast_holes(after) > max_holes:
                    continue
                spent = result[0] < bank
                if mode == "keep_first" and ply == 0 and spent:
                    continue
                if mode == "one_immediate_break" and (ply == 0) != spent:
                    continue
                route = walk(after, following, *result[:2], ply + 1, mode)
                if route is not None:
                    return (keys, *route)
        return None

    keep = walk(board, hold, bank, combo, 0, "keep_first")
    spend = unrestricted = None
    if keep is None:
        spend = walk(board, hold, bank, combo, 0, "one_immediate_break")
        if spend is None:
            unrestricted = walk(board, hold, bank, combo, 0, "unrestricted")
    return dict(
        keep_first=keep,
        one_immediate_break=spend,
        other_surviving_routes=unrestricted,
        states=walk.cache_info().currsize,
        enumerated_board_piece_swap_states=len(compared),
        compared_footprint_spin_classes=sum(compared),
    )


def real_replay(
    game, start, key_sequence, rules, env_type, *, max_holes=50, legal=True
):
    env = env_type(
        queue_size=5,
        max_holes=max_holes,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=game["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    state = env._reset()
    keys = [r["keys"] for r in game["trajectory"][:start]] + list(key_sequence)
    raw = tuple(map(PIECES.index, seed_draws(game["seed"], len(keys) + 8)))
    board, cursor, hold, bank, combo = (0,) * 40, 0, 0, -1, -1
    output = []
    bits = 1 << np.arange(10, dtype=np.uint16)
    for i, pattern in enumerate(keys):
        padded = tuple(pattern) + (11,) * (15 - len(pattern))
        drop = padded.index(10)
        assert len(padded) == 15 and padded[drop + 1 :] == (11,) * (14 - drop)
        chosen = padded[: drop + 1]
        active = raw[cursor]
        visible = [active, hold, *raw[cursor + 1 : cursor + 6]]
        assert state.observation["pieces"].tolist() == visible
        swap = chosen[0] == 1
        piece = (hold or raw[cursor + 1]) if swap else active
        old_bank = bank
        pose, cells = landing(board, piece, chosen[swap:], rules)
        board, (bank, combo, lines, attack) = place(board, cells, pose[-1], bank, combo)
        cursor += 1 + int(swap and not hold)
        hold = active if swap else hold
        died = occupies_spawn_or_height(board) or holes(board) > max_holes
        state = env._step(np.array(padded, dtype=np.int64))
        assert died == env._episode_ended
        assert state.observation["pieces"].tolist() == [
            raw[cursor],
            hold,
            *raw[cursor + 1 : cursor + 6],
        ]
        assert state.observation["b2b_combo_garbage"].tolist() == [bank, combo, 0]
        assert ((env._board != 0) @ bits).tolist() == list(board)
        assert (
            int(state.reward["attack"]) == attack
            and int(state.reward["clear"]) == lines
        )
        effect = [bank, combo, lines, attack, int(died)]
        if i < start:
            factual = game["trajectory"][i]
            assert factual["pieces_before"] == visible
            assert factual["pieces_after"] == state.observation["pieces"].tolist()
            assert factual["board"] == list(board) and factual["effect"] == effect
        else:
            assert not legal or not died
            output.append(
                dict(
                    board=list(board),
                    effect=effect,
                    hold=hold,
                    break_bank=bank < old_bank,
                    holes=holes(board),
                    height=height(board),
                )
            )
    return output


def root(game, index):
    previous = game["trajectory"][index - 1]
    known = game["trajectory"][index]["pieces_before"]
    return (
        tuple(previous["board"]),
        (known[0], *known[2:]),
        known[1],
        *previous["effect"][:2],
    )


def replay_native(result, game, index, rules, env):
    if result["status"] != 2:
        return None
    boards, effects, keys, holds = result["route"]
    replayed = real_replay(game, index, keys, rules, env)
    assert [a["break_bank"] for a in replayed] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert boards == [a["board"] for a in replayed]
    assert effects == [a["effect"] for a in replayed]
    assert holds == [a["hold"] for a in replayed]
    return replayed


def rate(native, state, repeats):
    outputs = [native.run(*state) for _ in range(repeats)]
    times = sorted(r["ms"] for r in outputs)
    stable = [r for r in outputs if r["status"] != 3]
    assert len({(r["status"], r["nodes"]) for r in stable}) <= 1
    return dict(
        status=stable[0]["status"] if stable else 3,
        nodes=stable[0]["nodes"] if stable else None,
        abstentions=repeats - len(stable),
        trials=repeats,
        median_ms=median(times),
        max_ms=max(times),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("surplus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("controls", type=Path, nargs="+")
    args = parser.parse_args()
    sources = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in (args.library, args.surplus, *args.controls)
    }
    native, rules, env = Native(args.library), shapes_and_kicks(), core()
    baseline = []
    for source in args.controls:
        old = json.loads(source.read_bytes())
        for game in old["episodes"]:
            assert not game["own_death"] and not game["breaks"] and not game["misses"]
            natural = max(
                range(1, game["locks"] - 5),
                key=lambda i: (height(root(game, i)[0]), fast_holes(root(game, i)[0])),
            )
            state = root(game, natural)
            assert state[2] and state[3] >= 0
            real = real_replay(
                game,
                natural,
                [a["keys"] for a in game["trajectory"][natural : natural + 6]],
                rules,
                env,
            )
            assert all(not a["break_bank"] for a in real)
            results = rate(native, state, 5)
            assert results["status"] == 0
            baseline.append(
                dict(
                    source=source.name,
                    seed=game["seed"],
                    lock=natural + 1,
                    height=height(state[0]),
                    holes=holes(state[0]),
                    **results,
                )
            )
    (game,) = [
        g for g in json.loads(args.surplus.read_bytes())["episodes"] if g["own_death"]
    ]
    real_replay(game, game["locks"], [], rules, env, legal=False)
    target = 186
    assert game["seed"] == 465936900 and game["locks"] == 192
    high = []
    for i in range(1, game["locks"]):
        state = root(game, i)
        if height(state[0]) < 19:
            continue
        result = native.run(*state)
        receipt = replay_native(result, game, i, rules, env)
        scalar = None
        if i > target:
            scalar = scalar_proof(native, *state, rules)
            assert result["status"] == 1 and all(
                scalar[key] is None
                for key in (
                    "keep_first",
                    "one_immediate_break",
                    "other_surviving_routes",
                )
            )
        if i < target:
            assert result["status"] == 0
            assert all(
                a["effect"][0] >= state[3] and a["effect"][4] == 0
                for a in game["trajectory"][i : i + 6]
            )
        high.append(
            dict(
                lock=i + 1,
                height=height(state[0]),
                holes=holes(state[0]),
                receipt=receipt,
                scalar=scalar,
                **result,
            )
        )

    state = root(game, target)
    nominal = native.run(*state)
    replayed = replay_native(nominal, game, target, rules, env)
    oracle = scalar_proof(native, *state, rules)
    assert oracle["keep_first"] is None and oracle["one_immediate_break"] is not None
    assert nominal["status"] == 2 and replayed
    independent_keys = real_replay(
        game, target, oracle["one_immediate_break"], rules, env
    )
    assert [a["break_bank"] for a in independent_keys] == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    roller = type("Actions", (), {"engine": load_rollout()})()
    prior = {}
    for preserve in (True, "first", False):
        outcomes, nodes, ms = archived_search(game, target, 6, roller, preserve)
        prior[str(preserve)] = dict(
            nodes=nodes, ms=ms, forced=outcomes[True][0], free=outcomes[False][0]
        )
    assert prior["True"]["free"] == "no_path" and prior["False"]["free"] == "witness"
    assert prior["first"]["free"] == "no_path"
    tight = {str(ms): native.run(*state, ms=ms) for ms in (0.001, 2, 5, 10, 18)}
    count_capped = {
        str(n): native.run(*state, cap=n)
        for n in (1, 100, 1000, nominal["nodes"] - 1, nominal["nodes"] + 1)
    }
    assert all(
        count_capped[str(n)]["status"] == 3
        for n in (1, 100, 1000, nominal["nodes"] - 1)
    )
    assert count_capped[str(nominal["nodes"] + 1)]["status"] == 2

    cavity = (0,) * 29 + (127,) + (65,) * 10
    assert holes(cavity) == fast_holes(cavity) == 50
    spare = (1, 2, 3, 4, 5, 6)
    synthetic = {
        "holes_50_limit_50": native.run(cavity, spare, 7, 4, -1),
        "holes_50_limit_49": native.run(cavity, spare, 7, 4, -1, max_holes=49),
    }
    tall = (0,) * 5 + (1,) + (0,) * 33 + (1008,)
    spawn = (0,) * 17 + (8,) + (0,) * 18 + (1022,) * 4
    assert occupies_spawn_or_height(tall) and occupies_spawn_or_height(spawn)
    synthetic["dead_height35_input"] = native.run(tall, spare, 7, 4, -1)
    synthetic["dead_spawn_input"] = native.run(spawn, spare, 7, 4, -1)
    overhang = (0,) * 27 + (127,) + (0,) * 12
    assert holes(overhang) == fast_holes(overhang) == 0
    synthetic["open_overhang_zero_holes"] = native.run(overhang, spare, 7, 4, -1)
    synthetic["nan_deadline"] = native.run(*state, ms=float("nan"))
    synthetic["infinite_deadline"] = native.run(*state, ms=float("inf"))
    invalid_hold = native.run(state[0], state[1], 0, *state[3:])
    assert invalid_hold["status"] == -1
    synthetic["empty_hold"] = invalid_hold
    for name, result in synthetic.items():
        expected = (
            0 if name in ("holes_50_limit_50", "open_overhang_zero_holes") else -1
        )
        assert result["status"] == expected, (name, result)
    tiny = [native.run(*state, ms=0.001) for _ in range(20)]
    assert all(r["status"] == 3 for r in tiny)
    assert "tensorflow" not in sys.modules
    results = dict(
        sources=sources,
        baseline=baseline,
        high_stack=high,
        independent=oracle,
        independent_route=independent_keys,
        archived=prior,
        lock187_repeats=rate(native, state, 30),
        lock187_ms=tight,
        lock187_node_caps=count_capped,
        synthetic=synthetic,
        tiny_budget_statuses=[r["status"] for r in tiny],
    )
    with args.output.open("x") as f:
        json.dump(results, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
