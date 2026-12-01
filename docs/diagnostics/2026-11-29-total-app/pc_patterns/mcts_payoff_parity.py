"""Replay physical MCTS edges and discounted backups against real keys."""

import argparse
import ctypes as c
from collections import Counter
from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import numpy as np
from chain_audit import PIECES, landing, payable, score, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from public_pressure_verify import (
    holes,
    occupies_spawn_or_height,
    pending_change,
    pressure_environment,
    pressure_events,
)
from visible_survival_audit import place, scalar_locks

ROOT = Path(__file__).resolve().parents[1]
CInt = c.c_int
Pointer = c.c_void_p
BITS = 1 << np.arange(10)
RULES = shapes_and_kicks()
REPORTS = [
    "public_finish_retile_closed2649_dev08.json",
    "public_finish_retile_closed2649_rep08.json",
    "public_finish_retile_closed2649_long512_08.json",
    "public_finish_retile_closed2649_surplus_dev08.json",
    "public_finish_retile_closed2649_pressure15_packets_dev08.json",
    "public_finish_retile_closed2649_pressure15_packets_rep08.json",
]


def configure_library(path):
    global step, credit, force
    LIBRARY = c.CDLL(str(path.resolve()))
    step = LIBRARY.mcts_debug_step
    step.argtypes = [Pointer, *[CInt] * 4, *[Pointer] * 14]
    step.restype = c.c_float
    credit = LIBRARY.probe_credit
    credit.argtypes = [c.c_float, CInt, CInt, c.c_bool]
    credit.restype = c.c_float
    force = LIBRARY.probe_path
    force.argtypes = [
        Pointer,
        CInt,
        CInt,
        Pointer,
        CInt,
        CInt,
        CInt,
        Pointer,
        CInt,
        Pointer,
        CInt,
        *[c.c_float] * 3,
        Pointer,
    ]
    force.restype = CInt


def snapshot(env):
    return (
        tuple(map(int, (env._board != 0) @ BITS)),
        env._active_piece.piece_type.value,
        env._hold_piece.value,
        tuple(p.value for p in env._queue),
        tuple(p.value for p in env._next_bag),
        env._tetrio_rng._t,
        env._scorer._b2b,
        env._scorer._combo,
        tuple(env._garbage_queue),
    )


def native_step(s, desc):
    board, active, hold, queue, bag, rng, bank, combo, queued = s
    board = np.array(board, np.uint16)
    active, hold, qlen, baglen, gcnt, bank, combo, terminal = map(
        CInt, (active, hold, len(queue), len(bag), len(queued), bank, combo, 0)
    )
    rng = c.c_int64(rng)
    queue = (CInt * 16)(*queue)
    bag = (CInt * 7)(*bag)
    garb_rows, garb_col, garb_timer = [
        (CInt * 32)(*(p[i] for p in queued)) for i in range(3)
    ]
    move = (CInt * 5)(*desc)
    attack = step(
        board.ctypes.data,
        40,
        50,
        1,
        5,
        c.byref(active),
        c.byref(hold),
        queue,
        c.byref(qlen),
        c.byref(rng),
        bag,
        c.byref(baglen),
        garb_rows,
        garb_col,
        garb_timer,
        c.byref(gcnt),
        c.byref(bank),
        c.byref(combo),
        move,
        c.byref(terminal),
    )
    successor = (
        tuple(map(int, board)),
        active.value,
        hold.value,
        tuple(queue[: qlen.value]),
        tuple(bag[: baglen.value]),
        rng.value,
        bank.value,
        combo.value,
        tuple(
            zip(
                garb_rows[: gcnt.value],
                garb_col[: gcnt.value],
                garb_timer[: gcnt.value],
            )
        ),
    )
    return int(attack), bool(terminal.value), successor


def move_step(env, s, keys, arrival=0, event=None):
    board, active, hold, queue, _, _, bank, combo, queued = s
    keys = tuple(keys)
    swap = keys[0] == 1
    played = (hold or queue[0]) if swap else active
    d, cells = landing(board, played, keys[swap:], RULES)
    desc = (int(swap), *d)
    plain, effect = place(board, cells, d[-1], bank, combo)
    next_bank, next_combo, lines, attack = effect
    pending = list((r, c) for r, c, _ in queued)
    from collections import deque

    pending = deque(pending)
    _, _, pushed, hole, _ = pending_change(pending, attack, lines, 0, 0)
    shifted = plain[pushed:] + ((1023 ^ (1 << hole)),) * pushed
    dead = (
        occupies_spawn_or_height(plain)
        or occupies_spawn_or_height(shifted)
        or holes(shifted) > 50
    )
    a, term, native = native_step(s, desc)
    assert (a, term, native[0], native[6], native[7]) == (
        attack,
        dead,
        shifted,
        next_bank,
        next_combo,
    )
    assert tuple((r, c) for r, c, _ in native[8]) == tuple(pending)
    padded = np.asarray(keys + (11,) * (15 - len(keys)), np.int64)
    out = env._step(padded)
    actual = snapshot(env)
    assert env._episode_ended == dead and actual[:4] == native[:4]
    assert actual[6:8] == native[6:8]
    assert actual[8][: len(actual[8]) - bool(arrival)] == native[8]
    assert int(out.reward["attack"]) == attack and int(out.reward["clear"]) == lines
    assert [actual[1], actual[2], *actual[3]] == out.observation["pieces"].tolist()

    def raw_from(x):
        return (*x[4], *map(PIECES.index, seed_draws(x[5], 14)))[:14]

    assert raw_from(actual) == raw_from(native)
    if event:
        assert out.observation["pieces"].tolist() == event["pieces_after"]
        assert (list(actual[0]), [next_bank, next_combo, lines, attack, int(dead)]) == (
            event["board"],
            event["effect"],
        )
    expected = attack + (0 if dead else payable(next_bank)) - payable(bank)
    assert credit(attack, bank, next_bank, dead) == expected
    return (
        desc,
        effect,
        dead,
        expected,
        not any(plain),
        native[4] != actual[4] or native[5] != actual[5],
    )


def forced(snapshot, descs, expected, effects, deaths, gamma, leaf):
    board, active, hold, queue, bag, rng, bank, combo, _ = snapshot
    board = np.array(board, np.uint16)
    queue = np.array(queue, np.int32)
    bag = np.array(bag, np.int32)
    moves = np.array(descs, np.int32)
    rows = np.zeros((len(descs), 10), np.float32)
    n = force(
        board.ctypes.data,
        active,
        hold,
        queue.ctypes.data,
        bank,
        combo,
        rng,
        bag.ctypes.data,
        len(bag),
        moves.ctypes.data,
        len(descs),
        gamma,
        0.134,
        leaf,
        rows.ctypes.data,
    )
    assert n == len(descs), n
    np.testing.assert_allclose(
        rows[:, [0, 1, 2, 3, 5]],
        [(e[3], e[0], e[1], e[2], d) for e, d in zip(effects, deaths)],
    )
    np.testing.assert_allclose(rows[:, 6], np.asarray(expected) * 0.006, atol=1e-7)
    running = 0
    sums = 0
    for i, (r, d) in enumerate(zip(expected, deaths)):
        running += gamma**i * r * 0.006
        backed = running + (0 if d else gamma ** (i + 1) * leaf)
        sums += backed
        np.testing.assert_allclose(
            rows[i, 7:], [sums / (i + 1), backed, i + 1], atol=1e-6
        )


def alternate_world(env, events, i, seed):
    world = copy(env)
    for name in (
        "_board",
        "_vis_board",
        "_active_piece",
        "_next_bag",
        "_queue",
        "_scorer",
        "_random",
        "_tetrio_rng",
        "_garbage_queue",
    ):
        setattr(world, name, deepcopy(getattr(env, name)))
    shown = [events[0]["pieces_before"][0], *events[0]["pieces_before"][2:]]
    for e in events[:i]:
        used = 1 + int(e["keys"][0] == 1 and not e["pieces_before"][1])
        shown.extend(e["pieces_after"][-used:])
    phase = len(shown) % 7
    available = set(range(1, 8)) - set(shown[-phase:] if phase else ())
    kind = type(world._active_piece.piece_type)
    assert available == set(p.value for p in world._next_bag)
    world._next_bag = [kind(p) for p in sorted(available)]
    rng = Random(878191 + seed + i)
    rng.shuffle(world._next_bag)
    world._tetrio_rng._t = rng.randrange(1, 2147483647)
    counts = Counter()
    for j in range(16):
        s = snapshot(world)
        if j < 6:
            e = events[i + j]
            assert [s[1], s[2]] == e["pieces_before"][:2]
            keys = e["keys"]
            keys = keys[: keys.index(10) + 1]
        else:
            options = scalar_locks(s[0], s[1], False, RULES)
            keys = min(options.values(), key=lambda k: (len(k), k))
        desc, effect, dead, credited, pc, _ = move_step(world, s, keys)
        counts["locks"] += 1
        counts["known_physical_locks" if j < 6 else "sampled_locks"] += 1
        counts["clears"] += effect[2] > 0
        counts["deaths"] += dead
        if dead:
            break
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    configure_library(args.library)
    report = {}
    normal = core()
    pressure = pressure_environment()
    worldstats = Counter()
    for name in REPORTS:
        path = ROOT / name
        data = path.read_bytes()
        panel = json.loads(data)
        stats = Counter()
        examples = []
        pressure_spec = panel.get("pressure", {})
        for g in panel["episodes"]:
            events = g["trajectory"]
            if pressure_spec:
                env = pressure(
                    g["seed"],
                    list(
                        pressure_events(
                            g["seed"], panel.get("cap", 192), pressure_spec["chance"]
                        )
                    ),
                )
            else:
                env = normal(
                    queue_size=5,
                    max_holes=50,
                    max_steps=None,
                    max_len=15,
                    pathfinding=False,
                    seed=g["seed"] - 1,
                    idx=0,
                    use_shaping=False,
                    garbage_push_delay=1,
                )
            env._reset()
            snapshots = []
            moves = []
            pay = []
            eff = []
            deaths = []
            for i, e in enumerate(events):
                s = snapshot(env)
                assert e["pieces_before"] == [s[1], s[2], *s[3]]
                keys = e["keys"]
                keys = keys[: keys.index(10) + 1]
                desc, effect, dead, credited, pc, eager = move_step(
                    env, s, keys, e.get("pressure", {}).get("incoming", 0), e
                )
                if not pressure_spec:
                    snapshots.append(s)
                    moves.append(desc)
                    pay.append(credited)
                    eff.append(effect)
                    deaths.append(dead)
                stats["locks"] += 1
                stats["holds"] += keys[0] == 1
                stats["empty_holds"] += keys[0] == 1 and not s[2]
                stats["clear_locks"] += effect[2] > 0
                without_combo = score(effect[2], desc[-1], pc, s[6], -1)[0][2]
                stats["combo_uplift_locks"] += effect[3] > without_combo
                stats["combo_uplift"] += effect[3] - without_combo
                stats["pcs"] += pc
                stats["bank_breaks"] += s[6] >= 0 and effect[0] == -1
                stats["payable_activations"] += s[6] == 3 and effect[0] == 4
                stats["deaths"] += dead
                stats["pending_roots"] += bool(s[8])
                stats["equivalent_eager_bag_advance"] += eager
                stats["generated"] += effect[3]
                stats["total_score_ledger"] += credited
                stats["terminal_payable"] += int(
                    i == len(events) - 1 and not dead
                ) * payable(effect[0])
                if dead:
                    examples.append([g["seed"], i + 1, s[6], effect[3], credited])
                if (
                    not pressure_spec
                    and i in (20, 60, 120, 180)
                    and i + 7 < len(events)
                    and not dead
                ):
                    worldstats.update(alternate_world(env, events, i + 1, g["seed"]))
            if snapshots:
                for i, n in ((0, 8), (10, 16), (98, 12), (len(events) - 8, 8)):
                    for gamma, leaf in ((0.97, 0.052), (1.0, 0.0)):
                        sl = slice(i, i + n)
                        forced(
                            snapshots[i],
                            moves[sl],
                            pay[sl],
                            eff[sl],
                            deaths[sl],
                            gamma,
                            leaf,
                        )
                    stats["forced_multilock_paths"] += 1
        assert (
            stats["total_score_ledger"]
            == stats["generated"] + stats["terminal_payable"]
        )
        report[name] = dict(
            source_sha256=sha256(data).hexdigest(), counts=stats, deaths=examples
        )
        print(name, stats, flush=True)
    assert "tensorflow" not in sys.modules
    print("WORLD", worldstats)
    with args.output.open("x") as output:
        json.dump(dict(panels=report, hypothetical_worlds=worldstats), output)


if __name__ == "__main__":
    main()
