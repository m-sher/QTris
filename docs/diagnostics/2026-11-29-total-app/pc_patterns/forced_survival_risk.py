"""Measure a deadline-bounded public survival certificate under zero garbage."""

import argparse
import ctypes as ct
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_audit import landing
from chosen_survival_audit import PathQuery
from mcts_pc_options import lock_keys
from revealed_survival_audit import candidates, masks, offers
from retro_book import revealed
from retro_reentry import load_rollout
from seed626_parent_death import Audit, position
from visible_survival_audit import (
    core,
    height,
    holes,
    occupies_spawn_or_height,
    place,
    real_replay,
    root,
    shapes_and_kicks,
)

DEVELOPMENT_SEED = 626294333
HORIZON = 8
BUDGET_MS = 88
MIN_DOOMED = Fraction(1, 7)
LAST_ORDER = (4, 1, 2, 3, 5, 6, 7)


def bits(choices):
    return sum(1 << (piece - 1) for piece in choices)


def probability(mask, doomed):
    return sum(
        Fraction(
            len(doomed.get(seventh, ())),
            len(offers(mask)) * len(offers(revealed(mask, [seventh]))),
        )
        for seventh in offers(mask)
    )


class GeometryQuery:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library.resolve()))
        self.host = self.lib.forced_risk_keep_c
        self.host.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            *([ct.c_int] * 5),
            ct.c_double,
            ct.c_void_p,
        ]
        self.host.restype = ct.c_int

    def keep(self, state, seventh, allowed, deadline, bound=False):
        board, shown, hold, _, _ = state
        board = np.asarray(board, dtype=np.uint16)
        raw = np.asarray((*shown, seventh), dtype=np.int32)
        seen = np.zeros(4, dtype=np.uint64)
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return dict(status=3, nodes=0, states=0, hits=0, possible=None)
        status = self.host(
            board.ctypes.data,
            raw.ctypes.data,
            len(raw),
            hold,
            bits(allowed),
            50,
            int(bound),
            remaining,
            seen.ctypes.data,
        )
        nodes, states, hits, supported = map(int, seen)
        return dict(
            status=status,
            nodes=nodes,
            states=states,
            hits=hits,
            possible=[piece for piece in allowed if bits([piece]) & supported]
            if status == 0
            else None,
        )


def witnesses(query, engine, state, mask, deadline):
    board, shown, hold, bank, combo = state
    options = candidates(engine, board, (shown[0], hold, *shown[1:]), bank, combo)
    cashes = sorted(
        (m for m in options if m["effect"][0] < bank),
        key=lambda m: (
            height(m["board"]),
            holes(m["board"]),
            len(m["keys"]),
            m["keys"],
        ),
    )
    seen = 0
    for cash in cashes:
        all_worlds = []
        for seventh in offers(mask):
            second_moves = candidates(
                engine,
                cash["board"],
                (shown[1], cash["hold"], *shown[2:], seventh),
                *cash["effect"][:2],
            )
            for second in second_moves:
                if second["effect"][0] < cash["effect"][0]:
                    continue
                branch = []
                for eighth in offers(revealed(mask, [seventh])):
                    remaining = (deadline - perf_counter()) * 1000
                    if remaining <= 0:
                        return dict(status=3, nodes=seen, cash_actions=len(cashes)), []
                    result = query.run(
                        second["board"],
                        (*shown[2:], seventh, eighth),
                        second["hold"],
                        *second["effect"][:2],
                        50,
                        2,
                        remaining,
                        4_000_000,
                    )
                    seen += result["nodes"]
                    if result["status"] == 3:
                        return dict(status=3, nodes=seen, cash_actions=len(cashes)), []
                    if result["status"] != 0:
                        break
                    branch.append(((seventh, eighth), [cash, second], result))
                else:
                    all_worlds.extend(branch)
                    break
            else:
                break
        else:
            keys = lock_keys(cash["keys"])
            serialized = np.full(15, 11, dtype=np.int64)
            serialized[: len(keys)] = keys
            return dict(
                status=0,
                keys=keys,
                emitted=serialized.tolist(),
                effect=cash["effect"],
                cash_actions=len(cashes),
                nodes=seen,
                worlds=len(all_worlds),
            ), all_worlds
    return dict(status=1, nodes=seen, cash_actions=len(cashes)), []


def timed_guard(geometry, paths, engine, state, mask):
    began = perf_counter()
    deadline = began + BUDGET_MS / 1000
    doomed = {}
    trials = []
    for seventh in offers(mask):
        legal = offers(revealed(mask, [seventh]))
        for eighth in (kind for kind in LAST_ORDER if kind in legal):
            result = geometry.keep(state, seventh, (eighth,), deadline)
            trials.append(dict(seventh=seventh, eighth=eighth, **result))
            if result["status"] != 0:
                break
            if not result["possible"]:
                doomed.setdefault(seventh, []).append(eighth)
            if probability(mask, doomed) >= MIN_DOOMED:
                break
        if result["status"] != 0 or probability(mask, doomed) >= MIN_DOOMED:
            break
    lower = probability(mask, doomed)
    positive, scenarios = (
        witnesses(paths, engine, state, mask, deadline)
        if lower >= MIN_DOOMED
        else (None, [])
    )
    ms = (perf_counter() - began) * 1000
    return dict(
        ms=ms,
        trials=trials,
        doomed_probability=float(lower),
        positive=positive,
        activates=bool(ms <= BUDGET_MS and positive and positive["status"] == 0),
    ), scenarios


def checked_routes(env, rules, game, state, mask, routes):
    checked = []
    for draws, prefix, proof in routes:
        board, shown, hold, bank, combo = state
        tape = [*shown, *draws]
        remainder = revealed(mask, draws)
        while len(tape) < len(shown) + HORIZON:
            draw = offers(remainder)[0]
            remainder = revealed(remainder, [draw])
            tape.append(draw)

        active_env = env(
            queue_size=5,
            max_holes=50,
            max_steps=None,
            max_len=15,
            pathfinding=False,
            seed=game["seed"] - 1,
            idx=0,
            use_shaping=False,
        )
        active_env._reset()
        piece_type = type(active_env._hold_piece)
        columns = 1 << np.arange(10)
        occupancy = np.asarray(board, dtype=np.uint16)[:, None] & columns != 0
        active_env._board[:] = active_env._vis_board[:] = occupancy
        active_env._active_piece = active_env._spawn_piece(piece_type(tape[0]))
        active_env._hold_piece = piece_type(hold)
        active_env._queue = [piece_type(k) for k in tape[1:6]]
        active_env._next_bag = [piece_type(k) for k in tape[6:]]
        active_env._scorer._b2b, active_env._scorer._combo = bank, combo

        route = list(prefix)
        boards, effects, keys, holds = proof["route"]
        route.extend(
            dict(board=b, effect=e, keys=k, hold=h)
            for b, e, k, h in zip(boards, effects, keys, holds, strict=True)
        )
        ledger = []
        for i, step in enumerate(route):
            keys = lock_keys(step["keys"])
            swap = keys[0] == 1
            old_bank = bank
            kind = hold if swap else tape[i]
            pose, packed = landing(board, kind, keys[swap:], rules)
            board, (bank, combo, clears, attack) = place(
                board, packed, pose[-1], bank, combo
            )
            if swap:
                hold = tape[i]
            assert (bank < old_bank) == (i == 0)
            assert not occupies_spawn_or_height(board) and holes(board) <= 50
            assert list(board) == step["board"] and hold == step["hold"]
            assert [bank, combo, clears, attack, 0] == step["effect"]
            padded = np.full(15, 11, dtype=np.int64)
            padded[: len(keys)] = keys
            observation = active_env._step(padded)
            assert not active_env._episode_ended
            assert ((active_env._board != 0) @ columns).tolist() == list(board)
            assert int(observation.reward["clear"]) == clears
            assert int(observation.reward["attack"]) == attack
            assert observation.observation["b2b_combo_garbage"].tolist() == [
                bank,
                combo,
                0,
            ]
            assert observation.observation["pieces"].tolist() == [
                tape[i + 1],
                hold,
                *tape[i + 2 : i + 7],
            ]
            ledger.append(
                dict(
                    keys=keys,
                    effect=step["effect"],
                    height=height(board),
                    holes=holes(board),
                )
            )
        checked.append(dict(reveals=draws, route=ledger))
    return checked


def audit_root(geometry, paths, engine, env, rules, game, i, mask):
    state = root(game, i)
    warm = []
    for _ in range(3):
        measured, paths_built = timed_guard(geometry, paths, engine, state, mask)
        if measured["activates"]:
            measured["branches"] = checked_routes(
                env, rules, game, state, mask, paths_built
            )
        warm.append(measured)

    began = perf_counter()
    cash, scenarios = witnesses(paths, engine, state, mask, began + BUDGET_MS / 1000)
    cash["ms"] = (perf_counter() - began) * 1000
    if scenarios:
        cash["branches"] = checked_routes(env, rules, game, state, mask, scenarios)

    exhaustive = []
    doomed = {}
    for seventh in offers(mask):
        allowed = offers(revealed(mask, [seventh]))
        began = perf_counter()
        result = geometry.keep(state, seventh, allowed, began + 3)
        exhaustive.append(
            dict(
                seventh=seventh,
                allowed=allowed,
                ms=1000 * (perf_counter() - began),
                **result,
            )
        )
        if result["status"] == 0:
            doomed[seventh] = sorted(set(allowed) - set(result["possible"]))
    lower = probability(mask, doomed)
    assert all(trial["doomed_probability"] <= float(lower) for trial in warm) or any(
        item["status"] == 3 for item in exhaustive
    )
    fact = game["trajectory"][i : i + HORIZON]
    observed_alive_and_preserves = (
        len(fact) == HORIZON
        and not any(e["effect"][-1] for e in fact)
        and all(
            later["effect"][0] >= earlier["effect"][0]
            for earlier, later in zip((game["trajectory"][i - 1], *fact), fact)
        )
    )
    return dict(
        seed=game["seed"],
        lock=i + 1,
        source_death=game["own_death"],
        hold=state[2],
        shown=state[1],
        bank=state[3],
        height=height(state[0]),
        mask=mask,
        controls=warm,
        cash_only=cash,
        joint_search=exhaustive,
        hindsight_doomed_lower=float(lower),
        factual_h8_preserving=observed_alive_and_preserves,
    )


def check_report(geometry, reference, report, games, caps):
    library = geometry.lib.forced_risk_move_parity_c
    library.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    library.restype = ct.c_int
    checked = 0
    for game in games.values():
        for i in range(1, game["locks"], 3):
            board, shown, hold, _, _ = root(game, i)
            if not hold:
                continue
            data = np.asarray(board, dtype=np.uint16)
            moves = library(data.ctypes.data, shown[0], hold)
            assert moves >= 0
            checked += moves

    matched = []
    controls = [r for r in report["rows"] if r["seed"] != DEVELOPMENT_SEED]
    for row in [
        *controls[::6],
        *(r for r in controls if any(t["activates"] for t in r["controls"])),
    ]:
        game = games[row["seed"]]
        index = row["lock"] - 1
        state = root(game, index)
        item = next((item for item in row["joint_search"] if item["status"] == 0), None)
        if item is None:
            continue
        seventh, last = item["seventh"], item["allowed"][0]
        result = reference.exact(position(state), (*state[1], seventh, last), True)
        if result["status"] in (0, 1):
            assert (result["status"] == 0) == (last in item["possible"])
        matched.append(
            dict(
                seed=game["seed"],
                lock=index + 1,
                draws=[seventh, last],
                status=result["status"],
                nodes=result["nodes"],
            )
        )

    raw = []
    for row in controls:
        if not any(t["activates"] for t in row["controls"]):
            continue
        game = games[row["seed"]]
        i = row["lock"] - 1
        left = caps[row["seed"]] - i
        continuation = game["trajectory"][i:]
        kept = all(
            after["effect"][0] >= before["effect"][0] and not after["effect"][-1]
            for before, after in zip(
                (game["trajectory"][i - 1], *continuation), continuation
            )
        )
        state = root(game, i)
        final_visible = (
            reference.query.run(
                state[0], state[1][:left], *state[2:], 50, 2, 1500, 1_000_000
            )
            if 0 < left <= len(state[1])
            else None
        )
        actual_keys = lock_keys(continuation[0]["keys"])
        duplicate = all(
            lock_keys(t["positive"]["keys"]) == actual_keys
            for t in row["controls"]
            if t["activates"]
        )
        raw.append(
            dict(
                seed=game["seed"],
                lock=i + 1,
                locks_to_cap=left,
                cap_allows_h8=left >= HORIZON,
                original_reason=continuation[0]["decision_reason"],
                original_first_effect=continuation[0]["effect"],
                same_first_keys=duplicate,
                cap_preserving_result=(
                    {k: v for k, v in final_visible.items() if k != "route"}
                    if final_visible is not None
                    else None
                ),
                factual_preserves_to_cap=bool(kept and len(continuation) == left),
                timed_trials_activated=sum(t["activates"] for t in row["controls"]),
            )
        )
    return dict(
        parity_moves=checked, reference_control_worlds=matched, raw_activations=raw
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("geometry_library", type=Path)
    parser.add_argument("reference_library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-report", type=Path)
    args = parser.parse_args()
    source = args.development.read_bytes()
    controls = args.controls.read_bytes()
    geometry, paths, engine = (
        GeometryQuery(args.geometry_library),
        PathQuery(args.reference_library),
        load_rollout(),
    )
    env, rules = core(), shapes_and_kicks()
    target = next(
        g for g in json.loads(source)["selected"] if g["seed"] == DEVELOPMENT_SEED
    )
    control_data = json.loads(controls)
    games = control_data["puct_15"]
    assert DEVELOPMENT_SEED not in {g["seed"] for g in games}
    control_roots = [
        (game, i, mask)
        for game in games
        for i, mask in enumerate(masks(game["trajectory"]))
        if i > 0
        and game["trajectory"][i]["pieces_before"][1]
        and height(game["trajectory"][i - 1]["board"]) >= 22
        and game["trajectory"][i - 1]["effect"][0] >= 4
    ]
    reference = Audit(args.reference_library)
    chosen_games = [
        target,
        *(g for g in games if any(g is row[0] for row in control_roots)),
    ]
    if args.verify_report:
        raw = args.verify_report.read_bytes()
        report = json.loads(raw)
        assert report["development_sha256"] == sha256(source).hexdigest()
        assert report["control_sha256"] == sha256(controls).hexdigest()
        result = check_report(
            geometry,
            reference,
            report,
            {g["seed"]: g for g in chosen_games},
            {g["seed"]: control_data["cap"] for g in games},
        )
        result["source_sha256"] = sha256(raw).hexdigest()
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
        return
    for game in [
        target,
        *(g for g in games if any(g is row[0] for row in control_roots)),
    ]:
        real_replay(game, game["locks"], [], rules, env, legal=False)
    target_masks = list(masks(target["trajectory"]))
    state = root(target, 125)
    (seventh,) = offers(target_masks[125])
    geometry.keep(state, seventh, (1,), perf_counter() + 0.1)
    comparisons = []
    for last in offers(revealed(target_masks[125], [seventh])):
        start = perf_counter()
        result = reference.exact(position(state), (*state[1], seventh, last), True)
        baseline = dict(
            status=result["status"],
            nodes=result["nodes"],
            ms=1000 * (perf_counter() - start),
        )
        results = []
        for bound in (False, True):
            start = perf_counter()
            result = geometry.keep(state, seventh, (last,), start + 3, bound)
            result["ms"] = 1000 * (perf_counter() - start)
            result["pose_bound"] = bound
            if result["status"] == 0 and baseline["status"] in (0, 1):
                assert bool(result["possible"]) == (baseline["status"] == 0)
            results.append(result)
        comparisons.append(dict(last=last, reference=baseline, geometry=results))
    records = []
    for game, i, mask in [
        (target, lock - 1, target_masks[lock - 1]) for lock in (125, 126, 127, 128)
    ] + control_roots:
        row = audit_root(geometry, paths, engine, env, rules, game, i, mask)
        records.append(row)
        print(
            row["seed"],
            row["lock"],
            row["hindsight_doomed_lower"],
            [r["activates"] for r in row["controls"]],
            row["cash_only"]["status"],
            round(row["cash_only"]["ms"], 2),
            flush=True,
        )
    args.output.write_text(
        json.dumps(
            dict(
                development_sha256=sha256(source).hexdigest(),
                control_sha256=sha256(controls).hexdigest(),
                budget_ms=BUDGET_MS,
                threshold=float(MIN_DOOMED),
                comparison=comparisons,
                rows=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
