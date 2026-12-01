"""Audit the first fatal decision along the selected zero-garbage trajectory."""

import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chosen_survival_audit import PathQuery, replay_witness
from mcts_pc_options import lock_keys
from revealed_survival_audit import checked_branch, masks, offers, trim
from retro_book import revealed
from visible_survival_audit import (
    Native,
    core,
    height,
    holes,
    occupies_spawn_or_height,
    place,
    real_replay,
    root,
    scalar_locks,
    shapes_and_kicks,
)

SEED = 626294333
EXHAUSTED = 1
LIMIT = 3


def signature(move):
    return tuple(move["board"]), move["hold"], tuple(move["effect"])


def archived(event):
    return dict(
        board=event["board"],
        hold=event["pieces_after"][1],
        effect=event["effect"],
        keys=lock_keys(event["keys"]),
    )


def position(state):
    board, _, held, bank, combo = state
    return board, held, bank, combo


def after(move):
    return tuple(move["board"]), move["hold"], *move["effect"][:2]


def geometry(board):
    return dict(
        height=height(board),
        holes=holes(board),
        cells=sum(row.bit_count() for row in board),
    )


def describe_path(keys, replay):
    return dict(
        keys=[lock_keys(key) for key in keys],
        effects=[step["effect"] for step in replay],
        heights=[step["height"] for step in replay],
        holes=[step["holes"] for step in replay],
        rows=sum(step["effect"][2] for step in replay),
        realized=sum(step["effect"][3] for step in replay),
        breaks=sum(step["break_bank"] for step in replay),
        end_bank=replay[-1]["effect"][0],
    )


class Audit:
    def __init__(self, library):
        self.query = PathQuery(library)
        self.native = Native(library)
        self.rules = shapes_and_kicks()
        self.environment = core()
        self.compared = Counter()

    @cache
    def moves(self, pos, active):
        board, held, bank, combo = pos
        assert held
        choices = {}
        for swap, piece, next_hold in ((False, active, held), (True, held, active)):
            if swap and held == active:
                continue
            scalar = scalar_locks(board, piece, swap, self.rules)
            assert self.native.locks(board, piece, swap, self.rules) == scalar.keys()
            self.compared["board_piece_swap"] += 1
            self.compared["footprint_spin"] += len(scalar)
            for (cells, spin), keys in scalar.items():
                final, effect = place(board, cells, spin, bank, combo)
                death = occupies_spawn_or_height(final) or holes(final) > 50
                move = dict(board=final, hold=next_hold, effect=(*effect, int(death)))
                choices.setdefault(
                    signature(move), dict(move, keys=keys, effect=list(move["effect"]))
                )
        return sorted(
            choices.values(),
            key=lambda m: (
                height(m["board"]),
                holes(m["board"]),
                -m["effect"][2],
                len(m["keys"]),
                m["keys"],
            ),
        )

    def exact(self, pos, tape, keep, first=None):
        deadline = perf_counter() + 30
        nodes = 0
        restricted_holes = 50 if keep else 400

        @cache
        def solve(pos, raw, forced=None):
            nonlocal nodes
            remaining_ms = 1000 * (deadline - perf_counter())
            if remaining_ms <= 0:
                return LIMIT, None
            if len(raw) <= 7 and forced is None:
                board, hold, bank, combo = pos
                result = self.query.run(
                    board,
                    raw,
                    hold,
                    bank,
                    combo,
                    restricted_holes,
                    2 if keep else 0,
                    min(5000, remaining_ms),
                    4_000_000,
                )
                nodes += result["nodes"]
                if result["status"] == 0:
                    return 0, tuple(lock_keys(k) for k in result["route"][2])
                return result["status"], None
            uncertain = False
            found_forced = False
            for move in self.moves(pos, raw[0]):
                if forced is not None and signature(move) != forced:
                    continue
                found_forced = True
                if move["effect"][-1] or (keep and move["effect"][0] < pos[2]):
                    continue
                status, keys = solve(after(move), raw[1:])
                if status == 0:
                    return 0, (move["keys"], *keys)
                uncertain |= status != EXHAUSTED
            assert forced is None or found_forced
            return LIMIT if uncertain else EXHAUSTED, None

        status, keys = solve(pos, tape, signature(first) if first else None)
        return dict(status=status, nodes=nodes, keys=keys)

    def public_after(self, pos, shown, mask, beyond):
        deadline = perf_counter() + 30
        nodes = 0

        @cache
        def solve(pos, raw, mask, unseen):
            nonlocal nodes
            remaining_ms = 1000 * (deadline - perf_counter())
            if remaining_ms <= 0:
                return LIMIT, ()
            if unseen == 0:
                board, hold, bank, combo = pos
                result = self.query.run(
                    board,
                    raw,
                    hold,
                    bank,
                    combo,
                    50,
                    2,
                    min(5000, remaining_ms),
                    4_000_000,
                )
                nodes += result["nodes"]
                return result["status"], (((), (), result),) if result[
                    "status"
                ] == 0 else ()
            uncertain = False
            for move in self.moves(pos, raw[0]):
                if move["effect"][-1] or move["effect"][0] < pos[2]:
                    continue
                status, branches = draw(after(move), raw[1:], mask, unseen)
                if status == 0:
                    return 0, tuple(
                        (draws, (move, *prefix), result)
                        for draws, prefix, result in branches
                    )
                uncertain |= status != EXHAUSTED
            return LIMIT if uncertain else EXHAUSTED, ()

        def draw(pos, raw, mask, unseen):
            branches = []
            failure = False
            for item in offers(mask):
                status, children = solve(
                    pos, (*raw, item), revealed(mask, [item]), unseen - 1
                )
                if status == EXHAUSTED:
                    return EXHAUSTED, ()
                failure |= status != 0
                branches.extend(
                    ((item, *draws), prefix, result)
                    for draws, prefix, result in children
                )
            return (LIMIT, ()) if failure else (0, tuple(branches))

        start = perf_counter()
        status, branches = draw(pos, shown, mask, beyond)
        return dict(
            status=status, nodes=nodes, ms=(perf_counter() - start) * 1000
        ), branches

    def replay(self, game, i, keys):
        return describe_path(
            keys, real_replay(game, i, keys, self.rules, self.environment)
        )

    def state_record(self, game, i, mask):
        board, shown, held, bank, combo = root(game, i)
        return dict(
            lock=i + 1,
            shown=shown,
            held=held,
            bank=bank,
            combo=combo,
            mask=mask,
            **geometry(board),
        )

    def public_preserving_suffix(self, game, i, mask, first, n_new):
        state = root(game, i)
        proof, routes = self.public_after(after(first), state[1][1:], mask, n_new)
        proof["branches"] = [
            checked_branch(
                self.environment,
                self.rules,
                SEED,
                state,
                mask,
                draws,
                [first, *prefix],
                result,
            )
            for draws, prefix, result in routes
        ]
        proof["keys"] = first["keys"]
        proof["first_effect"] = first["effect"]
        return proof


def public_choice(audit, game, i, mask):
    state = root(game, i)
    board, shown, _, bank, _ = state
    played = archived(game["trajectory"][i])
    assert len(board) == 40 and len(shown) == 6
    rows = []
    for first in audit.moves(position(state), shown[0]):
        if first["effect"][-1]:
            continue
        row = dict(
            keys=first["keys"],
            factual=signature(first) == signature(played),
            preserves=first["effect"][0] >= bank,
            branches=[],
        )
        for item in offers(mask):
            after_board, held, new_bank, combo = after(first)
            result = audit.query.run(
                after_board,
                (*shown[1:], item),
                held,
                new_bank,
                combo,
                400,
                0,
                5000,
                4_000_000,
            )
            record = dict(draw=item, **trim(result))
            if result["status"] == 0:
                legal_result = audit.query.run(
                    after_board,
                    (*shown[1:], item),
                    held,
                    new_bank,
                    combo,
                    50,
                    0,
                    5000,
                    4_000_000,
                )
                record["legal_status"] = legal_result["status"]
                if legal_result["status"] == 0:
                    record["legal_witness"] = checked_branch(
                        audit.environment,
                        audit.rules,
                        SEED,
                        state,
                        mask,
                        [item],
                        [first],
                        legal_result,
                    )
            row["branches"].append(record)
        rows.append(row)
    assert sum(row["factual"] for row in rows) == 1
    return {**audit.state_record(game, i, mask), "actions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source = args.source.read_bytes()
    report = json.loads(source)
    games = {
        name: next(game for game in report[name] if game["seed"] == SEED)
        for name in ("selected", "paired_fit")
    }
    audit = Audit(args.library)
    for game in games.values():
        assert game["locks"] == len(game["trajectory"])
        real_replay(
            game, game["locks"], [], audit.rules, audit.environment, legal=False
        )
    parent, weighted = games.values()
    first_i = next(
        i
        for i, (a, b) in enumerate(zip(parent["trajectory"], weighted["trajectory"]))
        if (a["pieces_after"], signature(archived(a)))
        != (b["pieces_after"], signature(archived(b)))
    )
    assert root(parent, first_i) == root(weighted, first_i)
    mask_by_lock = list(masks(parent["trajectory"]))
    evidence = dict(
        seed=SEED,
        source=str(args.source),
        sha256=sha256(source).hexdigest(),
        first_difference=audit.state_record(parent, first_i, mask_by_lock[first_i]),
        trajectories={},
    )
    for name, game in games.items():
        event = game["trajectory"][first_i]
        first = archived(event)
        assert not first["effect"][-1]
        shown = root(game, first_i)[1]
        board, held, bank, combo = after(first)
        result = audit.query.run(
            board, shown[1:], held, bank, combo, 50, 2, 5000, 4_000_000
        )
        replay_witness(
            result, game, first_i, audit.rules, audit.environment, (first["keys"],)
        )
        evidence["first_difference"][name] = dict(
            keys=first["keys"],
            effect=first["effect"],
            **geometry(board),
            reason=event["decision_reason"],
            preserving_h6=trim(result),
        )
        trace = game["trajectory"]
        evidence["trajectories"][name] = {
            field: game[field]
            for field in (
                "locks",
                "stop_reason",
                "own_death",
                "breaks",
                "misses",
                "realized_attack",
                "terminal_bank",
                "cashable_terminal_surge_potential",
            )
        }
        evidence["trajectories"][name]["checkpoints"] = [
            dict(lock=i + 1, effect=trace[i]["effect"], **geometry(trace[i]["board"]))
            for i in (
                31,
                32,
                98,
                102,
                107,
                123,
                124,
                125,
                126,
                127,
                128,
                129,
                130,
                131,
                132,
            )
        ]
    terminal_i = parent["locks"] - 1
    terminal = root(parent, terminal_i)
    evidence["terminal_actions"] = [
        dict(
            keys=move["keys"],
            held=move["hold"],
            effect=move["effect"],
            spawn_or_height=occupies_spawn_or_height(move["board"]),
            **geometry(move["board"]),
        )
        for move in audit.moves(position(terminal), terminal[1][0])
    ]
    assert all(action["effect"][-1] for action in evidence["terminal_actions"])

    public_i = terminal_i - 5
    visible = root(parent, public_i)
    evidence["visible_failure"] = audit.state_record(
        parent, public_i, mask_by_lock[public_i]
    )
    evidence["visible_failure"]["searches"] = [
        dict(
            holes_limit=limit,
            preserve=bool(keep),
            **trim(audit.query.run(*visible, limit, keep, 5000, 4_000_000)),
        )
        for limit, keep in ((50, 2), (50, 0), (400, 0))
    ]
    evidence["previous_reveals"] = public_choice(
        audit, parent, public_i - 1, mask_by_lock[public_i - 1]
    )
    tape_results = []
    for i in range(public_i - 1, public_i - 4, -1):
        state = root(parent, i)
        tape = tuple(event["pieces_before"][0] for event in parent["trajectory"][i:])
        entry = {**audit.state_record(parent, i, mask_by_lock[i]), "tape": tape}
        for label, keep, first in (
            ("factual_first_unrestricted", False, archived(parent["trajectory"][i])),
            ("unrestricted", False, None),
            ("preserve_all", True, None),
            ("factual_first_preserve_all", True, archived(parent["trajectory"][i])),
        ):
            result = audit.exact(position(state), tape, keep, first=first)
            if result["keys"]:
                result["real_key_replay"] = audit.replay(parent, i, result["keys"])
                assert not keep or result["real_key_replay"]["breaks"] == 0
            entry[label] = result
        tape_results.append(entry)
    evidence["actual_tape"] = tape_results

    modest_i = 123
    state = root(parent, modest_i)
    shown = state[1]
    modest = audit.query.run(
        *state, 50, 2, 75, 125_000, min_rows=1, max_final_height=height(state[0])
    )
    replay_witness(modest, parent, modest_i, audit.rules, audit.environment)
    evidence["modest_public_setup"] = {
        **audit.state_record(parent, modest_i, mask_by_lock[modest_i]),
        "search": trim(modest),
    }
    if modest["status"] == 0:
        row = evidence["modest_public_setup"]
        row["alternative"] = audit.replay(parent, modest_i, modest["route"][2])
        known = [
            event["keys"]
            for event in parent["trajectory"][modest_i : modest_i + len(shown)]
        ]
        row["factual"] = audit.replay(parent, modest_i, known)
        boards, effects, keys, holds = modest["route"]
        next_i = modest_i + len(shown)
        next_shown = root(weighted, next_i)[1]
        assert next_shown == root(parent, next_i)[1]
        next_state = boards[-1], next_shown, holds[-1], *effects[-1][:2]
        row["next_public_preview"] = next_shown
        row["next_public_searches"] = []
        for min_rows in (0, 1):
            followup = audit.query.run(
                *next_state,
                50,
                2,
                1500,
                1_000_000,
                min_rows=min_rows,
            )
            result = dict(min_rows=min_rows, **trim(followup))
            if followup["status"] == 0:
                combined = [*keys, *followup["route"][2]]
                replay = real_replay(
                    parent, modest_i, combined, audit.rules, audit.environment
                )
                assert [
                    (r["board"], r["effect"], r["hold"]) for r in replay[len(keys) :]
                ] == list(
                    zip(
                        followup["route"][0],
                        followup["route"][1],
                        followup["route"][3],
                        strict=True,
                    )
                )
                result["real_key_replay"] = describe_path(combined, replay)
            row["next_public_searches"].append(result)

    i = 124
    attempt = tape_results[-1]["preserve_all"]
    evidence["public_adaptive"] = []
    if attempt["keys"]:
        state = root(parent, i)
        for label, keys in (
            ("actual_tape_preserving", attempt["keys"][0]),
            ("factual", lock_keys(parent["trajectory"][i]["keys"])),
        ):
            trace_move = real_replay(parent, i, [keys], audit.rules, audit.environment)[
                0
            ]
            move = dict(trace_move, keys=keys)
            record = audit.public_preserving_suffix(parent, i, mask_by_lock[i], move, 3)
            evidence["public_adaptive"].append(dict(action=label, **record))

    cash_i = 125
    cash_keys = tape_results[1]["unrestricted"]["keys"][0]
    cash_move = real_replay(
        parent, cash_i, [cash_keys], audit.rules, audit.environment
    )[0]
    cash_move["keys"] = cash_keys
    evidence["public_cash"] = audit.public_preserving_suffix(
        parent, cash_i, mask_by_lock[cash_i], cash_move, 2
    )

    evidence["independent_first_lock_parity"] = audit.compared
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
