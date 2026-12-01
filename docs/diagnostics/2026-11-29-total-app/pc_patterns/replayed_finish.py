"""Search recorded legal placements for public, preserving finishes on new bags."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

from chain_audit import landing, score
from empirical_cycle_certificate import (
    D,
    MIRROR_PIECE,
    board_mirror,
    core,
    inputs,
    load_rollout,
    mirror_move,
    shapes_and_kicks,
    transitions,
)
from empirical_t_rate import played_piece
from pc10_early_pc5 import replay
from mcts_pc_options import lock_keys
from retro_book import revealed

PANELS = (
    "fork_projection_fresh512_08",
    "sparse_projection_192_08",
    "sparse_projection_512_08",
    "live_fork_weighted_fresh512_08",
)
EMPTY = (0,) * 40


@dataclass(frozen=True)
class Move:
    board: tuple
    keys: tuple
    lines: int
    spin: int


def catalog(rows, rules):
    atlas = defaultdict(dict)
    engine = load_rollout()
    skipped = 0
    for row in rows:
        kind = played_piece(row)
        for reflected in (False, True):
            if reflected:
                before, after = board_mirror(row.before), board_mirror(row.after)
                piece = MIRROR_PIECE[kind]
            else:
                before, after, piece = row.before, row.after, kind
            slot = atlas[before, piece]
            if reflected:
                obs = tuple(MIRROR_PIECE[p] for p in row.pieces_before)
                keys = mirror_move(engine, row, before, after, obs, rules)
                if keys is None:
                    skipped += 1
                    continue
            else:
                keys = row.keys
            base = tuple(keys[int(keys[0] == 1) :])
            pose, footprint = landing(before, piece, base, rules)
            result = list(before)
            for y, x in footprint:
                result[y] |= 1 << x
            remainder = [r for r in result if r != 1023]
            lines = 40 - len(remainder)
            assert tuple([0] * lines + remainder) == after
            spin = pose[-1] if lines else 0
            physical = after, spin
            if physical not in slot or (len(base), base) < (
                len(slot[physical].keys),
                slot[physical].keys,
            ):
                slot[physical] = Move(after, base, lines, spin)
    return {key: tuple(slot.values()) for key, slot in atlas.items()}, skipped


def finish(atlas, board, held, combo, visible, first_moves=None):
    states = {(board, held, combo): (0, 0, 0, ())}
    stock = sum(row.bit_count() for row in board)
    best = None
    for depth, active in enumerate(visible, 1):
        following = {}
        for (before, hand, streak), (credit, attack, levels, route) in states.items():
            for swap in range(1 + int(hand != active)):
                piece, next_hand = (hand, active) if swap else (active, hand)
                moves = (
                    first_moves.get(swap, ())
                    if depth == 1 and first_moves is not None
                    else atlas.get((before, piece), ())
                )
                for move in moves:
                    keys = ((1,) if swap else ()) + move.keys
                    if len(keys) > 15:
                        continue
                    (new_bank, new_combo, earned), _, _ = score(
                        move.lines, move.spin, move.board == EMPTY, 4, streak
                    )
                    if new_bank < 4:
                        continue
                    gain = earned + new_bank - 4
                    node = move.board, next_hand, new_combo
                    total = credit + gain
                    old = following.get(node)
                    if old and (old[0], old[2]) >= (total, levels + new_bank - 4):
                        continue
                    record = (
                        total,
                        attack + earned,
                        levels + new_bank - 4,
                        (
                            *route,
                            (
                                keys,
                                move.board,
                                next_hand,
                                new_combo,
                                earned,
                                new_bank - 4,
                                move.lines,
                            ),
                        ),
                    )
                    if move.board == EMPTY:
                        surplus = 10 * total - 12 * depth - 3 * stock
                        rank = (surplus, levels + new_bank - 4, -depth)
                        if surplus >= 0 and (best is None or rank > best[0]):
                            best = rank, record
                    else:
                        following[node] = record
        states = following
        if not states:
            break
    return best


def native_moves(engine, board, pieces, bank, combo):
    batch = engine.enumerate([board], [pieces], [bank], [combo])
    moves = defaultdict(list)
    for i in range(batch.offsets[0], batch.offsets[1]):
        after = tuple(map(int, batch.boards[i]))
        b, _, lines, _, dead = map(int, batch.effects[i])
        if dead or b < bank:
            continue
        keys = lock_keys(batch.keys[i])
        swap = int(keys[0] == 1)
        moves[swap].append(
            Move(after, tuple(map(int, keys[swap:])), lines, int(batch.moves[i, 4]))
        )
    return moves


def test_panel(atlas, games, env, rules, bridge, all_roots):
    engine = load_rollout()
    counts = Counter()
    evidence = []
    costs = []
    for g in games:
        events = g["trajectory"]
        seen = 0
        for i, e in enumerate(events):
            visible = e["pieces_before"]
            known = (visible[0], *visible[2:])
            if i == 0:
                seen = revealed(0, known)
            else:
                previous = events[i - 1]
                advance = 1 + int(
                    previous["keys"][0] == 1 and not previous["pieces_before"][1]
                )
                seen = revealed(seen, known[-advance:])
            if i == 0 or i + 6 > len(events):
                continue
            last = events[i - 1]
            board, bank, combo = tuple(last["board"]), *last["effect"][:2]
            active, hand, *queue = e["pieces_before"]
            if not (bank >= 4 and hand and any(board)):
                continue
            ordinary = e["decision_reason"] in ("anytime_mcts", "anytime_prior")
            if not ordinary and not all_roots:
                continue
            counts["roots"] += 1
            start = time.perf_counter()
            first = (
                native_moves(engine, board, visible, bank, combo) if bridge else None
            )
            known = (active, *queue)
            if bridge and seen.bit_count() == 1 and i + 7 <= len(events):
                singleton = seen.bit_length()
                assert singleton == e["pieces_after"][-1]
                known = (*known, singleton)
            choice = finish(atlas, board, hand, combo, known, first)
            costs.append(time.perf_counter() - start)
            if choice is None:
                continue
            rank, (credit, attack, levels, route) = choice
            counts["routes"] += 1
            counts["ordinary_routes"] += int(ordinary)
            first = route[0]
            keys_differ = (first[1], first[2], first[3], first[4], first[5]) != (
                tuple(e["board"]),
                e["pieces_after"][1],
                e["effect"][1],
                e["effect"][3],
                e["effect"][0] - bank,
            )
            counts["changed_first"] += int(keys_differ)
            end = events[i + len(route) - 1]
            stock = sum(x.bit_count() for x in end["board"])
            factual = (
                sum(t["effect"][3] for t in events[i : i + len(route)])
                + end["effect"][0]
                - bank
            )
            counts["factual_empty"] += int(not stock)
            steps = []
            b = bank
            for keys, after, hold, streak, earned, level, lines in route:
                b += level
                steps.append(
                    dict(
                        board=list(after),
                        hold=hold,
                        keys=keys,
                        effect=[b, streak, lines, earned, 0],
                    )
                )
            raw = tuple(
                [active, *queue]
                + [events[i + j]["pieces_after"][-1] for j in range(len(steps))]
            )
            assert replay(
                env,
                g["seed"],
                (raw[:6], 0, hand, bank, combo),
                raw,
                steps,
                board,
                rules,
            ) == len(steps)
            evidence.append(
                dict(
                    seed=g["seed"],
                    ordinary=ordinary,
                    lock=i + 1,
                    length=len(route),
                    attack=attack,
                    net_bank=levels,
                    margin_tenths=rank[0],
                    factual_credit=factual,
                    factual_cells=stock,
                    changed_first=keys_differ,
                    keys=[s["keys"] for s in steps],
                    adjusted_difference_tenths=10 * (credit - factual) - 3 * stock,
                )
            )
    costs.sort()
    return dict(
        counts=counts,
        certificates=evidence,
        query_ms={
            str(q): 1000 * costs[min(int(len(costs) * q), len(costs) - 1)]
            for q in (0.5, 0.95, 1.0)
        },
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--bridge", action="store_true")
    p.add_argument("--all-roots", action="store_true")
    args = p.parse_args()
    env, rules = core(), shapes_and_kicks()
    rows, cohorts = transitions(inputs(), env, rules, include_empty=True)
    atlas, skipped = catalog(rows, rules)
    out = dict(
        training=cohorts,
        bridge=args.bridge,
        all_roots=args.all_roots,
        board_piece_pairs=len(atlas),
        moves=sum(map(len, atlas.values())),
        missing_reflections=skipped,
        panels={},
    )
    seen = {seed for c in cohorts for seed in c["seeds"]}
    for name in PANELS:
        raw = (D / (name + ".json")).read_bytes()
        d = json.loads(raw)
        digest = sha256(raw).hexdigest()
        assert (
            digest
            == json.loads((D / (name + "_verified.json")).read_bytes())["source_sha256"]
        )
        assert len(d["seeds"]) == len(set(d["seeds"])) and seen.isdisjoint(d["seeds"])
        seen.update(d["seeds"])
        out["panels"][name] = dict(
            sha256=digest,
            **test_panel(atlas, d["selected"], env, rules, args.bridge, args.all_roots),
        )
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
