"""Search legal moves between occupied layouts from timed runs on the same reset tape."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from timed_trace_envelope import GROUPS, ledger_sources, timed_lock


def layouts(entries, cap, raw, scalar):
    records = [defaultdict(dict) for _ in range(cap)]
    board_at_end = set()
    for _, _, game in entries:
        board = (0,) * 40
        cursor, hold, bank = 0, 0, -1
        for n, e in enumerate(game["trajectory"][:cap]):
            keys = timed_lock(game, n, bank)
            if keys is None:
                break
            b, _, lines, _, _ = e["effect"]
            state = (board, cursor, hold)
            a = e["pieces_before"]
            assert a == [raw[cursor], hold, *raw[cursor + 1 : cursor + 6]]
            keys = tuple(keys)
            used = keys[0] == 1
            placed = hold or raw[cursor + 1] if used else raw[cursor]
            after, cleared, spin = scalar(board, placed, keys)
            assert after == tuple(e["board"]) and cleared == lines
            cursor += 1 + int(used and not hold)
            hold = a[0] if used else hold
            assert e["pieces_after"] == [
                raw[cursor],
                hold,
                *raw[cursor + 1 : cursor + 6],
            ]
            new = (after, cursor, hold)
            records[n][state].setdefault((new, lines, spin), keys)
            if n == cap - 1:
                board_at_end.add(new)
            board, bank = after, b
    return records, board_at_end


def joined(layer, targets, raw, engine):
    from mcts_pc_options import lock_keys

    states = list(layer)
    cached = {
        (np.asarray(b, dtype=np.uint16).tobytes(), c, h): (b, c, h)
        for b, c, h in targets
    }
    board = [s[0] for s in states]
    supply = [(raw[c], h, *raw[c + 1 : c + 6]) for _, c, h in states]
    batch = engine.enumerate(board, supply, [4] * len(states), [-1] * len(states))
    result = {}
    counters = Counter()
    for i, state in enumerate(states):
        found = {}
        _, cursor, hold = state
        for j in range(batch.offsets[i], batch.offsets[i + 1]):
            if batch.effects[j, 4]:
                continue
            used = int(batch.keys[j, 0] == 1)
            new = cached.get(
                (
                    batch.boards[j].tobytes(),
                    cursor + 1 + int(used and not hold),
                    int(batch.next_pieces[j, 1]),
                )
            )
            if new is None:
                continue
            edge = (new, int(batch.effects[j, 2]), int(batch.moves[j, -1]))
            found.setdefault(edge, tuple(lock_keys(batch.keys[j].tolist())))
        arc = {edge: (keys, False) for edge, keys in layer[state].items()}
        counters["recorded"] += len(arc)
        counters["native_missing_recorded"] += sum(e not in found for e in arc)
        played_layouts = {e[0] for e in arc}
        novel_layouts = set()
        for edge, keys in found.items():
            if edge not in arc:
                arc[edge] = (keys, True)
                counters["new_edges"] += 1
                target, lines, _ = edge
                if target not in played_layouts:
                    novel_layouts.add(target)
                elif lines:
                    counters["new_spin_same_scoring_layout"] += 1
                else:
                    counters["new_spin_same_nonclear_layout"] += 1
        counters["new_layout_pairs"] += len(novel_layouts)
        result[state] = arc
    return result, counters


def envelope(collection, include_native):
    from chain_audit import payable, score

    start = ((0,) * 40, 0, 0)
    active = {(start, -1, -1): 0}
    history = []
    for layer in collection:
        following, prev = {}, {}
        for (state, bank, combo), value in active.items():
            for (end, lines, spin), (keys, novel) in layer.get(state, {}).items():
                if novel and not include_native:
                    continue
                (nb, nc, attack), _, _ = score(
                    lines, spin, lines and not any(end[0]), bank, combo
                )
                if nb < bank:
                    continue
                v = value + attack + payable(nb) - payable(bank)
                key = (end, min(nb, 4), nc)
                if key not in following or following[key] < v:
                    following[key] = v
                    prev[key] = ((state, bank, combo), keys, novel)
        active = following
        history.append(prev)
    end = max(active, key=active.get)
    score_total = active[end]
    path = []
    for row in reversed(history):
        previous, keys, novel = row[end]
        path.append((keys, novel, end[0]))
        end = previous
    return score_total, path[::-1]


def verify(raw, path, scalar):
    from chain_audit import payable, score
    from public_pressure_verify import holes, occupies_spawn_or_height

    board = (0,) * 40
    cursor, hold, bank, combo, attacks, pcs = 0, 0, -1, -1, 0, 0
    moves = []
    for keys, new, target in path:
        used = keys[0] == 1
        piece = (hold or raw[cursor + 1]) if used else raw[cursor]
        after, lines, spin = scalar(board, piece, keys)
        pc = bool(lines and not any(after))
        (nb, combo, attack), _, _ = score(lines, spin, pc, bank, combo)
        assert nb >= bank and not occupies_spawn_or_height(after) and holes(after) <= 50
        cursor, hold = (
            cursor + 1 + int(used and not hold),
            raw[cursor] if used else hold,
        )
        assert target == (after, cursor, hold)
        attacks += attack
        pcs += pc
        board, bank = after, nb
        moves.append(dict(keys=keys, new=new))
    return dict(
        attack=attacks,
        bank=payable(bank),
        pcs=pcs,
        novel_locks=[i + 1 for i, m in enumerate(moves) if m["new"]],
        path=moves,
    )


def main():
    from chain_audit import PIECES, seed_draws, shapes_and_kicks
    from public_pressure_verify import move_board
    from retro_reentry import load_rollout

    p = ArgumentParser(description=__doc__)
    p.add_argument("envelope", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose fresh output")
    source_bytes = args.envelope.read_bytes()
    src = json.loads(source_bytes)
    games, _ = ledger_sources(sources=src["sources"])
    rules = shapes_and_kicks()
    engine = load_rollout()

    @lru_cache(maxsize=65536)
    def scalar(board, piece, keys):
        after, lines, spin, _ = move_board(board, piece, piece, keys, rules)
        return tuple(after), lines, spin

    out = dict(source_sha256=sha256(source_bytes).hexdigest(), games=[])
    for (group, seed), entries in games.items():
        cap = GROUPS[group][2]
        raw = tuple(PIECES.index(t) for t in seed_draws(seed, cap + 10))
        layers, terminal = layouts(entries, cap, raw, scalar)
        links = []
        counts = Counter()
        for i, layer in enumerate(layers):
            following = layers[i + 1] if i + 1 < cap else terminal
            added, c = joined(layer, following, raw, engine)
            links.append(added)
            counts.update(c)
        frozen = next(x["envelope"] for x in src["groups"][group] if x["seed"] == seed)
        aliases, oldpath = envelope(links, False)
        best, path = envelope(links, True)
        saved = verify(raw, path, scalar)
        prior = verify(raw, oldpath, scalar)
        assert sum(saved[k] for k in ("attack", "bank")) == best >= aliases >= frozen
        assert prior["attack"] + prior["bank"] == aliases
        out["games"].append(
            dict(
                group=group,
                seed=seed,
                cap=cap,
                counts=counts,
                frozen=frozen,
                relaxed=aliases,
                joined=best,
                **saved,
            )
        )
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        tmp.replace(args.output)
        print(group, seed, frozen, aliases, best, counts, flush=True)


if __name__ == "__main__":
    main()
