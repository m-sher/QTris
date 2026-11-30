"""Share graph loading and legal scalar rollout steps across PC10 diagnostics."""

import json
from random import Random

from mcts_pc_options import digest, lock_keys
from retro_book import revealed, score_lock
from retro_close import load_overlay
from retro_merge import MergedBook
from retro_transforms import load_transforms


def load_graph(book, closure, overlay):
    graph = MergedBook(json.loads(book.read_bytes()))
    load_overlay(graph, closure, digest(book))
    load_transforms(graph, overlay, digest(book), digest(closure))
    return graph


def raw_tail(root, trial, extension, domain):
    visible, mask, _, _, _ = root["public"]
    rng = Random(str((domain, root["seed"], root["lock"], trial)))
    draws = list(visible)
    pending = [p for p in range(1, 8) if mask & (1 << (p - 1))]
    rng.shuffle(pending)
    draws.extend(pending)
    while len(draws) < extension:
        bag = list(range(1, 8))
        rng.shuffle(bag)
        draws.extend(bag)
    revealed(mask, draws[6:])
    return tuple(draws)


def fallback(engine, board, visible, hold, bank, combo):
    obs = visible[0], hold, *visible[1:]
    batch = engine.enumerate([board], [obs], [bank], [combo])
    candidates = []
    for i in range(batch.offsets[0], batch.offsets[1]):
        after_bank, after_combo, _, attack, dead = map(int, batch.effects[i])
        if dead or after_bank < bank:
            continue
        keys = lock_keys(batch.keys[i].tolist())
        rank = float(batch.board_cost[i]) - 3.0 * attack - 0.6 * max(after_combo, 0)
        candidates.append((rank, len(keys), keys, i))
    if not candidates:
        return None
    _, _, keys, i = min(candidates)
    return dict(
        board=batch.boards[i].tolist(),
        keys=keys,
        effect=batch.effects[i].tolist(),
        hold=int(batch.next_pieces[i][1]),
        book=False,
    )


def step_book(action, bank, combo):
    after_bank, after_combo, attack = score_lock(bank, combo, action.lines, action.base)
    return dict(
        board=[0] * (40 - len(action.board)) + list(action.board),
        keys=action.keys,
        effect=[after_bank, after_combo, action.lines, attack, 0],
        hold=action.held,
        book=True,
    )
