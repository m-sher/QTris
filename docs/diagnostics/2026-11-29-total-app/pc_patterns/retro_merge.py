"""Join native-proved layout suffixes at equal physical boards and lock counts."""

from collections import OrderedDict, defaultdict
from functools import lru_cache
from time import perf_counter

import numpy as np

from retro_book import ALL, Action, Book, COMPLETE, FORMAT, LOCKS, bit


def board_key(rows):
    bits = tuple(rows)
    if len(bits) > 40 or any(
        type(row) is not int or not 0 <= row < 1023 for row in bits
    ):
        raise ValueError("Merged graph requires valid non-full rows")
    start = next((i for i, row in enumerate(bits) if row), len(bits))
    return bits[start:]


def read_nodes(layout):
    nodes = {}
    for raw_mask, rows in layout["boards"].items():
        mask = int(raw_mask)
        if not 0 <= mask <= COMPLETE or mask in nodes:
            raise ValueError("Invalid tile subset in compiled graph")
        board = board_key(rows)
        if mask in (0, COMPLETE) and board:
            raise ValueError("Perfect-clear graph endpoints must be empty")
        nodes[mask] = (mask.bit_count(), board)
    if 0 not in nodes or COMPLETE not in nodes:
        raise ValueError("A merged layout needs both empty endpoints")
    return nodes


def checked_edge(edge, source, target):
    _, kind, used_hold, lines, base, keys = edge
    keys = tuple(keys)
    if (
        source[0] + 1 != target[0]
        or not 1 <= kind <= 7
        or used_hold not in (False, True)
        or not 0 <= lines <= 4
        or not 0 <= base <= 7
        or bool(base) != bool(lines)
        or len(keys) > 15
        or not keys
        or keys[-1] != 10
        or (keys[0] == 1) != used_hold
        or any(key not in range(2, 10) for key in keys[int(used_hold) : -1])
    ):
        raise ValueError(
            "Invalid piece, hold, score, input buffer, or depth on merged edge"
        )
    before = sum(row.bit_count() for row in source[1])
    after = sum(row.bit_count() for row in target[1])
    if after != before + 4 - 10 * lines:
        raise ValueError("Merged edge violates cell balance")
    return kind, bool(used_hold), lines, base, keys


def check_public_queue(visible, remaining, held):
    if (
        len(visible) != 6
        or any(not 1 <= piece <= 7 for piece in visible)
        or not 0 <= remaining < ALL
        or not 0 <= held <= 7
    ):
        raise ValueError("Invalid public book supply")
    phase = 7 - remaining.bit_count() if remaining else 0
    previous, current = visible[: 6 - phase], visible[6 - phase :]
    if (
        len(set(previous)) != len(previous)
        or len(set(current)) != len(current)
        or any(bit(piece) & remaining for piece in current)
    ):
        raise ValueError("Public preview conflicts with the seven-bag remainder")


class MergedBook(Book):
    """Solve merged suffixes with public draw and scoring state on each decision."""

    def __init__(self, payload, scenario_cache=256):
        if payload["format"] != FORMAT or not payload["layouts"] or scenario_cache < 0:
            raise ValueError("Invalid compiled book or scenario cache capacity")
        self.layouts = payload["layouts"]
        by_layout = [read_nodes(layout) for layout in self.layouts]
        nodes = sorted({node for layout in by_layout for node in layout.values()})
        ids = {node: i for i, node in enumerate(nodes)}
        self.nodes = tuple(nodes)
        self.roots = (ids[0, ()],)
        merged = defaultdict(dict)
        edge_count = 0
        for layout, labels in zip(self.layouts, by_layout, strict=True):
            for raw_mask, edges in layout["edges"].items():
                src = labels.get(int(raw_mask))
                if src is None:
                    raise ValueError("Merged edge has no source board")
                source = ids[src]
                for edge in edges:
                    dst = labels.get(edge[0])
                    if dst is None:
                        raise ValueError("Merged edge has no destination board")
                    target = ids[dst]
                    kind, hold, lines, base, keys = checked_edge(edge, src, dst)
                    group = merged[source, kind, hold]
                    effect = target, lines, base
                    previous = group.get(effect)
                    if previous is None or (len(keys), keys) < (
                        len(previous),
                        previous,
                    ):
                        group[effect] = keys
                    edge_count += 1
        self.edges = {
            branch: tuple(sorted(group.items())) for branch, group in merged.items()
        }
        self.choices = lru_cache(maxsize=50000)(self._choices)
        self._scenario_cache = OrderedDict()
        self._scenario_capacity = scenario_cache
        self._hits = self._misses = 0
        self._original_nodes = sum(map(len, by_layout))
        self._original_edges = edge_count

    def done(self, states):
        return self.nodes[states[0]] == (LOCKS, ())

    def _choices(self, states, active, preview0, held):
        (node,) = states
        actions = [
            Action((target,), self.nodes[target][1], keys, held, 1, rows, base)
            for (target, rows, base), keys in self.edges.get((node, active, False), ())
        ]
        if held != active:
            actions.extend(
                Action(
                    (target,),
                    self.nodes[target][1],
                    keys,
                    active,
                    1 + int(not held),
                    rows,
                    base,
                )
                for (target, rows, base), keys in self.edges.get(
                    (node, held or preview0, True), ()
                )
            )
        return tuple(actions)

    def scenario_values(
        self, states, visible, remaining, held, bank, combo, samples, salt, deadline
    ):
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("Public book budget expired")
        check_public_queue(visible, remaining, held)
        normalized = min(bank, 4)
        key = states, visible, remaining, held, normalized, combo, samples, salt
        values = self._scenario_cache.get(key)
        if values is None:
            self._misses += 1
            values = super().scenario_values(
                states,
                visible,
                remaining,
                held,
                normalized,
                combo,
                samples,
                salt,
                deadline,
            )
            if deadline is not None and perf_counter() >= deadline:
                raise TimeoutError("Public book budget expired")
            values.setflags(write=False)
            if self._scenario_capacity:
                self._scenario_cache[key] = values
                if len(self._scenario_cache) > self._scenario_capacity:
                    self._scenario_cache.popitem(last=False)
        else:
            self._hits += 1
            self._scenario_cache.move_to_end(key)
        if bank == normalized:
            return values
        return np.where(values >= 0, values + bank - normalized, -1)

    def stats(self):
        return dict(
            original_nodes=self._original_nodes,
            merged_nodes=len(self.nodes),
            original_edges=self._original_edges,
            merged_edges=sum(map(len, self.edges.values())),
            public_scenario_cache_hits=self._hits,
            public_scenario_cache_misses=self._misses,
            public_scenario_cache_entries=len(self._scenario_cache),
        )
