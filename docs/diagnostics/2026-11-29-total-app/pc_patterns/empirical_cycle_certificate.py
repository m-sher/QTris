"""Certify the maximum sustained credit in a graph of recorded placements."""

from argparse import ArgumentParser
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from chain_audit import payable, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core
from mcts_pc_options import independent_step, lock_keys
from pc10_early_pc5 import replay
from retro_reentry import load_rollout

D = Path(__file__).resolve().parent.parent
MODES = (
    "oriented_geometry",
    "geometry",
    "geometry_combo",
    "geometry_hold",
    "geometry_combo_hold",
)
MIRROR_ROW = tuple(int(f"{row:010b}"[::-1], 2) for row in range(1024))
MIRROR_PIECE = (0, 1, 3, 2, 4, 7, 6, 5)


@dataclass(frozen=True)
class Transition:
    seed: int
    lock: int
    before: tuple
    after: tuple
    pieces_before: tuple
    pieces_after: tuple
    bank: int
    combo: int
    effect: tuple
    keys: tuple

    @property
    def credit(self):
        return self.effect[3] + payable(self.effect[0]) - payable(self.bank)

    @property
    def perfect_clear(self):
        return bool(self.effect[2] and not any(self.after))


def inputs():
    short = json.loads(
        (D / "public_finish_retile_closed2649_pooled16_verified.json").read_bytes()
    )["inputs"]
    long = json.loads(
        (D / "public_finish_retile_closed2649_long512_08_verified.json").read_bytes()
    )["reports"][1]
    for cohort, identity in (
        ("dev08", short["actual"]),
        ("rep08", short["other_actual"]),
        ("long512_08", long["sha256"]),
    ):
        yield D / f"public_finish_retile_closed2649_{cohort}.json", None, identity


def transitions(sources, environment, rules, *, include_empty=False):
    rows, cohorts = [], []
    seen = set()
    for path, arm, expected in sources:
        payload = path.read_bytes()
        identity = sha256(payload).hexdigest()
        if expected is not None and expected != identity:
            raise ValueError("Source does not match its independent verification")
        raw = json.loads(payload)
        games = raw[arm or "episodes"]
        seeds = [g["seed"] for g in games]
        if (
            seeds != raw["seeds"]
            or len(seeds) != len(set(seeds))
            or seen.intersection(seeds)
        ):
            raise ValueError("Expected complete seed-disjoint panels")
        seen.update(seeds)
        checked = 0
        before_rows = len(rows)
        for game in games:
            if arm is None and (
                game["locks"] != raw["cap"]
                or any(game[s] for s in ("censored", "own_death", "breaks", "misses"))
            ):
                raise ValueError("Expected completed, clean reference game")
            checked += verify_keys(game, environment, rules)
            before, bank, combo = (0,) * 40, -1, -1
            for i, lock in enumerate(game["trajectory"], 1):
                after = tuple(lock["board"])
                effect = tuple(lock["effect"])
                if len(after) != 40 or any(not 0 <= r < 1023 for r in after):
                    raise ValueError("Expected the exact 40-row locked board")
                if (
                    bank >= 4
                    and effect[0] >= bank
                    and not effect[-1]
                    and (include_empty or any(before) and any(after))
                ):
                    if (
                        sum(x.bit_count() for x in after)
                        - sum(x.bit_count() for x in before)
                        != 4 - 10 * effect[2]
                    ):
                        raise ValueError("Recorded transition violates mass balance")
                    rows.append(
                        Transition(
                            game["seed"],
                            i,
                            before,
                            after,
                            tuple(lock["pieces_before"]),
                            tuple(lock["pieces_after"]),
                            bank,
                            combo,
                            effect,
                            lock_keys(lock["keys"]),
                        )
                    )
                before, bank, combo = after, *effect[:2]
        cohorts.append(
            dict(
                name=path.name,
                sha256=identity,
                arm=arm,
                cap=raw["cap"],
                seeds=seeds,
                verified_locks=checked,
                admitted_locks=len(rows) - before_rows,
                deaths=sum(g["own_death"] for g in games),
                breaks=sum(g["breaks"] for g in games),
                censored=sum(g["censored"] for g in games),
            )
        )
    return rows, cohorts


def board_mirror(board):
    return tuple(MIRROR_ROW[row] for row in board)


def key(board, combo, held, mode):
    original, mirrored = (board,), (board_mirror(board),)
    if mode == "oriented_geometry":
        return original
    if "combo" in mode:
        original += (combo,)
        mirrored += (combo,)
    if "hold" in mode:
        original += (held,)
        mirrored += (MIRROR_PIECE[held],)
    return min(original, mirrored)


def graph(rows, mode, pc_penalty=0):
    penalty = Fraction(pc_penalty)
    nodes = {}
    edges = []
    for r in rows:
        tail = key(r.before, r.combo, r.pieces_before[1], mode)
        head = key(r.after, r.effect[1], r.pieces_after[1], mode)
        edges.append(
            (
                nodes.setdefault(tail, len(nodes)),
                nodes.setdefault(head, len(nodes)),
                r.credit * penalty.denominator - r.perfect_clear * penalty.numerator,
            )
        )
    return len(nodes), edges


def adjacency(n, edges, indices):
    out = [[] for _ in range(n)]
    rev = [[] for _ in range(n)]
    for i in indices:
        u, v, _ = edges[i]
        out[u].append(v)
        rev[v].append(u)
    return out, rev


def components(out, rev):
    seen = set()
    order = []
    for root in range(len(out)):
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(out[root]))]
        while stack:
            u, children = stack[-1]
            v = next(children, None)
            if v is None:
                order.append(u)
                stack.pop()
            elif v not in seen:
                seen.add(v)
                stack.append((v, iter(out[v])))
    labels = [-1] * len(out)
    groups = []
    for root in reversed(order):
        if labels[root] >= 0:
            continue
        label = len(groups)
        labels[root] = label
        group, stack = [], [root]
        while stack:
            u = stack.pop()
            group.append(u)
            for v in rev[u]:
                if labels[v] < 0:
                    labels[v] = label
                    stack.append(v)
        groups.append(group)
    return groups, labels


def topological(out, rev):
    degree = [len(parents) for parents in rev]
    waiting = deque(u for u, d in enumerate(degree) if d == 0)
    order = []
    while waiting:
        u = waiting.popleft()
        order.append(u)
        for v in out[u]:
            degree[v] -= 1
            if not degree[v]:
                waiting.append(v)
    return order


def karp(nodes, edges):
    """Return Karp's exact cycle mean for a cyclic strongly connected component."""
    ids = {old: new for new, old in enumerate(nodes)}
    u, v, w = np.asarray([(ids[a], ids[b], c) for a, b, c in edges], dtype=np.int64).T
    n = len(ids)
    path = np.empty((n + 1, n), dtype=np.int32)
    path[0].fill(0)
    for d in range(1, n + 1):
        path[d].fill(np.iinfo(np.int32).min)
        np.maximum.at(path[d], v, path[d - 1, u] + w)
    num = path[-1].astype(np.int64) - path[0]
    den = np.full(n, n, dtype=np.int64)
    for d in range(1, n):
        candidate = path[-1].astype(np.int64) - path[d]
        d_new = n - d
        choice = candidate * den < num * d_new
        num[choice] = candidate[choice]
        den[choice] = d_new
    return max(Fraction(int(a), int(b)) for a, b in zip(num, den, strict=True))


def potential(n, edges, rate):
    u, v, w = np.asarray(edges, dtype=np.int64).T
    transformed = w * rate.denominator - rate.numerator
    p = np.zeros(n, dtype=np.int64)
    for _ in range(n):
        updated = p.copy()
        np.maximum.at(updated, v, p[u] + transformed)
        if np.array_equal(updated, p):
            return p.tolist()
        p = updated
    raise ValueError("The calculated rate failed to bound all edges")


def tight_cycle(n, edges, rate, p):
    equality = [
        i
        for i, (u, v, w) in enumerate(edges)
        if p[v] - p[u] == w * rate.denominator - rate.numerator
    ]
    out, rev = adjacency(n, edges, equality)
    groups, labels = components(out, rev)
    predecessor = {}
    for i in equality:
        u, v, _ = edges[i]
        if u == v:
            return [i]
        if labels[u] == labels[v]:
            predecessor[v] = i
    root = next(group[0] for group in groups if len(group) > 1)
    path, visited = [], {}
    while root not in visited:
        visited[root] = len(path)
        i = predecessor[root]
        path.append(i)
        root = edges[i][0]
    return path[visited[root] :][::-1]


def certify(rows, mode, pc_penalty=0):
    n, edges = graph(rows, mode, pc_penalty)
    out, rev = adjacency(n, edges, range(len(edges)))
    groups, labels = components(out, rev)
    local = {}
    for u, v, w in edges:
        if labels[u] == labels[v]:
            local.setdefault(labels[u], []).append((u, v, w))
    result = dict(
        nodes=n,
        edges=len(edges),
        distinct_arcs=len({(u, v) for u, v, _ in edges}),
        cyclic_components=len(local),
        cyclic_nodes=sum(len(groups[i]) for i in local),
        max_component=max((len(groups[i]) for i in local), default=0),
    )
    if not local:
        return dict(**result, topological_order=topological(out, rev))
    rate = max(karp(groups[i], region) for i, region in local.items())
    p = potential(n, edges, rate)
    return dict(
        **result,
        rate=[rate.numerator, rate.denominator],
        potential=p,
        cycle=tight_cycle(n, edges, rate, p),
    )


def verify(rows, mode, proof, pc_penalty=0):
    """Check a supplied certificate directly against every recorded edge."""
    n, edges = graph(rows, mode, pc_penalty)
    if (n, len(edges)) != (proof["nodes"], proof["edges"]):
        raise ValueError("Certificate addresses a different graph")
    if "rate" not in proof:
        order = proof["topological_order"]
        rank = {u: i for i, u in enumerate(order)}
        if (
            len(order) != n
            or set(rank) != set(range(n))
            or any(rank[u] >= rank[v] for u, v, _ in edges)
        ):
            raise ValueError("Topological certificate failed")
        return
    rate = Fraction(*proof["rate"])
    p = proof["potential"]
    if len(p) != n or any(
        p[v] - p[u] < rate.denominator * w - rate.numerator for u, v, w in edges
    ):
        raise ValueError("Bellman inequality failed")
    cycle = [edges[i] for i in proof["cycle"]]
    if (
        not cycle
        or any(a[1] != b[0] for a, b in zip(cycle, cycle[1:] + cycle[:1], strict=True))
        or Fraction(sum(w for _, _, w in cycle), len(cycle)) != rate
    ):
        raise ValueError("Primal cycle does not attain the certified bound")


def mirror_move(engine, row, before, after, pieces, rules):
    batch = engine.enumerate([before], [pieces], [row.bank], [row.combo])
    for i in range(batch.offsets[0], batch.offsets[1]):
        if tuple(batch.boards[i]) != after or tuple(batch.effects[i]) != row.effect:
            continue
        if int(batch.next_pieces[i][1]) != MIRROR_PIECE[row.pieces_after[1]]:
            continue
        keys = lock_keys(batch.keys[i].tolist())
        if (keys[0] == 1) != (row.keys[0] == 1):
            continue
        held_for_move = (pieces[1] or pieces[2]) if keys[0] == 1 else pieces[1]
        independent_step(
            list(before),
            pieces[0],
            held_for_move,
            row.bank,
            row.combo,
            dict(board=list(after), keys=keys, effect=list(row.effect)),
            rules,
        )
        return keys
    return None


def route(rows, indices, engine, environment, rules, *, match_state=False):
    witness = [rows[i] for i in indices]
    current = witness[0].before
    combo, held = witness[0].combo, witness[0].pieces_before[1]
    steps = []
    for r in witness:
        reflected = r.before != current or (match_state and r.pieces_before[1] != held)
        if reflected and (
            board_mirror(r.before) != current
            or (match_state and MIRROR_PIECE[r.pieces_before[1]] != held)
        ):
            raise ValueError("Witness joins different 40-row boards")
        if match_state and r.combo != combo:
            raise ValueError("Witness joins different combo states")
        after = board_mirror(r.after) if reflected else r.after
        before_pieces, after_pieces = r.pieces_before, r.pieces_after
        keys = r.keys
        if reflected:
            before_pieces = tuple(MIRROR_PIECE[p] for p in before_pieces)
            after_pieces = tuple(MIRROR_PIECE[p] for p in after_pieces)
            keys = mirror_move(engine, r, current, after, before_pieces, rules)
            if keys:
                visible = before_pieces[0], *before_pieces[2:]
                consumed = 1 + int(keys[0] == 1 and not before_pieces[1])
                tail = visible + after_pieces[-consumed:]
                replay(
                    environment,
                    r.seed,
                    (visible, 0, before_pieces[1], r.bank, r.combo),
                    tail,
                    [
                        dict(
                            board=list(after),
                            keys=keys,
                            effect=list(r.effect),
                            hold=after_pieces[1],
                        )
                    ],
                    current,
                    rules,
                )
        steps.append(
            dict(
                seed=r.seed,
                lock=r.lock,
                reflected=reflected,
                keys=keys,
                original_keys=r.keys,
                board_before=current,
                board_after=after,
                pieces_before=before_pieces,
                pieces_after=after_pieces,
                combo=r.combo,
                next_combo=r.effect[1],
                realized=r.effect[3],
                net_bank=r.effect[0] - r.bank,
                credit=r.credit,
                rows=r.effect[2],
            )
        )
        current = after
        combo, held = r.effect[1], after_pieces[1]
    if current not in (witness[0].before, board_mirror(witness[0].before)):
        raise ValueError("Witness does not close its geometric orbit")
    closes = current == witness[0].before
    if match_state:
        closes &= held == witness[0].pieces_before[1]
        if combo != witness[0].combo or (
            not closes
            and (
                current != board_mirror(witness[0].before)
                or held != MIRROR_PIECE[witness[0].pieces_before[1]]
            )
        ):
            raise ValueError("Witness does not close its combo and reserve orbit")
    for i, (a, b) in enumerate(zip(steps, steps[1:] + steps[:1], strict=True)):
        queued = b["pieces_before"]
        if not closes and i == len(steps) - 1:
            queued = tuple(MIRROR_PIECE[p] for p in queued)
        a["hold_match_next"] = a["pieces_after"][1] == queued[1]
        a["visible_match_next"] = a["pieces_after"] == queued
        a["combo_match_next"] = a["next_combo"] == b["combo"]
    active = [step["pieces_before"][0] for step in steps]
    phases = []
    if all(step["pieces_before"][1] for step in steps):
        for phase in range(7):
            bags = [
                active[:phase],
                *[active[i : i + 7] for i in range(phase, len(active), 7)],
            ]
            if all(len(set(bag)) == len(bag) for bag in bags):
                phases.append(phase)
    return dict(
        exact_orientation_return=closes, lawful_active_phases=phases, moves=steps
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--arm", default="paired_fit")
    args = parser.parse_args()
    rules, environment = shapes_and_kicks(), core()
    sources = list(inputs())
    if args.fresh:
        sources.append((args.fresh, args.arm, None))
    rows, cohorts = transitions(sources, environment, rules)
    if args.verify:
        saved = json.loads(gzip.decompress(args.receipt.read_bytes()))
        if cohorts != saved["cohorts"]:
            raise ValueError("Receipt uses different source games")
        proofs = saved["proofs"]
    else:
        proofs = {mode: certify(rows, mode) for mode in MODES}
    engine = load_rollout()
    for mode in MODES:
        proof = proofs[mode]
        verify(rows, mode, proof)
        if "cycle" in proof:
            evidence = route(rows, proof["cycle"], engine, environment, rules)
            if args.verify:
                if json.loads(json.dumps(evidence)) != proof["route"]:
                    raise ValueError("Supplied route differs from the replayed witness")
            else:
                proof["route"] = evidence
        print(
            mode,
            {
                k: proof.get(k)
                for k in (
                    "nodes",
                    "edges",
                    "distinct_arcs",
                    "cyclic_components",
                    "cyclic_nodes",
                    "max_component",
                    "rate",
                )
            },
            flush=True,
        )
    if not args.verify:
        with args.receipt.open("xb") as output:
            output.write(
                gzip.compress(
                    json.dumps(
                        dict(cohorts=cohorts, proofs=proofs), separators=(",", ":")
                    ).encode(),
                    mtime=0,
                )
            )
    if "tensorflow" in sys.modules:
        raise ValueError("CPU audit imported TensorFlow")


if __name__ == "__main__":
    main()
