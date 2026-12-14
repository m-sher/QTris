"""Measure public one- to three-lock PC-book continuations as candidate priors."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from distill_preview import classes, digest
from offline_frontier import native_modules
from oracle_afterstate import AfterstatePrior, in_support, public_afterstates, ranks
from public_mcts_labels import candidate_class, canonical
from student_combo_targets import known_games, shapes_and_kicks
from pc_patterns.chain_audit import PIECES, audit, payable
from pc_patterns.retro_book import score_lock
from pc_patterns.retro_merge import MergedBook

FEATURES = (
    "indexed",
    "log_next",
    "log_two",
    "log_three",
    "terminal_visible",
    "score_proxy",
    "next_piece_diversity",
)
MAX_EDGES = 64
MAX_COUNT = 255
FLOOR = -1e9


def key(board):
    occupied = np.flatnonzero(board)
    return tuple(map(int, board[occupied[0] :])) if len(occupied) else ()


class GraphPrior:
    """Score exact public root afterstates with a bounded merged-graph prefix."""

    def __init__(self, payload, weights=None):
        self.book = MergedBook(payload)
        by_board = defaultdict(list)
        for node, (_, board) in enumerate(self.book.nodes):
            if len(board) <= 4 and not self.book.done((node,)):
                by_board[board].append(node)
        self.by_board = dict(by_board)
        self.caps = 0
        self.warm = self.warm_suffixes()
        self.weights = weights

    @classmethod
    def from_files(cls, book, report, *, parent_sha256=None):
        fitted = json.loads(Path(report).read_text())
        if fitted["graph_sha256"] != digest(book) or fitted["features"] != [
            "base_logit",
            *FEATURES,
        ]:
            raise ValueError("Graph book and fitted prior do not match")
        if parent_sha256 is not None and fitted["parent_sha256"] != parent_sha256:
            raise ValueError("Afterstate model and fitted graph prior do not match")
        weights = np.asarray(fitted["weight"][1:], np.float32)
        if (
            fitted["weight"][0] != 1
            or weights.shape != (len(FEATURES),)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Invalid graph prior weights")
        return cls(json.loads(Path(book).read_text()), weights)

    def offsets(self, batch, reps):
        """Return additive scores aligned to caller-admitted native outcome reps."""
        if self.weights is None:
            raise ValueError("Load fitted weights to score candidates")
        return self.candidate_features(batch, reps) @ self.weights

    def warm_suffixes(self):
        outgoing = defaultdict(set)
        for (node, _, _), edges in self.book.edges.items():
            outgoing[node].update(effect for effect, _ in edges)
        value = np.full(len(self.book.nodes), -100.0)
        for node in range(len(self.book.nodes) - 1, -1, -1):
            if self.book.done((node,)):
                value[node] = 0
                continue
            for target, lines, base in outgoing[node]:
                post_bank, _, attack = score_lock(4, -1, lines, base)
                value[node] = max(
                    value[node], attack + payable(post_bank) - 4 + value[target] - 1.2
                )
        return value

    @lru_cache(maxsize=300_000)
    def prefix(self, node, known, hold, bank, combo, depth):
        if self.book.done((node,)):
            return (1,) * depth, True, 0.0, 0
        if not depth or not known:
            return (0,) * depth, False, float(self.warm[node]), 0
        preview = known[1] if len(known) > 1 else 0
        actions = self.book.choices((node,), known[0], preview, hold)
        if len(actions) > MAX_EDGES:
            self.caps += 1
            actions = sorted(
                actions, key=lambda a: self.warm[a.states[0]], reverse=True
            )[:MAX_EDGES]
        counts = (0,) * depth
        terminal = False
        credit = -100.0
        supplied = 0
        for action in actions:
            if action.consumed > len(known):
                continue
            post_bank, post_combo, attack = score_lock(
                bank, combo, action.lines, action.base
            )
            tails, completes, remaining, _ = self.prefix(
                action.states[0],
                known[action.consumed :],
                action.held,
                min(post_bank, 4),
                post_combo,
                depth - 1,
            )
            counts = tuple(
                min(MAX_COUNT, prior + n)
                for prior, n in zip(counts, (1, *tails), strict=True)
            )
            terminal |= completes
            if remaining > -99:
                credit = max(
                    credit,
                    attack + payable(post_bank) - payable(bank) - 1.2 + remaining,
                )
            piece = (hold or preview) if action.keys[0] == 1 else known[0]
            supplied |= 1 << piece
        return counts, terminal, credit, supplied

    def candidate_features(self, batch, reps):
        """Read candidate board, held piece, and the still-revealed draw suffix."""
        out = np.zeros((len(reps), len(FEATURES)), np.float32)
        for j, slot in enumerate(reps):
            board = key(batch.boards[slot])
            nodes = self.by_board.get(board)
            if not nodes:
                continue
            row = batch.next_pieces[slot].tolist()
            hold = row[1]
            visible = (row[0], *(x for x in row[2:] if x > 0))
            bank, combo = map(int, batch.effects[slot, :2])
            counts = np.zeros(3, np.int64)
            complete, credit, supply = False, -100.0, 0
            for node in nodes:
                tails, found, value, pieces = self.prefix(
                    node, visible, hold, min(4, bank), combo, 3
                )
                counts += tails
                complete |= found
                credit = max(credit, value)
                supply |= pieces
            counts = np.minimum(MAX_COUNT, counts)
            out[j] = (
                1,
                *np.log1p(counts),
                complete,
                max(-3, credit) if counts[0] else 0,
                supply.bit_count(),
            )
        return out


class CombinedAfterstatePrior:
    """Add fitted graph scores to the matching afterstate policy."""

    def __init__(self, afterstate, graph):
        self.afterstate = afterstate
        self.graph = graph
        self.support = Counter(
            calls=0,
            afterstate_roots=0,
            graph_corrected_roots=0,
            graph_corrected_candidates=0,
            graph_three_lock_roots=0,
        )

    def __call__(self, position):
        self.support["calls"] += 1
        packed = public_afterstates(position)
        if packed is None:
            return None
        _, batch, slots = packed
        features = self.graph.candidate_features(batch, np.arange(len(slots)))
        correction = features @ self.graph.weights
        scores = self.afterstate.position_scores(position, packed)
        scores[slots] += correction
        self.support["afterstate_roots"] += 1
        self.support["graph_corrected_roots"] += bool(np.ptp(correction) > 0)
        self.support["graph_corrected_candidates"] += int(np.count_nonzero(correction))
        self.support["graph_three_lock_roots"] += bool(np.any(features[:, 3] > 0))
        return scores


def oracle_roots(source):
    for game in map(json.loads, source.read_text().splitlines()):
        if "segments" not in game:
            continue
        audit(game)
        tape = tuple(map(PIECES.index, game["raw"]))
        board, draw, hold, bank, combo = (0,) * 40, 0, 0, -1, -1
        for segment in game["segments"]:
            for phase, event in enumerate(segment["steps"]):
                public = (tape[draw], hold, *tape[draw + 1 : draw + 6])
                keys = canonical(event["keys"])
                swap = keys[0] == 1
                draw += 1 + int(swap and not hold)
                hold = public[0] if swap else hold
                if phase < 4:
                    yield (
                        game["seed"],
                        phase,
                        board,
                        public,
                        bank,
                        combo,
                        keys,
                        event,
                        hold,
                    )
                board = event["after"]
                bank, combo = event["effect"][:2]


def measure_oracle(roller, graph, parent, source):
    rows = []
    for seed, phase, board, public, bank, combo, keys, event, new_hold in oracle_roots(
        source
    ):
        batch = roller.enumerate([board], [public], [bank], [combo])
        ids, reps = classes(batch, bank)
        target, _ = candidate_class(
            batch,
            ids,
            {canonical(keys): k for k, keys in enumerate(batch.keys)},
            keys,
            event["effect"],
            event["after"],
            new_hold,
        )
        assert target >= 0 and in_support(board)
        base = parent.score(board, public, bank, combo, batch)[reps]
        features = graph.candidate_features(batch, reps)
        rows.append((seed, phase, base, features, target))
    return rows


def fit(rows):
    seeds, phases, base, features, targets = map(list, zip(*rows, strict=True))
    size = max(map(len, base))
    packed = np.zeros((len(rows), size, len(FEATURES) + 1))
    mask = np.zeros((len(rows), size), dtype=bool)
    for i, (prior, graph) in enumerate(zip(base, features, strict=True)):
        packed[i, : len(prior)] = np.column_stack([prior, graph])
        mask[i, : len(prior)] = True
    seed, phase, target = map(np.asarray, (seeds, phases, targets))
    train = seed % 4 != 0
    valid = ~train
    x = packed[train]
    labels = target[train]
    weight = np.zeros(packed.shape[-1])
    weight[0] = 1
    origin = weight.copy()
    for _ in range(180):
        logits = x @ weight
        logits[~mask[train]] = -np.inf
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        prob[np.arange(len(prob)), labels] -= 1
        gradient = (prob.ravel() @ x.reshape(-1, x.shape[-1])) / len(prob)
        weight -= 0.15 * (gradient + 0.02 * (weight - origin))
        weight[0] = 1
    logits = packed @ weight
    base_logits = packed[:, :, 0].copy()
    heuristic = packed[:, :, 4] + 0.6 * packed[:, :, 3] + 0.3 * packed[:, :, 2]
    for arr in (logits, base_logits, heuristic):
        arr[~mask] = FLOOR
    report = {}
    for name, subset in [
        ("all", valid),
        *[(f"phase_{i}", valid & (phase == i)) for i in range(4)],
    ]:
        support = packed[subset, :, 4] > 0
        choice = target[subset]
        report[name] = dict(
            standalone=ranks(heuristic[subset], choice),
            base=ranks(base_logits[subset], choice),
            combined=ranks(logits[subset], choice),
            graph_root_support=int(support.any(axis=1).sum()),
            graph_oracle_support=int(support[np.arange(len(choice)), choice].sum()),
        )
    return weight, report


def measure_rollins(roller, graph, source):
    counts = Counter()
    elapsed = []
    for _, _, _, tape, trace in known_games([source], shapes_and_kicks()):
        for root, actual in zip(trace, trace[1:]):
            pieces = [tape[root.draw], root.hold, *tape[root.draw + 1 : root.draw + 6]]
            batch = roller.enumerate([root.board], [pieces], [root.bank], [root.combo])
            ids, reps = classes(batch, root.bank)
            if not len(reps):
                continue
            target, _ = candidate_class(
                batch,
                ids,
                {canonical(keys): k for k, keys in enumerate(batch.keys)},
                actual.keys,
                actual.effects,
                actual.board,
                actual.hold,
            )
            start = perf_counter()
            out = graph.candidate_features(batch, reps)
            elapsed.append((perf_counter() - start) * 1000)
            supported = in_support(root.board)
            counts["roots"] += 1
            counts["low_stock_roots"] += supported
            counts["unmapped_factual"] += target < 0
            for d in range(1, 4):
                hit = out[:, d] > 0
                played = target >= 0 and bool(hit[target])
                alternatives = int(hit.sum()) - played
                counts[f"graph_prefix{d}_roots"] += bool(hit.any())
                counts[f"graph_prefix{d}_low_stock_roots"] += supported and bool(
                    hit.any()
                )
                counts[f"graph_prefix{d}_played"] += played
                counts[f"graph_prefix{d}_alt_roots"] += alternatives > 0
                counts[f"graph_prefix{d}_alternatives"] += alternatives
    return counts, np.percentile(elapsed, [50, 95, 99, 100]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("book", "oracle", "cohort", "parent", "rollin", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report path")
    started = perf_counter()
    payload = json.loads(args.book.read_text())
    discovery = set(payload["discovery_seeds"])
    captured = set(payload["capture"]["discovery_seeds"])
    used_layouts = {layout["seed"] for layout in payload["layouts"]}
    oracle = {row["seed"] for row in json.loads(args.cohort.read_text())["outcomes"]}
    rollin = {row["seed"] for row in json.loads(args.rollin.read_text())["episodes"]}
    assert used_layouts <= discovery | captured
    assert (discovery | captured).isdisjoint(oracle | rollin)
    graph = GraphPrior(payload)
    engine = native_modules()[0]()
    rows = measure_oracle(
        engine, graph, AfterstatePrior.from_file(args.parent), args.oracle
    )
    assert {r[0] for r in rows} <= oracle
    weight, heldout = fit(rows)
    graph.prefix.cache_clear()
    archive, runtime = measure_rollins(engine, graph, args.rollin)
    report = dict(
        graph_sha256=digest(args.book),
        oracle_sha256=digest(args.oracle),
        parent_sha256=digest(args.parent),
        rollin_sha256=digest(args.rollin),
        discovery_seed_counts=dict(
            base=len(discovery), capture=len(captured), union=len(discovery | captured)
        ),
        eval_seed_counts=dict(oracle=len(oracle), rollin=len(rollin)),
        features=["base_logit", *FEATURES],
        weight=weight.tolist(),
        heldout=heldout,
        fixed_total256=archive,
        rollin_scoring_ms=dict(
            zip(("median", "p95", "p99", "max"), runtime, strict=True)
        ),
        exact_prefix_depth=3,
        per_node_edge_cap=MAX_EDGES,
        capped_queries=graph.caps,
        graph_stats=graph.book.stats(),
        seconds=perf_counter() - started,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
