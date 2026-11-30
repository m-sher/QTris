"""Induce short payoff templates and verify compatible five-preview routes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from chain_frontier import POP, final_pieces, offline

ROOT = Path(__file__).resolve().parents[1]
BASE = {"build": 0, "quad": 4}
SYMBOLS = {
    f"{kind}{n}"
    for kind, maximum in (("mini", 3), ("T", 3), ("PC", 4))
    for n in range(1, maximum + 1)
}


def lines(token):
    if token in BASE:
        return BASE[token]
    return int(token[-1])


def label(event):
    if "effects" in event and "move" in event:
        return code(event["effects"][2], event["move"][4], any(event["board"]))
    token = event.get("signature", event.get("clear", ""))
    if token == "build" or token == "quad":
        return token
    if token in SYMBOLS:
        return token
    return None


def archive_words(archive, trajectories):
    """Extract bounded symbolic windows from already scored native trajectories."""
    evidence = defaultdict(set)
    sections = archive.get("snapshot", {})
    cases = sections.get("best_setup_streaks", []) + sections.get(
        "short_pc_cycle_examples", []
    )
    streams = [("archive", case["stream"], case["events"]) for case in cases]
    for name, data in trajectories:
        if "trajectory" in data:
            streams.append((name, name, data["trajectory"]))
        else:
            streams.extend(
                (name, f"{i}:{row.get('seed')}", row["events"])
                for i, row in enumerate(data["episodes"])
            )
    for name, stream, events in streams:
        for start in range(len(events)):
            for stop in range(start + 1, min(start + 5, len(events)) + 1):
                rows = events[start:stop]
                word = tuple(map(label, rows))
                if None in word or word[-1] == "build":
                    continue
                if not (
                    word[-1].startswith("PC")
                    or sum(tokens != "build" for tokens in word) >= 2
                ):
                    continue
                origin = rows[0].get("row", rows[0].get("lock", start))
                evidence[word].add((name, stream, origin))
    return evidence


def build_book(archive, trajectories):
    observed = archive_words(archive, trajectories)
    generated = set()
    for size in (3, 4):
        for setups in range(5):
            generated.add(("build",) * setups + (f"PC{size}",))
    for setups in range(3):
        for prefix in (
            ("mini1", "mini1"),
            ("mini1", "T1"),
            ("T1", "mini1"),
            ("mini1", "mini1", "mini1"),
        ):
            if setups + len(prefix) + 1 <= 5:
                for end in ("PC1", "PC2", "PC3", "PC4", "mini1", "T1", "T2"):
                    generated.add(("build",) * setups + prefix + (end,))
    words = sorted(set(observed) | generated, key=lambda word: (len(word), word))
    return [
        dict(
            word=word,
            observed_windows=len(observed[word]),
            origins=[
                [name, stream, lock] for name, stream, lock in sorted(observed[word])
            ],
            grammar_generated=word in generated,
            root_cells_for_empty=10 * sum(map(lines, word)) - 4 * len(word)
            if word[-1].startswith("PC")
            else None,
        )
        for word in words
    ]


@dataclass
class Prefix:
    word: tuple = ()
    moves: dict = field(default_factory=dict)
    finish: bool = False
    suffixes: tuple = ()


def branch(book, root_cells):
    root = Prefix()
    for entry in book:
        word = tuple(entry["word"])
        required = entry["root_cells_for_empty"]
        if required is not None and required != root_cells:
            continue
        node = root
        for token in word:
            node = node.moves.setdefault(token, Prefix((*node.word, token)))
        node.finish = True

    def tails(node):
        rest = [(0, 0, node.word[-1].startswith("PC"))] if node.finish else []
        for token, child in node.moves.items():
            rest.extend(
                (n + 1, r + lines(token), empty) for n, r, empty in tails(child)
            )
        node.suffixes = tuple(set(rest))
        return node.suffixes

    tails(root)
    return root


@dataclass(frozen=True)
class Position:
    board: np.ndarray
    cursor: int
    hold: int
    bank: int
    combo: int
    attack: int
    node: Prefix
    story: tuple = ()


def code(lines, spin, occupied):
    if not lines:
        return "build"
    if not occupied:
        return f"PC{lines}"
    if spin == 2:
        return f"T{lines}"
    if spin in (1, 3) and lines < 4:
        return f"mini{lines}"
    return "quad" if lines == 4 else None


def match_native(engine, states, public, room):
    spec = []
    for s in states:
        draws = public[s.cursor :]
        if not draws or (not s.hold and len(draws) < 2):
            raise RuntimeError("A grammar step attempted to play an unseen draw")
        preview = draws[1:]
        # Padding cannot affect the current lock once the active and hold choice are known.
        spec.append([draws[0], s.hold, *preview, *([draws[0]] * (5 - len(preview)))])
    batch = engine.enumerate(
        [s.board for s in states],
        spec,
        [s.bank for s in states],
        [s.combo for s in states],
    )
    generated = len(batch.moves)
    limit = min(room, generated)
    cells = POP[batch.boards[:limit]].sum(axis=1, dtype=np.int32)
    rows = np.count_nonzero(batch.boards[:limit], axis=1)
    next_states, finals = [], []
    finish_bits = None
    for source, old in enumerate(states):
        active, hold, preview = spec[source][:3]
        start, end = batch.offsets[source : source + 2]
        for i in range(start, min(end, limit)):
            bank, combo, cleared, attack, died = map(int, batch.effects[i])
            if died or bank < old.bank:
                continue
            spin = int(batch.moves[i, 4])
            token = code(cleared, spin, cells[i])
            node = old.node.moves.get(token)
            if node is None:
                continue
            swap = int(batch.moves[i, 0])
            cursor = old.cursor + 1 + (swap and not old.hold)
            new_hold = int(batch.next_pieces[i, 1])
            suffix = False
            for n, r, empty in node.suffixes:
                if not n:
                    continue
                if empty and (cells[i] + 4 * n != 10 * r or rows[i] > r):
                    continue
                if empty and n == 1:
                    if finish_bits is None:
                        finish_bits = final_pieces(batch.boards[:limit])
                    next_type = public[cursor]
                    held_type = new_hold or public[cursor + 1]
                    if not finish_bits[i] & ((1 << next_type) | (1 << held_type)):
                        continue
                suffix = True
            if not (node.finish or suffix):
                continue
            event = dict(
                token=token,
                move=batch.moves[i].tolist(),
                keys=batch.keys[i].tolist(),
                board=batch.boards[i].tolist(),
                active=active,
                hold=hold,
                piece=(hold or preview) if swap else active,
                effects=batch.effects[i].tolist(),
            )
            result = Position(
                batch.boards[i].copy(),
                cursor,
                new_hold,
                bank,
                combo,
                old.attack + attack,
                node,
                (*old.story, event),
            )
            if node.finish:
                finals.append(result)
            if suffix:
                rank = (
                    result.attack
                    + max(bank, 0)
                    + 0.3 * max(combo, 0)
                    - 0.08 * batch.board_cost[i]
                )
                next_states.append((rank, result))
    return next_states, finals, limit, generated


def select(candidates, width):
    ordered = sorted(candidates, key=lambda row: -row[0])
    selected, deferred, seen = [], [], set()
    groups = Counter()
    for _, row in ordered:
        key = (
            row.node.word,
            row.cursor,
            row.hold,
            row.combo,
            min(4, row.bank),
            row.board.tobytes(),
        )
        if key in seen:
            continue
        seen.add(key)
        if groups[row.node.word] < max(1, width // 6):
            selected.append(row)
            groups[row.node.word] += 1
        else:
            deferred.append(row)
    return (selected + deferred)[:width]


def feasible_paths(
    engine, book, board, pieces, bank, combo, *, width=24, nodes=12000, ms=45.0
):
    """Return exact executable macro witnesses using only the supplied five previews."""
    root_cells = int(POP[board].sum())
    start = perf_counter()
    public = (int(pieces[0]), *map(int, pieces[2:]))
    if len(public) != 6:
        raise ValueError("Expected active, held, and five previews")
    trie = branch(book, root_cells)
    old_payable = bank if bank >= 4 else 0
    states = [Position(board, 0, int(pieces[1]), bank, combo, 0, trie)]
    finals, visited, generated = {}, 0, 0
    depth = 0
    for level in range(1, 6):
        if (
            not trie.moves
            or not states
            or visited >= nodes
            or (perf_counter() - start) * 1000 >= ms
        ):
            break
        depth = level
        candidates, completed, count, total = match_native(
            engine, states, public, nodes - visited
        )
        visited += count
        generated += total
        for state in completed:
            debt = max(root_cells - int(POP[state.board].sum()), 0)
            credit = state.attack + (state.bank if state.bank >= 4 else 0) - old_payable
            divisor = len(state.story) + debt / 4
            result = dict(
                word=state.node.word,
                realized_attack=state.attack,
                ending_bank=state.bank,
                credited_attack=credit,
                cell_debt=debt,
                debt_adjusted_app=credit / divisor,
                first_keys=state.story[0]["keys"],
                witness=state.story,
            )
            key = tuple(state.story[0]["keys"]), state.node.word
            if (
                key not in finals
                or result["debt_adjusted_app"] > finals[key]["debt_adjusted_app"]
            ):
                finals[key] = result
        states = select(candidates, width)
    elapsed = (perf_counter() - start) * 1000
    return dict(
        elapsed_ms=elapsed,
        visited=visited,
        native_generated=generated,
        time_check_reached=elapsed >= ms,
        examined_depth=depth,
        witnesses=sorted(finals.values(), key=lambda w: -w["debt_adjusted_app"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path, default=ROOT / "archives.json")
    p.add_argument(
        "--trajectory",
        type=Path,
        action="append",
        default=[],
        help="Optional exact archived trajectory or retile witness report",
    )
    p.add_argument("--roots", type=Path, default=ROOT / "archive_prefixes.npz")
    p.add_argument("--positions", type=int, default=6)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--nodes", type=int, default=12000)
    p.add_argument("--ms", type=float, default=45)
    args = p.parse_args()
    if args.output.exists() or not (
        0 <= args.positions <= 72
        and 1 <= args.width <= 256
        and args.nodes > 0
        and np.isfinite(args.ms)
        and args.ms > 0
    ):
        p.error("Choose a fresh output and positive search bounds")
    source = json.loads(args.archive.read_text())
    trajectories = [
        (str(path), json.loads(path.read_text())) for path in args.trajectory
    ]
    book = build_book(source, trajectories)
    results = []
    if args.positions:
        rollout, _ = offline().native_modules()
        engine = rollout()
        with np.load(args.roots, allow_pickle=False) as roots:
            for i in range(min(len(roots["boards"]), args.positions)):
                pieces = [roots["active"][i], roots["hold"][i], *roots["preview"][i]]
                row = feasible_paths(
                    engine,
                    book,
                    roots["boards"][i],
                    pieces,
                    int(roots["b2b"][i]),
                    int(roots["combo"][i]),
                    width=args.width,
                    nodes=args.nodes,
                    ms=args.ms,
                )
                row.update(
                    source_row=int(roots["archive_row"][i]),
                    group=int(roots["group"][i]),
                )
                results.append(row)
    report = dict(
        method="Only public piece supply and exact native board, scoring, and B2B outcomes enter a witness. The repayment charge is one lock per four initial cells spent. An existential branch does not prove runtime coverage or a policy return.",
        archive=str(args.archive),
        roots=str(args.roots),
        book=book,
        config=dict(width=args.width, nodes=args.nodes, ms=args.ms),
        examples=results,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(
        len(book),
        sum(len(r["witnesses"]) for r in results),
        max((r["elapsed_ms"] for r in results), default=0),
    )


if __name__ == "__main__":
    main()
