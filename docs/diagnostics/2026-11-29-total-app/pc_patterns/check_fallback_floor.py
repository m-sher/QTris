"""Independently reproduce the archived bottom-row access census."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import FULL, landing, payable, shapes_and_kicks


def classify(board):
    holes = {x for x in range(10) if not board[-1] & (1 << x)}
    if not any(row & (1 << x) for row in board[:-1] for x in holes):
        return "open"
    assert any(not row for row in board)
    queue = deque((0, x) for x in range(10))
    visits = set(queue)
    while queue:
        y, x = queue.popleft()
        for r, c in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (
                0 <= r < 40
                and 0 <= c < 10
                and (r, c) not in visits
                and not board[r] & (1 << c)
            ):
                visits.add((r, c))
                queue.append((r, c))
    return "sealed" if any((39, x) not in visits for x in holes) else "overhang"


def game_table(game, rules):
    trace = game["trajectory"]
    before = [[0] * 40, *(r["board"] for r in trace[:-1])]
    start_bank = [-1, *(r["effect"][0] for r in trace[:-1])]
    removed_floor = []
    for board, event in zip(before, trace, strict=True):
        a, held, preview, *_ = event["pieces_before"]
        path = event["keys"][: event["keys"].index(10) + 1]
        swapped = path[0] == 1
        kind = (held or preview) if swapped else a
        _, body = landing(board, kind, path[swapped:], rules)
        bottom = board[-1] | sum(1 << x for y, x in body if y == 39)
        removed_floor.append(bottom == FULL)
    groups = defaultdict(Counter)
    last_reset = -1
    for i, (board, event) in enumerate(zip(before, trace, strict=True)):
        occupied = [j for j, row in enumerate(board) if row]
        if occupied:
            assert occupied == list(range(occupied[0], 40))
        if (
            i + 30 <= len(trace)
            and occupied
            and start_bank[i] >= 4
            and event["pieces_before"][1]
            and event["decision_reason"] == "anytime_mcts"
        ):
            tag = classify(board)
            last = trace[i + 29]
            window = trace[i : i + 30]
            value = dict(
                roots=1,
                floor6=any(removed_floor[i : i + 6]),
                floor15=any(removed_floor[i : i + 15]),
                pcs30=any(not any(e["board"]) for e in window),
                target_credits=sum(e["effect"][3] for e in window)
                + payable(last["effect"][0])
                - payable(start_bank[i]),
                end_stock=sum(row.bit_count() for row in last["board"]),
                start_stock=sum(row.bit_count() for row in board),
            )
            age = i - 1 - last_reset
            for name in (
                tag,
                f"{tag}/h{min(7, len(occupied))}",
                f"{tag}/age{min(3, age // 10)}",
            ):
                groups[name].update(value)
        if removed_floor[i] or not occupied:
            last_reset = i
    return dict(groups)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    payload = args.source.read_bytes()
    truth = json.loads(args.receipt.read_bytes())
    assert sha256(payload).hexdigest() == truth["source"] and truth["horizon"] == 30
    raw = json.loads(payload)
    rules = shapes_and_kicks()
    for label, values in truth["arms"].items():
        counts = defaultdict(Counter)
        for game in raw[label]:
            checked = game_table(game, rules)
            assert checked == values[str(game["seed"])]
            for kind in ("open", "overhang", "sealed"):
                counts[kind].update(checked.get(kind, {}))
        print(label, dict(counts))


if __name__ == "__main__":
    main()
