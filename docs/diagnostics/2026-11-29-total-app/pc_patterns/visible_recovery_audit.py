"""Check exact public six-lock routes that lower the active high stack."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from chosen_survival_audit import PathQuery, replay_witness
from revealed_survival_audit import trim
from visible_survival_audit import core, height, holes, root, shapes_and_kicks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--locks", nargs="+", type=int, default=list(range(127, 134)))
    parser.add_argument("--ms", type=float, default=150)
    parser.add_argument("--nodes", type=int, default=300_000)
    args = parser.parse_args()
    tape = args.trace.read_bytes()
    (game,) = [g for g in json.loads(tape)["puct_15"] if g["own_death"]]
    query, rules, env = PathQuery(args.library), shapes_and_kicks(), core()
    results = []
    for lock in args.locks:
        i = lock - 1
        state = root(game, i)
        board, shown, hold, bank, combo = state
        actual = game["trajectory"][i : i + 6]
        assert len(actual) == 6 and hold and bank >= 4
        first = actual[0]
        assert first["effect"][0] >= bank and not first["effect"][-1]
        max_height = height(board)
        max_holes = max(2, holes(board), holes(first["board"]))
        rows = max(1, 1 + first["effect"][2])
        answer = query.run(
            first["board"],
            shown[1:],
            first["pieces_after"][1],
            *first["effect"][:2],
            max_holes,
            2,
            args.ms,
            args.nodes,
            min_rows=rows - first["effect"][2],
            max_final_height=max_height,
        )
        replay_witness(answer, game, i, rules, env, (first["keys"],))
        data = dict(
            lock=lock,
            shown=shown,
            hold=hold,
            bank=bank,
            combo=combo,
            min_rows=rows,
            height_limit=max_height,
            hole_limit=max_holes,
            factual_height=height(actual[-1]["board"]),
            factual_holes=holes(actual[-1]["board"]),
            factual_rows=sum(e["effect"][2] for e in actual),
            factual_generated=sum(e["effect"][3] for e in actual),
            factual_bank=actual[-1]["effect"][0],
            factual_keys=[e["keys"] for e in actual],
            **trim(answer),
        )
        if answer["status"] == 0:
            route_boards, effects, keys, _ = answer["route"]
            data.update(
                keys=[first["keys"], *keys],
                effects=[first["effect"], *effects],
                final_height=height(route_boards[-1]),
                final_holes=holes(route_boards[-1]),
                final_bank=effects[-1][0],
            )
        results.append(data)
        print(lock, answer["status"], answer["nodes"], flush=True)
    with args.out.open("x") as f:
        json.dump(
            dict(
                source_sha256=sha256(tape).hexdigest(),
                library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                query_ms=args.ms,
                nodes=args.nodes,
                results=results,
            ),
            f,
            separators=(",", ":"),
        )
        f.write("\n")


if __name__ == "__main__":
    main()
