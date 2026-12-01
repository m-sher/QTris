"""Locate same-tape scoring headroom at empty returns and occupied boards."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from timed_trace_envelope import GROUPS, ledger_sources, timed_lock


def decisions(entries, horizon):
    from chain_audit import payable

    layers = [[] for _ in range(horizon)]
    for label, (_, _, game) in enumerate(entries):
        state = ((0,) * 40, 0, 0, -1, -1)
        bank = -1
        for i, event in enumerate(game["trajectory"][:horizon]):
            keys = timed_lock(game, i, bank)
            if keys is None:
                break
            b, combo, _, attack, _ = event["effect"]
            cursor = state[1] + 1 + int(keys[0] == 1 and not state[2])
            after = (
                tuple(event["board"]),
                cursor,
                event["pieces_after"][1],
                min(4, b),
                combo,
            )
            layers[i].append((label, state, after, attack + payable(b) - payable(bank)))
            state, bank = after, b
    return layers


def optimize(layers, mode, limit):
    # The suffix stays on the same source until a permitted matching state.
    previous = {}
    for i, layer in enumerate(layers):
        next_values = defaultdict(dict)
        for label, state, after, reward in layer:
            if not i:
                values = [0] * (limit + 1)
            else:
                incoming = previous.get(state, {})
                if not incoming:
                    continue
                switch = (
                    mode == "all"
                    or (mode == "empty" and not any(state[0]))
                    or (mode == "occupied" and any(state[0]))
                )
                values = incoming.get(label, [float("-inf")] * (limit + 1)).copy()
                if switch:
                    for j in range(1, limit + 1):
                        values[j] = max(
                            values[j], max(v[j - 1] for v in incoming.values())
                        )
            next_values[after][label] = [v + reward for v in values]
        previous = next_values
    return [
        max(v[j] for options in previous.values() for v in options.values())
        for j in range(limit + 1)
    ]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("envelope", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    source = json.loads(args.envelope.read_bytes())
    games, _ = ledger_sources(sources=source["sources"])
    rows = defaultdict(list)
    for (panel, seed), entries in games.items():
        r = next(o for o in source["groups"][panel] if o["seed"] == seed)
        cap = GROUPS[panel][2]
        layers = decisions(entries, cap)
        result = {k: optimize(layers, k, 6) for k in ("empty", "occupied", "all")}
        assert all(
            v[0] == r["whole_best"] and max(v) <= r["envelope"] for v in result.values()
        )
        rows[panel].append(dict(seed=seed, ceiling=r["envelope"], **result))
    with args.output.open("x") as stream:
        json.dump(
            dict(
                source_sha256=sha256(args.envelope.read_bytes()).hexdigest(),
                groups=rows,
            ),
            stream,
            indent=2,
        )
        stream.write("\n")
    for k, v in sorted(rows.items()):
        print(
            k,
            {
                f: [sum(row[f][i] for row in v) for i in range(7)]
                for f in ("empty", "occupied", "all")
            },
        )


if __name__ == "__main__":
    main()
