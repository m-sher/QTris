"""Count public decisions supported by maximum-mean cycles on held-out games."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

from empirical_bag_cycles import bag_graph, cyclic
from empirical_cycle_certificate import (
    D,
    MIRROR_PIECE,
    board_mirror,
    core,
    inputs,
    load_rollout,
    mirror_move,
    potential,
    shapes_and_kicks,
    transitions,
)

COHORTS = (
    "fork_projection_fresh512_08",
    "sparse_projection_192_08",
    "sparse_projection_512_08",
    "live_fork_weighted_fresh512_08",
)
PREVIEW = 6


def automaton(rows, reflect, rate, engine, rules):
    masks, edges, sources = bag_graph(rows, reflect)
    p = potential(len(masks), edges[:, [0, 1, 3]], rate)
    tight = [
        p[v] - p[u] == rate.denominator * w - rate.numerator
        for u, v, _, w, _, _ in edges
    ]
    recurrent = cyclic(edges[tight], len(masks))
    states, outgoing = {}, defaultdict(lambda: defaultdict(set))
    mirrored_actions = set()
    for u, v, piece, _, _, src in recurrent:
        index, mirrored = sources[src]
        r = rows[index]
        before, after = r.before, r.after
        held, next_hold = r.pieces_before[1], r.pieces_after[1]
        if mirrored:
            before, after = board_mirror(before), board_mirror(after)
            held, next_hold = MIRROR_PIECE[held], MIRROR_PIECE[next_hold]
            if index not in mirrored_actions:
                pieces = [MIRROR_PIECE[piece] for piece in r.pieces_before]
                if mirror_move(engine, r, before, after, pieces, rules) is None:
                    raise ValueError(
                        "A recurrent reflected action has no exact legal key"
                    )
                mirrored_actions.add(index)
        key = before, held, r.combo, int(masks[u])
        assert states.setdefault(key, int(u)) == u
        action = (
            after,
            next_hold,
            r.effect[1],
            r.effect[0] - r.bank,
            r.effect[2],
            r.effect[3],
        )
        outgoing[int(u)][int(piece)].add((int(v), action))
    certificate = dict(
        recurrent_nodes=len(states),
        recurrent_edges=len(recurrent),
        mirrored_actions_verified=len(mirrored_actions),
    )
    return (states, outgoing), certificate


def supported(state, visible, outgoing):
    reachable = defaultdict(set)
    for end, action in outgoing[state][visible[0]]:
        reachable[action].add(end)
    out = [set(reachable)]
    for piece in visible[1:]:
        for action, starts in list(reachable.items()):
            destinations = {v for s in starts for v, _ in outgoing[s][piece]}
            if destinations:
                reachable[action] = destinations
            else:
                del reachable[action]
        out.append(set(reachable))
    return out


def scan(games, machine):
    states, outgoing = machine
    stats = Counter(locks=0, state=0)
    for h in range(1, PREVIEW + 1):
        stats[f"supported_{h}"] = stats[f"alternative_{h}"] = 0
    alternatives = []
    for game in games:
        mask = 0
        board, bank, combo = (0,) * 40, -1, -1
        for lock, event in enumerate(game["trajectory"], 1):
            active, held, *queue = event["pieces_before"]
            if len(queue) != PREVIEW - 1:
                raise ValueError("Expected exactly five public preview pieces")
            new_bank, new_combo, lines, attack, _ = event["effect"]
            after = tuple(event["board"])
            actual = (
                after,
                event["pieces_after"][1],
                new_combo,
                new_bank - bank,
                lines,
                attack,
            )
            state = states.get((board, held, combo, mask))
            if bank >= 4 and state is not None:
                stats["state"] += 1
                for h, actions in enumerate(
                    supported(state, [active, *queue], outgoing), 1
                ):
                    if not actions:
                        continue
                    stats[f"supported_{h}"] += 1
                    if actions - {actual}:
                        stats[f"alternative_{h}"] += 1
                        if h >= 3:
                            alternatives.append(
                                [game["seed"], lock, h, len(actions), actual in actions]
                            )
            stats["locks"] += 1
            board, bank, combo = after, new_bank, new_combo
            used = [active] + ([queue[0]] if event["keys"][0] == 1 and not held else [])
            for piece in used:
                bit = 1 << (piece - 1)
                assert not mask & bit
                mask = (mask | bit) % 127
    return dict(counts=dict(sorted(stats.items())), alternative_prefixes=alternatives)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cycles", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study = json.loads(gzip.decompress(args.cycles.read_bytes()))
    rules = shapes_and_kicks()
    rows, cohorts = transitions(inputs(), core(), rules, include_empty=True)
    assert cohorts == study["cohorts"]
    seen = {s for panel in cohorts for s in panel["seeds"]}
    engine = load_rollout()
    machines = {
        name: automaton(
            rows,
            name == "with_reflections",
            Fraction(g["maximum"]["value"]),
            engine,
            rules,
        )
        for name, g in study["graphs"].items()
    }
    out = dict(
        cycle_sha256=sha256(args.cycles.read_bytes()).hexdigest(),
        certificates={name: proof for name, (_, proof) in machines.items()},
        panels={},
    )
    for cohort in COHORTS:
        raw = (D / (cohort + ".json")).read_bytes()
        linked = json.loads((D / (cohort + "_verified.json")).read_bytes())
        digest = sha256(raw).hexdigest()
        assert digest == linked["source_sha256"]
        d = json.loads(raw)
        games = d["selected"]
        assert [g["seed"] for g in games] == d["seeds"]
        assert all(len(game["trajectory"]) == game["locks"] for game in games)
        assert sum(game["locks"] for game in games) == linked["selected"]["locks"]
        assert len(set(d["seeds"])) == len(games) and seen.isdisjoint(d["seeds"])
        seen.update(d["seeds"])
        out["panels"][cohort] = dict(
            sha256=digest,
            seeds=d["seeds"],
            graphs={
                name: scan(games, machine) for name, (machine, _) in machines.items()
            },
        )
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
