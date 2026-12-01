"""Bound achievable credit by splicing recorded timed placements on each reset tape."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / "pc_patterns"))
GROUPS = {
    "dev192": ("public_finish_retile_closed2649_dev08.json", "episodes", 192),
    "rep192": ("public_finish_retile_closed2649_rep08.json", "episodes", 192),
    "long512": ("public_finish_retile_closed2649_long512_08.json", "episodes", 512),
    "confirm512": ("live_fork_survival_confirm512_16.json", "selected", 512),
}
PATTERNS = (
    "public_finish_*.json",
    "closed2649_before_sold_*.json",
    "attention_fallback_*.json",
    "fork_projection_*.json",
    "paired_search_*.json",
    "live_fork_survival_confirm512_16.json",
)


def ledger_sources(all_timed=False, sources=None):
    from chain_audit import PIECES, seed_draws

    lookup = defaultdict(list)
    for name, (source, arm, horizon) in GROUPS.items():
        doc = json.loads((D / source).read_bytes())
        for g in doc[arm]:
            lookup[g["seed"]].append((name, horizon))
    resets = {}
    for seed in lookup:
        active, *queue = [PIECES.index(v) for v in seed_draws(seed, 6)][:6]
        resets[seed] = [active, 0, *queue]
    if sources is not None:
        if any(Path(name).name != name for name in sources):
            raise ValueError("Frozen source names must be local diagnostic basenames")
        paths = [D / name for name in sources]
    else:
        paths = (
            D.glob("*.json") if all_timed else {f for p in PATTERNS for f in D.glob(p)}
        )
    games, hashes = defaultdict(list), {}
    for path in sorted(paths):
        if (
            sources is None
            and not all_timed
            and any(s in path.stem for s in ("pressure", "verified", "plan"))
        ):
            continue
        raw = path.read_bytes()
        doc = json.loads(raw)
        if not isinstance(doc, dict) or doc.get("pressure"):
            continue
        for arm, entries in doc.items():
            if (
                not isinstance(entries, list)
                or not entries
                or not isinstance(entries[0], dict)
            ):
                continue
            if not {"timings", "seed", "trajectory", "locks"} <= entries[0].keys():
                continue
            for g in entries:
                seed, trace = g["seed"], g["trajectory"]
                if seed not in resets or not trace:
                    continue
                if trace[0]["pieces_before"] != resets[seed] or any(
                    "pressure" in event for event in trace
                ):
                    continue
                if g["locks"] != len(trace) or len(g["timings"]) < len(trace):
                    raise ValueError(
                        f"Incomplete source key or timing ledger at {path.name}/{seed}"
                    )
                for name, _ in lookup[seed]:
                    games[name, seed].append((path.name, arm, g))
                    hashes.setdefault(path.name, None)
        if path.name in hashes:
            hashes[path.name] = sha256(raw).hexdigest()
    if sources is not None and hashes != sources:
        raise ValueError("Admitted timed sources differ from the frozen receipt")
    return games, hashes


def verify_witness(seed, path, horizon, tapes, tick, rules):
    from chain_audit import PIECES, payable, score, seed_draws
    from full_leaf_live_verify import verify_keys
    from known_book_keycheck import core
    from public_pressure_verify import holes, occupies_spawn_or_height

    raw = tuple(PIECES.index(v) for v in seed_draws(seed, horizon + 9))
    hold, cursor, bank, combo, total, pcs = 0, 0, -1, -1, 0, 0
    board = (0,) * 40
    joins, replayed = [], []
    for i, (source, keys) in enumerate(path):
        tape = tapes[source]
        event = tape[i]
        assert (
            list((raw[cursor], hold, *raw[cursor + 1 : cursor + 6]))
            == event["pieces_before"]
        )
        use_hold = keys[0] == 1
        placed = (hold or raw[cursor + 1]) if use_hold else raw[cursor]
        upgrade = use_hold and hold == 0
        hold = raw[cursor] if use_hold else hold
        cursor += 1 + int(upgrade)
        next_board, lines, spin = tick(board, placed, keys)
        pc = bool(lines and not any(next_board))
        (b, combo, attack), _, _ = score(lines, spin, pc, bank, combo)
        assert (
            b >= bank
            and not occupies_spawn_or_height(next_board)
            and holes(next_board) <= 50
        )
        assert next_board == tuple(event["board"]) and event["effect"][1:] == [
            combo,
            lines,
            attack,
            0,
        ]
        assert (
            list((raw[cursor], hold, *raw[cursor + 1 : cursor + 6]))
            == event["pieces_after"]
        )
        if i and source != path[i - 1][0]:
            joins.append(i + 1)
        replayed.append(
            dict(
                keys=[*keys, *[11] * (15 - len(keys))],
                board=list(next_board),
                pieces_before=event["pieces_before"],
                pieces_after=event["pieces_after"],
                effect=[b, combo, lines, attack, 0],
            )
        )
        bank, board, total, pcs = b, next_board, total + attack, pcs + pc
    game = dict(
        seed=seed,
        trajectory=replayed,
        locks=horizon,
        own_death=False,
        censored=False,
        realized_attack=total,
        breaks=0,
        terminal_bank=bank,
        cashable_terminal_surge_potential=payable(bank),
    )
    if verify_keys(game, core(), rules) != horizon:
        raise ValueError("Stitched witness did not replay through the actual game core")
    return dict(
        attack=total, payable=payable(bank), perfect_clears=pcs, switch_locks=joins
    )


def timed_lock(game, i, previous):
    from mcts_pc_options import lock_keys

    event = game["trajectory"][i]
    bank, _, _, _, died = event["effect"]
    elapsed = game["timings"][i]
    if died or bank < previous or not isfinite(elapsed) or not 0 <= elapsed <= 100:
        return None
    keys = lock_keys(event["keys"])
    size = len(keys)
    if (
        size > 15
        or list(keys) != event["keys"][:size]
        or any(key not in range(10) for key in keys[:-1])
        or any(key != 11 for key in event["keys"][size:])
    ):
        raise ValueError("An admitted source has malformed serialized keys")
    return keys


def envelope(group, seed, entries, tick, rules):
    from chain_audit import payable
    from mcts_pc_options import lock_keys

    baseline, base_arm, cap = GROUPS[group]
    start = ((0,) * 40, 0, 0, -1, -1)
    edges = [defaultdict(dict) for _ in range(cap)]
    tapes, whole = {}, {}
    for file, arm, g in entries:
        source = file + "#" + arm
        assert source not in tapes
        tapes[source] = g["trajectory"]
        state = start
        total = 0
        for i, e in enumerate(g["trajectory"][:cap]):
            new_bank, combo, _, attack, _ = e["effect"]
            previous = -1 if i == 0 else g["trajectory"][i - 1]["effect"][0]
            keys = timed_lock(g, i, previous)
            if keys is None:
                break
            cursor = state[1] + 1 + int(keys[0] == 1 and state[2] == 0)
            new = (
                tuple(e["board"]),
                cursor,
                e["pieces_after"][1],
                min(new_bank, 4),
                combo,
            )
            assert min(previous, 4) == state[-2]
            reward = attack + payable(new_bank) - payable(previous)
            edges[i][state].setdefault((new, reward), set()).add(source)
            state = new
            total += reward
            if i + 1 == cap:
                whole[source] = total

    best = {start: 0}
    history = []
    choices = 0
    for layer in edges:
        after = {}
        predecessors = {}
        for state, credit in best.items():
            outgoing = layer.get(state, {})
            choices += int(len(outgoing) > 1)
            for (new, reward), sources in outgoing.items():
                if new not in after or credit + reward > after[new]:
                    after[new] = credit + reward
                    predecessors[new] = (state, sources)
        best = after
        history.append(predecessors)
    state = max(best, key=best.get)
    credit = best[state]
    path = []
    chosen_source = None
    for layer in reversed(history):
        state, sources = layer[state]
        if chosen_source not in sources:
            chosen_source = min(sources)
        # Physically equivalent input aliases may have different recorded keys.
        path.append(
            (
                chosen_source,
                tuple(
                    lock_keys(
                        tapes[chosen_source][len(history) - len(path) - 1]["keys"]
                    )
                ),
            )
        )
    path.reverse()
    witness = verify_witness(seed, path, cap, tapes, tick, rules)
    assert (
        witness["attack"] + witness["payable"]
        == credit
        >= max(whole.values())
        >= whole[baseline + "#" + base_arm]
    )
    return dict(
        seed=seed,
        horizon=cap,
        sources=len(tapes),
        complete_paths=len(whole),
        branch_states=choices,
        baseline=whole[baseline + "#" + base_arm],
        whole_best=max(whole.values()),
        envelope=credit,
        **witness,
        path=path,
    )


def main():
    from chain_audit import shapes_and_kicks
    from public_pressure_verify import move_board

    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--all-timed", action="store_true")
    selection.add_argument("--from-receipt", type=Path)
    args = p.parse_args()
    frozen = (
        json.loads(args.from_receipt.read_bytes())["sources"]
        if args.from_receipt
        else None
    )
    games, hashes = ledger_sources(args.all_timed, frozen)
    rules = shapes_and_kicks()

    def tick(board, placed, keys):
        after, lines, spin, _ = move_board(board, placed, placed, keys, rules)
        return tuple(after), lines, spin

    result = defaultdict(list)
    for (group, seed), rows in games.items():
        r = envelope(group, seed, rows, tick, rules)
        result[group].append(r)
    with args.output.open("x") as stream:
        json.dump(dict(sources=hashes, groups=result), stream, separators=(",", ":"))
        stream.write("\n")
    for g, values in sorted(result.items()):
        print(
            g,
            len(values),
            {
                k: sum(v[k] for v in values)
                for k in (
                    "baseline",
                    "whole_best",
                    "envelope",
                    "attack",
                    "payable",
                    "branch_states",
                )
            },
        )


if __name__ == "__main__":
    main()
