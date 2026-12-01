"""Test a publicly visible build followed by a full T-spin double and a PC double."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import payable, score, shapes_and_kicks
from mcts_pc_options import lock_keys
from public_pressure_verify import move_board
from retro_reentry import load_rollout
from terminal_tsd_pc2 import pack, rows, tiles


def solver(table):
    catalog = tiles(shapes_and_kicks()[0])
    finishes = defaultdict(dict)
    for r in table["routes"]:
        finishes[r["before"]][r["piece"]] = r["after_t"]
    engine = load_rollout()

    @lru_cache(maxsize=65536)
    def feasible(gap, inventory):
        if not inventory:
            return gap == 0
        piece, *rest = inventory
        return any(
            t & gap == t and feasible(gap ^ t, tuple(rest)) for t in catalog[piece]
        )

    @lru_cache(maxsize=16384)
    def moves(m, active, hold):
        batch = engine.enumerate([rows(m)], [(active, hold, 1, 2, 3, 4, 5)], [4], [-1])
        result = defaultdict(dict)
        for j, desc in enumerate(batch.moves):
            if batch.effects[j, 4] or any(batch.boards[j, :-4]):
                continue
            key = bool(desc[0]), int(batch.effects[j, 2]), int(desc[-1])
            result[key].setdefault(
                pack(batch.boards[j]), tuple(lock_keys(batch.keys[j].tolist()))
            )
        return result

    def inventories(raw, hold, n):
        states = [((), (), hold)]
        for active in raw[:n]:
            after = []
            for seq, swaps, h in states:
                after.append(((*seq, active), (*swaps, False), h))
                if h != active:
                    after.append(((*seq, h), (*swaps, True), active))
            states = after
        return states

    def render(mask, target, raw, hand, seq, swaps, i):
        active = raw[i]
        k = len(seq) - 2
        use = swaps[i]
        act = moves(mask, active, hand)
        h = active if use else hand
        if i == k:
            endpoint = finishes[target][seq[-1]]
            first = act.get((use, 2, 2), {}).get(endpoint)
            if first is None:
                return None
            for (swap, lines, spin), options in moves(endpoint, raw[i + 1], h).items():
                if swap == swaps[-1] and lines == 2 and 0 in options:
                    return [first, options[0]]
            return None
        inventory = tuple(sorted(seq[i + 1 : k]))
        for (swap, lines, spin), options in act.items():
            if swap != use or lines:
                continue
            for end, keys in options.items():
                if end & ~target or not feasible(target ^ end, inventory):
                    continue
                tail = render(end, target, raw, h, seq, swaps, i + 1)
                if tail is not None:
                    return [keys, *tail]
        return None

    def query(mask, raw, hold, n):
        targets = [m for m in finishes if m & mask == mask]
        result = {}
        static = False
        if not targets:
            return static, result
        for seq, swaps, end_hold in inventories(raw, hold, n):
            if seq[-2] != 6 or end_hold in result:
                continue
            for t in targets:
                if seq[-1] not in finishes[t] or not feasible(
                    t ^ mask, tuple(sorted(seq[:-2]))
                ):
                    continue
                static = True
                solution = render(mask, t, raw, hold, seq, swaps, 0)
                if solution is not None:
                    result[end_hold] = solution
                    break
        return static, result

    return query


def audit(game, query, rules):
    counts = Counter()
    roots = []
    t = game["trajectory"]
    for i in range(1, len(t)):
        event, prev = t[i], t[i - 1]
        bank, combo = prev["effect"][:2]
        if bank < 4 or not event["pieces_before"][1] or not any(prev["board"]):
            continue
        counts["mature_occupied"] += 1
        board = prev["board"]
        if any(board[:-4]):
            continue
        mask = pack(board)
        need = 32 - mask.bit_count()
        if not 0 <= need <= 16 or need % 4:
            continue
        n = need // 4 + 2
        if i + n > len(t):
            continue
        counts["size_height_horizon"] += 1
        active, h, *preview = event["pieces_before"]
        raw = [active, *preview]
        feasible, offers = query(mask, raw, h, n)
        if feasible:
            counts["static_roots"] += 1
        if not offers:
            continue
        factual = t[i : i + n]
        factual_credit = (
            sum(e["effect"][3] for e in factual)
            + payable(factual[-1]["effect"][0])
            - payable(bank)
        )
        options = []
        for final_hold, path in offers.items():
            b, c, hold = bank, combo, h
            state = board
            generated = 0
            for j, keys in enumerate(path):
                before = raw[j]
                if keys[0] == 1:
                    held, hold = hold, before
                else:
                    held = before
                state, lines, spin, _ = move_board(state, before, held, keys, rules)
                if j < n - 2:
                    assert lines == 0
                elif j == n - 2:
                    assert lines == 2 and spin == 2
                else:
                    assert lines == 2 and not any(state)
                (b, c, attack), _, _ = score(
                    lines, spin, lines and not any(state), b, c
                )
                generated += attack
            assert hold == final_hold
            credit = generated + payable(b) - payable(bank)
            options.append(
                dict(
                    hold=hold,
                    generated=generated,
                    bank_delta=b - bank,
                    combo=c,
                    credit=credit,
                    keys=path,
                )
            )
        stock = sum(x.bit_count() for x in factual[-1]["board"])
        roots.append(
            dict(
                lock=i + 1,
                n=n,
                reason=event["decision_reason"],
                bank=bank,
                combo=combo,
                factual_credit=factual_credit,
                factual_stock=stock,
                factual_hold=factual[-1]["pieces_after"][1],
                factual_bank=factual[-1]["effect"][0],
                factual_combo=factual[-1]["effect"][1],
                factual_keys=tuple(lock_keys(event["keys"])),
                options=options,
            )
        )
    counts["executable_roots"] = len(roots)
    return dict(seed=game["seed"], locks=game["locks"], counts=counts, roots=roots)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new output")
    query = solver(json.loads(args.catalog.read_bytes()))
    rules = shapes_and_kicks()
    report = dict(
        catalog_sha256=sha256(args.catalog.read_bytes()).hexdigest(), sources={}
    )
    for source in args.sources:
        payload = source.read_bytes()
        document = json.loads(payload)
        arms = ("episodes",) if "episodes" in document else ("selected", "paired_fit")
        result = {}
        report["sources"][source.name] = dict(
            sha256=sha256(payload).hexdigest(), arms=result
        )
        for arm in arms:
            result[arm] = []
            for g in document[arm]:
                row = audit(g, query, rules)
                result[arm].append(row)
                print(source.stem, arm, row["seed"], row["counts"], flush=True)
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
