"""Find ten-lock routes to a full T-spin double followed by a perfect clear."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import cache, lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from mcts_pc_options import lock_keys
from retro_reentry import load_rollout
from terminal_tsd_pc2 import pack, rows, tiles
from visible_survival_audit import core, real_replay

CATALOG_SHA = "8538e5a405dbc7fd1f643edb11d00972b01451908012d04842eeb066a606b016"
TRACE_SHA = "870111000bb32a4955fdde469464ecacc8545a65ee3cfb31f7fbbe66cff98b53"
BUILDS = 8
HORIZON = 10
T = 6


def unit(piece):
    return 1 << (4 * (piece - 1))


def stock(pieces):
    return sum(unit(piece) for piece in pieces)


def contains(inventory, piece):
    return bool(inventory & (15 * unit(piece)))


def choices(active, held):
    yield active, held, False
    if active != held:
        yield held, active, True


def played_keys(keys, swap):
    if not swap:
        return keys
    if len(keys) < 15:
        return (1, *keys)
    return None


class Family:
    def __init__(self, table, rules):
        self.engine = load_rollout()
        self.by_first = [[] for _ in range(40)]
        for piece, placements in tiles(rules[0]).items():
            for tile in placements:
                self.by_first[(tile & -tile).bit_length() - 1].append((piece, tile))
        self.finishes = defaultdict(list)
        for item in table["routes"]:
            self.finishes[item["before"]].append(item)
        self.inventories = defaultdict(list)
        for target, links in self.finishes.items():
            assert target.bit_count() == 32
            for link in links:
                for inv in self.covers(target):
                    self.inventories[link["piece"], inv].append(link)

    @cache
    def covers(self, gap):
        if not gap:
            return {0: 1}
        result = Counter()
        for piece, tile in self.by_first[(gap & -gap).bit_length() - 1]:
            if tile & gap == tile:
                for inv, count in self.covers(gap ^ tile).items():
                    result[inv + unit(piece)] += count
        return result

    @lru_cache(maxsize=100_000)
    def build_moves(self, before, piece):
        graph = self.engine.enumerate(
            [rows(before)], [(piece, 0, 1, 2, 3, 4, 5)], [4], [-1]
        )
        result = {}
        for i, descriptor in enumerate(graph.moves):
            if descriptor[0] or graph.effects[i, 4] or graph.effects[i, 2]:
                continue
            if any(graph.boards[i, :-4]):
                continue
            after = pack(graph.boards[i])
            assert after & before == before and (after ^ before).bit_count() == 4
            result.setdefault(after, lock_keys(graph.keys[i].tolist()))
        return result

    def opportunities(self, raw, held):
        available = stock((*raw, held))
        if not contains(available, T):
            return
        available -= unit(T)
        for end_piece in range(1, 8):
            if not contains(available, end_piece):
                continue
            after = available - unit(end_piece)
            for end_hold in range(1, 8):
                if not contains(after, end_hold):
                    continue
                build_stock = after - unit(end_hold)
                for link in self.inventories.get((end_piece, build_stock), ()):
                    yield link, build_stock, end_hold

    def route(self, raw, hold, link, inventory, end_hold):
        target = link["before"]
        terminal = tuple(link["t_keys"]), tuple(link["keys"])

        @cache
        def visit(before, depth, held, remaining):
            if depth == BUILDS:
                assert before == target and remaining == 0
                for piece, hand, swap in choices(raw[depth], held):
                    if piece != T:
                        continue
                    first = played_keys(terminal[0], swap)
                    if first is None:
                        continue
                    for final, reserve, swap in choices(raw[depth + 1], hand):
                        if final == link["piece"] and reserve == end_hold:
                            second = played_keys(terminal[1], swap)
                            if second is not None:
                                return (first, second)
                return None
            for piece, hand, swap in choices(raw[depth], held):
                if not contains(remaining, piece):
                    continue
                residual = remaining - unit(piece)
                for after, path in self.build_moves(before, piece).items():
                    if after & target != after or residual not in self.covers(
                        target ^ after
                    ):
                        continue
                    keys = played_keys(path, swap)
                    if keys is None:
                        continue
                    later = visit(after, depth + 1, hand, residual)
                    if later is not None:
                        return (keys, *later)
            return None

        return visit(0, 0, hold, inventory)

    def solve(self, raw, held):
        static_options = 0
        for link, inventory, end_hold in self.opportunities(raw, held):
            static_options += 1
            path = self.route(raw, held, link, inventory, end_hold)
            if path is not None:
                return static_options, dict(
                    target=link["before"], end_hold=end_hold, keys=path
                )
        return static_options, None


def credit(events, bank):
    return (
        sum(event["effect"][3] for event in events)
        + payable(events[-1]["effect"][0])
        - payable(bank)
    )


def audit(game, family, rules, environment):
    trace = game["trajectory"]
    raw = tuple(PIECES.index(p) for p in seed_draws(game["seed"], len(trace) + 8))
    cursor = 0
    result = []
    for i, event in enumerate(trace):
        hold = event["pieces_before"][1]
        shown = (raw[cursor], hold, *raw[cursor + 1 : cursor + 6])
        assert tuple(event["pieces_before"]) == shown
        tape = raw[cursor : cursor + HORIZON]
        cursor += 1 + int(event["keys"][0] == 1 and not hold)
        if not i or not hold or i + HORIZON > len(trace):
            continue
        before = trace[i - 1]
        bank = before["effect"][0]
        if bank < 4 or any(before["board"]):
            continue
        since = perf_counter()
        possible, witness = family.solve(tape, hold)
        elapsed = (perf_counter() - since) * 1000
        moves = trace[i : i + HORIZON]
        row = dict(
            lock=i + 1,
            shown=shown,
            bank=bank,
            actual_hindsight_tape=tape,
            ms=elapsed,
            statically_possible=bool(possible),
            factual_reason=moves[0]["decision_reason"],
            factual_credit=credit(moves, bank),
            factual_empty=not any(moves[-1]["board"]),
        )
        if witness:
            replay = real_replay(game, i, witness["keys"], rules, environment)
            assert pack(replay[7]["board"]) == witness["target"]
            assert [r["effect"][2] for r in replay] == [0] * BUILDS + [2, 2]
            assert not any(replay[-1]["board"]) and not any(
                r["break_bank"] for r in replay
            )
            assert replay[-1]["hold"] == witness["end_hold"]
            assert credit(replay, bank) == 13
            row["witness"] = dict(
                **witness,
                generated=sum(r["effect"][3] for r in replay),
                bank_gain=replay[-1]["effect"][0] - bank,
            )
        result.append(row)
    return dict(seed=game["seed"], roots=result)


def inputs(catalog, trace):
    a, b = catalog.read_bytes(), trace.read_bytes()
    assert sha256(a).hexdigest() == CATALOG_SHA and sha256(b).hexdigest() == TRACE_SHA
    evidence = json.loads(trace.with_name(trace.stem + "_verified.json").read_bytes())
    assert evidence["source_sha256"] == TRACE_SHA
    return json.loads(a), json.loads(b)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output")
    table, source = inputs(args.catalog, args.trace)
    rules, environment = shapes_and_kicks(), core()
    family = Family(table, rules)
    root = Path(__file__).resolve().parents[4] / "tetrisenv/TetrisEnv"
    library = next(root.glob("b2b_search*.so"), root / "b2b_search.so")
    receipt = dict(
        catalog_sha256=CATALOG_SHA,
        source_sha256=TRACE_SHA,
        engine_sha256=sha256(library.read_bytes()).hexdigest(),
        targets=len(family.finishes),
        statically_tileable=sum(bool(family.covers(m)) for m in family.finishes),
        typed_covers=sum(sum(family.covers(m).values()) for m in family.finishes),
        worlds="actual tape granted at entry",
        arms={},
    )
    pending = args.out.with_suffix(".partial")
    for arm in ("selected", "paired_fit"):
        receipt["arms"][arm] = []
        for game in source[arm]:
            row = audit(game, family, rules, environment)
            receipt["arms"][arm].append(row)
            pending.write_text(json.dumps(receipt, separators=(",", ":")) + "\n")
            roots = row["roots"]
            print(
                arm,
                game["seed"],
                len(roots),
                sum(x["statically_possible"] for x in roots),
                sum("witness" in x for x in roots),
                flush=True,
            )
    assert "tensorflow" not in sys.modules
    pending.rename(args.out)


if __name__ == "__main__":
    main()
