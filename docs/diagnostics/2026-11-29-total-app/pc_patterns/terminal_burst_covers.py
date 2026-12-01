"""Count exact startup tilings and lawful bag stocks for terminal-clear targets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from ctypes import CDLL, POINTER, c_size_t, c_uint32, c_uint64
from functools import cache
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import PIECES, score, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import rows, tiles


UNIT = (0, *(1 << (4 * i) for i in range(7)))
FULL = 127
THRESHOLDS = (0, 14, 16)
REVERSE = [int(f"{x:010b}"[::-1], 2) for x in range(1024)]


def available(mask):
    return (i for i in range(1, 8) if mask & (1 << (i - 1)))


@cache
def raw_prefix(n):
    if not n:
        return {(mask, 0) for mask in range(1, FULL + 1)}
    return {
        ((mask or FULL) ^ (1 << (p - 1)), inv + UNIT[p])
        for mask, inv in raw_prefix(n - 1)
        for p in available(mask or FULL)
    }


@cache
def prefix_stocks(n):
    result = defaultdict(set)
    for rem, raw in raw_prefix(n):
        for hand in range(1, 8):
            result[rem, hand].add(raw)
            if raw & (15 * UNIT[hand]):
                result[rem, hand].update(raw - UNIT[hand] + h for h in UNIT[1:])
    return result


@cache
def suffix_possible(word, mask, hand):
    if not word:
        return True
    legal = mask or FULL
    piece, tail = word[0], word[1:]
    for active in available(legal):
        after = legal ^ (1 << (active - 1))
        if active == piece and suffix_possible(tail, after, hand):
            return True
        if piece == hand and suffix_possible(tail, after, active):
            return True
    return False


@cache
def usable_stocks(n, word):
    stock = set()
    for (mask, hand), values in prefix_stocks(n).items():
        if suffix_possible(word, mask, hand):
            stock.update(values)
    return stock


def check_supply():
    checks = {}
    for n in range(6, 9):
        expected = set()
        for start in range(1, FULL + 1):
            left = tuple(available(start))
            early = left if n > len(left) else ()
            bag = range(1, 8) if early else left
            for tail in combinations(bag, n - len(early)):
                remaining = FULL if early else start
                remaining ^= sum(1 << (piece - 1) for piece in tail)
                expected.add((remaining, sum(UNIT[p] for p in (*early, *tail))))
        assert expected == raw_prefix(n)
        checks[n] = len(expected)
    visited = 0
    for mask, h in product((1, 37, 83, 127), (1, 6)):
        nodes = {((), h, mask)}
        for _ in range(4):
            next_nodes = set()
            for prefix, held, remaining in nodes:
                bag = remaining or FULL
                for p in available(bag):
                    after = bag ^ (1 << (p - 1))
                    next_nodes.add(((*prefix, p), held, after))
                    next_nodes.add(((*prefix, held), p, after))
            nodes = next_nodes
        emitted = {prefix for prefix, *_ in nodes}
        for word in product(range(1, 8), repeat=4):
            assert suffix_possible(word, mask, h) == (word in emitted)
            visited += 1
    return dict(prefix_multisets=checks, tested_suffix_words=visited)


class CoverCounter:
    def __init__(self, native, geometry):
        self.native = CDLL(str(native.resolve()))
        self.options = [[] for _ in range(40)]
        for piece, footprints in geometry.items():
            for mask in footprints:
                self.options[(mask & -mask).bit_length() - 1].append(
                    (mask, UNIT[piece])
                )
        offsets, masks, units = [0], [], []
        for cell in self.options:
            for mask, unit in cell:
                masks.append(mask)
                units.append(unit)
            offsets.append(len(masks))
        self.offsets = (c_uint32 * len(offsets))(*offsets)
        self.masks = (c_uint64 * len(masks))(*masks)
        self.units = (c_uint32 * len(units))(*units)
        self.native.cover_catalog.argtypes = (
            POINTER(c_uint32),
            POINTER(c_uint64),
            POINTER(c_uint32),
        )
        self.native.cover_catalog.restype = None
        self.native.cover_catalog(self.offsets, self.masks, self.units)
        self.native.geometric_covers.argtypes = (c_uint64,)
        self.native.geometric_covers.restype = c_uint64
        self.native.covered_stocks.argtypes = (c_uint64, POINTER(c_uint32))
        self.native.covered_stocks.restype = c_size_t
        self.buffer = (c_uint32 * 1)()

    def count(self, mask):
        return self.native.geometric_covers(mask)

    def stocks(self, mask, count):
        if count > len(self.buffer):
            self.buffer = (c_uint32 * count)()
        assert self.native.covered_stocks(mask, self.buffer) == count
        return set(self.buffer[:count])

    def independent(self, mask):
        if not mask:
            return [0]
        codes = []
        for tile, unit in self.options[(mask & -mask).bit_length() - 1]:
            if tile & mask == tile:
                codes.extend(unit + stock for stock in self.independent(mask ^ tile))
        return codes


def high_words(sequence, atlas):
    tail = {0: {(): 0}}
    steps = len(sequence)
    for i in range(steps - 1, -1, -1):
        lines = sequence[i]
        points = {}
        for spin in range(4):
            (bank, _, attack), _, _ = score(lines, spin, i + 1 == steps, 4 + i, i - 1)
            points[spin] = (bank, attack + bank - (4 + i))
        layer = {}
        for board, piece, after, spin, _ in atlas[sequence[i:]]:
            bank, credit = points[spin]
            assert bank == 5 + i
            options = layer.setdefault(board, {})
            for word, back in tail[after].items():
                key = (piece, *word)
                options[key] = max(credit + back, options.get(key, 0))
        tail = layer
    return tail


def reflected(mask):
    mirror = sum(REVERSE[(mask >> i) & 1023] << i for i in (0, 10, 20, 30))
    return min(mask, mirror)


def terminal_keys(atlas, export, rules):
    layers = {
        seq: defaultdict(list)
        for seq in atlas
        if len(seq) <= 3 and seq not in {(2, 2), (3, 1)}
    }
    for seq, lookup in layers.items():
        for board, p, after, spin, keys in atlas[seq]:
            lookup[board, p].append((after, spin, tuple(keys)))

    @cache
    def follow(seq, word, board, index):
        if not seq:
            return (0, ()) if board == 0 else None
        options = []
        for after, spin, keys in layers[seq].get((board, word[0]), ()):
            rest = follow(seq[1:], word[1:], after, index + 1)
            if rest is not None:
                (bank, _, attack), _, _ = score(
                    seq[0], spin, not after, 4 + index, index - 1
                )
                options.append(
                    (
                        attack + bank - 4 - index + rest[0],
                        ((after, spin, keys), *rest[1]),
                    )
                )
        return min(options, key=lambda entry: (-entry[0], entry[1]), default=None)

    games = defaultdict(list)
    for seq, start, word, credit, stocks in export:
        value, path = follow(seq, word, start, 0)
        assert value == credit
        prior = rows(start)
        actions = []
        for piece, lines, (after, spin, keys) in zip(word, seq, path, strict=True):
            board, erased, found_spin, _ = move_board(prior, piece, piece, keys, rules)
            assert (board, erased, found_spin) == (rows(after), lines, spin)
            actions.append(dict(piece=piece, spin=spin, after=after, keys=keys))
            prior = board
        games[start].append(
            dict(
                lines=seq,
                word=word,
                credit=credit,
                actions=actions,
                prefix_counts=[
                    [(code >> (4 * i)) & 15 for i in range(7)] for code in stocks
                ],
            )
        )
    return [dict(mask=mask, options=games[mask]) for mask in sorted(games)]


def measure(raw, library, limit_export):
    atlas = {tuple(layer["lines"]): layer["actions"] for layer in raw["arcs"]}
    rules = shapes_and_kicks()
    probe = CoverCounter(library, tiles(rules[0]))
    union_at = {
        cut: {key: set() for key in ("targets", "tileable", "legal")}
        for cut in THRESHOLDS
    }
    results, export = [], []
    for seq in map(tuple, raw["targets"]):
        started = perf_counter()
        n = 10 - len(seq)
        layer = high_words(seq, atlas)
        totals = {
            cut: Counter(
                targets=0, tileable=0, typed_covers=0, legal=0, legal_board_words=0
            )
            for cut in THRESHOLDS
        }
        mirrors = {cut: set() for cut in THRESHOLDS}
        controls = set(
            sorted(layer, key=lambda m: (m * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))[:32]
        )
        for board, words in layer.items():
            assert board.bit_count() == 4 * n
            count = probe.count(board)
            stocks = probe.stocks(board, count) if count else set()
            if board in controls:
                checked = probe.independent(board)
                assert len(checked) == count and set(checked) == stocks
            admissible = [
                (word, credit)
                for word, credit in words.items()
                if stocks and not stocks.isdisjoint(usable_stocks(n, word))
            ]
            high = max(words.values())
            bag = max((value for _, value in admissible), default=-1)
            if limit_export and n == 7 and bag >= 16:
                for word, credit in admissible:
                    if credit >= 16:
                        cover = sorted(stocks & usable_stocks(n, word))
                        assert cover
                        export.append((seq, board, word, credit, cover))
            for cut, totals_at in totals.items():
                if high < cut:
                    continue
                totals_at["targets"] += 1
                union_at[cut]["targets"].add(board)
                if count:
                    totals_at.update(tileable=1, typed_covers=count)
                    union_at[cut]["tileable"].add(board)
                if bag >= cut:
                    totals_at.update(
                        legal=1, legal_board_words=sum(v >= cut for _, v in admissible)
                    )
                    mirrors[cut].add(reflected(board))
                    union_at[cut]["legal"].add(board)
        row = dict(
            lines=seq,
            builds=n,
            native_scalar_checks=len(controls),
            seconds=perf_counter() - started,
            thresholds={
                cut: {**value, "reflected_legal": len(mirrors[cut])}
                for cut, value in totals.items()
            },
        )
        print(json.dumps(row), flush=True)
        results.append(row)
    summary = dict(
        patterns=results,
        union={
            cut: {
                **{key: len(value) for key, value in group.items()},
                "reflected_legal": len({reflected(board) for board in group["legal"]}),
            }
            for cut, group in union_at.items()
        },
    )
    return summary, terminal_keys(atlas, export, rules) if limit_export else []


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("atlas", "library", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.export and args.export.exists():
        raise FileExistsError("Expected fresh census and export paths")
    payload = args.atlas.read_bytes()
    catalog = sha256(payload).hexdigest()
    supply = check_supply()
    result, export = measure(
        json.loads(gzip.decompress(payload)), args.library, args.export is not None
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as stream:
        json.dump(
            dict(atlas_sha256=catalog, supply_checks=supply, **result), stream, indent=2
        )
        stream.write("\n")
    if args.export:
        with args.export.open("xb") as dest:
            data = dict(
                atlas_sha256=catalog,
                prefix_pieces=PIECES[1:],
                builds=7,
                threshold=16,
                boards=export,
            )
            dest.write(
                gzip.compress(
                    (json.dumps(data, separators=(",", ":")) + "\n").encode(), mtime=0
                )
            )


if __name__ == "__main__":
    main()
