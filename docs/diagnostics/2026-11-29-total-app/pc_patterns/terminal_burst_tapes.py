"""Find payable consecutive-clear bursts on natural ten-piece tapes from empty."""

from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import score, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2_atlas import choices, played_keys, stock, unit
from tsd_pc2_flexible_tapes import Flexible


@cache
def gain(seq, spins):
    bank, combo, attack = 4, -1, 0
    for i, (n, s) in enumerate(zip(seq, spins, strict=True)):
        (bank, combo, sent), _, _ = score(n, s, i == len(seq) - 1, bank, combo)
        attack += sent
    return attack + bank - 4


def suffix_plays(raw, hand):
    options = [((), (), hand)]
    for active in raw:
        options = [
            ((*p, piece), (*s, swap), new)
            for p, s, h in options
            for piece, new, swap in choices(active, h)
        ]
    return options


def selected_entries(game, first_only):
    return game["entries"][:1] if first_only else game["entries"]


def needed_suffix_words(lengths, positions):
    words = defaultdict(set)
    for raw, reserve in positions:
        for n in lengths:
            pos = len(raw) - n
            if pos < 0:
                continue
            for hand in {reserve, *raw[:pos]}:
                for word, _, _ in suffix_plays(raw[pos:], hand):
                    for k in range(1, n + 1):
                        words[k].add(word[-k:])
    return words


def queried_words(atlas, cohort, first_only):
    return needed_suffix_words(
        {len(s) for s in atlas["targets"]},
        (
            (tuple(root["raw"]), root["hold"])
            for games in cohort["arms"].values()
            for game in games
            for root in selected_entries(game, first_only)
        ),
    )


def build_index(atlas, wanted=None, *, minimum_credit=13):
    goals = {tuple(s) for s in atlas["targets"]}
    tails = {}
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for graph in atlas["arcs"]:
        seq = tuple(graph["lines"])
        previous = tails.get(seq[1:], {})
        parent = defaultdict(list)
        for b, p, after, s, keys in graph["actions"]:
            if len(keys) > 14:
                counts["requires_no_hold"] += 1
            suffixes = previous.get(after, ()) if len(seq) > 1 else [((), (), ())]
            for word, spins, steps in suffixes:
                w = (p, *word)
                if wanted is not None and w not in wanted[len(seq)]:
                    continue
                sc = (s, *spins)
                path = (tuple(keys), *steps)
                if seq not in goals:
                    parent[b].append((w, sc, path))
                else:
                    value = gain(seq, sc)
                    if value >= minimum_credit:
                        groups[len(seq)][w].append((value, b, path, seq))
                        counts[",".join(map(str, seq))] += 1
        if seq not in goals:
            tails[seq] = parent
    for words in groups.values():
        for opts in words.values():
            opts.sort(key=lambda a: (-a[0], a[1], a[2]))
    return groups, counts


def solve(
    index,
    helper,
    word,
    hold,
    origin=0,
    *,
    minimum_credit=13,
    desired_hold=None,
    incoming_combo=-1,
    desired_combo=None,
):
    best = None
    best_value = minimum_credit - 1
    for n, words in index.items():
        pos = len(word) - n
        if pos < 0:
            continue
        ending_combo = n - 1 if pos else incoming_combo + n
        if desired_combo is not None and ending_combo != desired_combo:
            continue
        available = stock((hold, *word[:pos]))
        for pre_hand in sorted({hold, *word[:pos]}):
            inv = available - unit(pre_hand)
            options = suffix_plays(word[pos:], pre_hand)
            for suffix, swaps, end_hold in options:
                if desired_hold is not None and end_hold != desired_hold:
                    continue
                for value, target, path, seq in words.get(suffix, ()):
                    if value <= best_value:
                        break
                    if origin & ~target or not helper.cover(target ^ origin, inv):
                        continue
                    tail = tuple(
                        played_keys(k, v) for k, v in zip(path, swaps, strict=True)
                    )
                    if None in tail:
                        continue
                    first = helper.prefix(
                        target, word[:pos], hold, pre_hand, inv, origin
                    )
                    if first is None:
                        continue
                    best = dict(
                        value=value,
                        target=target,
                        lines=seq,
                        end_hold=end_hold,
                        keys=(*first, *tail),
                    )
                    best_value = value
    return best


def checked(witness, raw, hold, rules):
    board = [0] * 40
    bank, combo, attack = 4, -1, 0
    k = 10 - len(witness["lines"])
    for j, keys in enumerate(witness["keys"]):
        a = raw[j]
        p = hold if keys[0] == 1 else a
        if keys[0] == 1:
            hold = a
        board, n, spin, _ = move_board(board, a, p, keys, rules)
        assert n == (0 if j < k else witness["lines"][j - k])
        if k <= j < 9:
            assert spin and any(board)
        if j == 9:
            assert not any(board)
        (bank, combo, sent), _, _ = score(n, spin, j == 9, bank, combo)
        attack += sent
    assert attack + bank - 4 == witness["value"] and hold == witness["end_hold"]
    return attack, bank - 4


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("atlas", "cohort", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--first-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    atlas = json.loads(gzip.decompress(args.atlas.read_bytes()))
    cohort = json.loads(args.cohort.read_bytes())
    rules = shapes_and_kicks()
    helper = Flexible(dict(pc=[], tsd=[], builds=[]), rules)
    index, counts = build_index(atlas, queried_words(atlas, cohort, args.first_only))
    report = dict(
        atlas_sha256=sha256(args.atlas.read_bytes()).hexdigest(),
        cohort_sha256=sha256(args.cohort.read_bytes()).hexdigest(),
        first_only=args.first_only,
        counts=counts,
        arms={},
    )
    print("index", dict(counts), flush=True)

    @cache
    def query(raw, hold):
        best = solve(index, helper, raw, hold)
        if best:
            att, bank = checked(best, raw, hold, rules)
            best.update(generated=att, net_bank=bank)
        return best

    for arm, games in cohort["arms"].items():
        result = report["arms"][arm] = []
        for g in games:
            rows = []
            for r in selected_entries(g, args.first_only):
                rows.append(
                    dict(lock=r["lock"], witness=query(tuple(r["raw"]), r["hold"]))
                )
            result.append(dict(seed=g["seed"], entries=rows))
            print(
                arm,
                g["seed"],
                len(rows),
                sum(bool(r["witness"]) for r in rows),
                flush=True,
            )
            tmp = args.output.with_suffix(".partial")
            tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
            tmp.replace(args.output)


if __name__ == "__main__":
    main()
