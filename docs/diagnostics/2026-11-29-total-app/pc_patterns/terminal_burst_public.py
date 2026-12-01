"""Certify occupied-board burst finishes using only pieces visible at the root."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import payable, shapes_and_kicks
from terminal_burst_tapes import build_index, needed_suffix_words, solve
from terminal_tsd_pc2 import pack
from tsd_pc2_flexible_tapes import Flexible
from visible_survival_audit import core, real_replay


PANEL_SHA256 = "870111000bb32a4955fdde469464ecacc8545a65ee3cfb31f7fbbe66cff98b53"


def public_roots(game):
    trace = game["trajectory"]
    for i, event in enumerate(trace[1:], 1):
        before = trace[i - 1]
        bank, combo = before["effect"][:2]
        active, hold, *preview = event["pieces_before"]
        if bank < 4 or not hold or any(before["board"][:-4]):
            continue
        board = pack(before["board"])
        cells = board.bit_count()
        if cells not in (16, 20, 24, 28, 32):
            continue
        n = 10 - cells // 4
        if i + n > len(trace):
            continue
        yield i, board, tuple((active, *preview)[:n]), hold, bank, combo


def factual_row(trace, i, n, initial_bank):
    window = trace[i : i + n]
    last = window[-1]
    bank, combo = last["effect"][:2]
    generated = sum(e["effect"][3] for e in window)
    net = payable(bank) - payable(initial_bank)
    return dict(
        generated=generated,
        net_bank=net,
        credit=generated + net,
        hold=last["pieces_after"][1],
        combo=combo,
        cells=sum(b.bit_count() for b in last["board"]),
    )


def checked(game, i, n, bank, path, actual, rules, env):
    replay = real_replay(game, i, path["keys"], rules, env)
    start = n - len(path["lines"])
    assert len(replay) == n <= 6
    assert [e["effect"][2] for e in replay] == [0] * start + list(path["lines"])
    assert not any(replay[-1]["board"])
    assert not any(e["break_bank"] or e["effect"][4] for e in replay)
    generated = sum(e["effect"][3] for e in replay)
    end_bank, combo = replay[-1]["effect"][:2]
    assert end_bank - bank == len(path["lines"])
    hold = replay[-1]["hold"]
    assert hold == path["end_hold"]
    net = payable(end_bank) - payable(bank)
    same = (actual["cells"], actual["hold"], actual["combo"]) == (0, hold, combo)
    return dict(
        **path,
        generated=generated,
        net_bank=net,
        credit=generated + net,
        combo=combo,
        equal_handoff=same,
    )


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("atlas", "source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--limit", type=int, default=4)
    args = p.parse_args()
    if args.output.exists() or args.limit < 1:
        p.error("Use a fresh output and choose at least one source seed")
    source_bytes = args.source.read_bytes()
    assert sha256(source_bytes).hexdigest() == PANEL_SHA256
    atlas_bytes = args.atlas.read_bytes()
    source = json.loads(source_bytes)["selected"][: args.limit]
    atlas = json.loads(gzip.decompress(atlas_bytes))
    registered = [(g, list(public_roots(g))) for g in source]
    lengths = {len(seq) for seq in atlas["targets"]}
    wanted = needed_suffix_words(
        lengths,
        ((raw, hold) for _, roots in registered for _, _, raw, hold, _, _ in roots),
    )
    index, index_counts = build_index(atlas, wanted)
    rules, env = shapes_and_kicks(), core()
    helper = Flexible(dict(pc=[], tsd=[], builds=[]), rules)
    result = dict(
        source_sha256=PANEL_SHA256,
        atlas_sha256=sha256(atlas_bytes).hexdigest(),
        index_counts=index_counts,
        seeds=[g["seed"] for g in source],
        games=[],
    )
    for game, roots in registered:
        counts = Counter()
        offers = []
        for i, board, raw, hold, bank, combo in roots:
            counts["eligible"] += 1
            first = solve(index, helper, raw, hold, board, incoming_combo=combo)
            if first is None:
                continue
            actual = factual_row(game["trajectory"], i, len(raw), bank)
            direct = checked(game, i, len(raw), bank, first, actual, rules, env)
            paths = {"public": direct}
            if direct["end_hold"] != actual["hold"]:
                held = solve(
                    index,
                    helper,
                    raw,
                    hold,
                    board,
                    desired_hold=actual["hold"],
                    incoming_combo=combo,
                )
                if held:
                    paths["ending_hold"] = checked(
                        game, i, len(raw), bank, held, actual, rules, env
                    )
            if not actual["cells"] and not any(
                path["equal_handoff"] for path in paths.values()
            ):
                # This query only measures whether the factual handoff is reproducible.
                match = solve(
                    index,
                    helper,
                    raw,
                    hold,
                    board,
                    desired_hold=actual["hold"],
                    incoming_combo=combo,
                    desired_combo=actual["combo"],
                )
                if match:
                    paths["equal_handoff"] = checked(
                        game, i, len(raw), bank, match, actual, rules, env
                    )
                    assert paths["equal_handoff"]["equal_handoff"]
            counts["offer"] += 1
            counts["public_witnesses"] += len(paths)
            counts["core_keys"] += (i + len(raw)) * len(paths)
            reason = game["trajectory"][i]["decision_reason"]
            counts["ordinary_mcts"] += reason == "anytime_mcts"
            counts["public_higher_credit"] += direct["credit"] > actual["credit"]
            counts["ending_hold_matches"] += any(
                path["end_hold"] == actual["hold"] for path in paths.values()
            )
            counts["positive_equal_handoff"] += any(
                path["equal_handoff"] and path["credit"] > actual["credit"]
                for path in paths.values()
            )
            offers.append(
                dict(
                    lock=i + 1,
                    n=len(raw),
                    reason=reason,
                    bank=bank,
                    combo=combo,
                    factual=actual,
                    paths=paths,
                )
            )
        result["games"].append(dict(seed=game["seed"], counts=counts, offers=offers))
        print(game["seed"], dict(counts), flush=True)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
