"""Replay the discovery graph and its public continuations from archived keys."""

from argparse import ArgumentParser
from collections import Counter
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

from chain_audit import PIECES, payable, score, seed_draws, shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import rows
from terminal_tsd_pc2_public import board_key, masks
from visible_survival_audit import core, real_replay

P = Path(__file__).resolve().parent
D = P.parent


def load(path, expected=None):
    data = path.read_bytes()
    assert expected is None or sha256(data).hexdigest() == expected
    return json.loads(decompress(data) if path.suffix == ".gz" else data)


def replay(g, i, keys, rules, env):
    played = real_replay(g, i, keys, rules, env)
    old_bank = g["trajectory"][i - 1]["effect"][0]
    final_bank = played[-1]["effect"][0]
    assert not any(event["break_bank"] for event in played)
    return (
        played,
        sum(event["effect"][3] for event in played)
        + payable(final_bank)
        - payable(old_bank),
    )


def discovery(overlay, rules, env):
    load(P / "tsd_pc2_suffix_atlas01.json.gz", overlay["atlas_sha256"])
    edge_counts = Counter()
    for depth, before, after, p, lines, base, keys in overlay["records"]:
        assert len(keys) <= 14 and before.bit_count() in (depth * 4, depth * 4 - 20)
        board, cleared, spin, swap = move_board(rows(before), p, p, keys, rules)
        assert board == rows(after) and lines == cleared and not swap
        _, verified_base, _ = score(lines, spin, bool(lines and not after), 4, -1)
        assert verified_base == base
        edge_counts[f"{lines}/{base}"] += 1
    seeds, witnesses = set(), 0
    for name, expected in overlay["discovery"].items():
        panel = load(P / name, expected)
        cohort = name.removeprefix("tsd_pc2_flexible_discovery_")
        source = load(
            D / f"public_finish_retile_closed2649_{cohort}", panel["source_sha256"]
        )
        for g, rec in zip(source["episodes"], panel["arms"]["episodes"], strict=True):
            assert g["seed"] == rec["seed"] and g["seed"] not in seeds
            seeds.add(g["seed"])
            trace = g["trajectory"]
            cursor = 0
            starts = []
            tape = [PIECES.index(p) for p in seed_draws(g["seed"], len(trace) + 12)]
            for event in trace:
                starts.append(cursor)
                cursor += 1 + int(
                    event["keys"][0] == 1 and not event["pieces_before"][1]
                )
            for root in rec["entries"]:
                i = root["lock"] - 1
                before, event = trace[i - 1 : i + 1]
                assert not any(before["board"]) and before["effect"][0] >= 4
                assert tape[starts[i] : starts[i] + 10] == root["raw"]
                assert event["pieces_before"] == [
                    root["raw"][0],
                    root["hold"],
                    *root["raw"][1:6],
                ]
                for time, witness in root["options"].items():
                    played, credit = replay(g, i, witness["keys"], rules, env)
                    clear_locks = [k for k, a in enumerate(played, 1) if a["effect"][2]]
                    assert clear_locks == [int(time), 10] and credit == 13
                    assert not any(played[-1]["board"])
                    assert played[-1]["hold"] == witness["end_hold"]
                    witnesses += 1
    assert sorted(seeds) == overlay["seeds"]
    return dict(seeds=len(seeds), witnesses=witnesses, edges=edge_counts)


def public(data, source, rules, env):
    summary = {}
    for label, games in data["arms"].items():
        probabilities, reached, replays, capped = [], 0, 0, 0
        for g, rec in zip(source[label], games, strict=True):
            assert g["seed"] == rec["seed"]
            trace, context = g["trajectory"], list(masks(g["trajectory"]))
            expected = [
                i + 1
                for i in range(1, len(trace) - 9)
                if trace[i]["pieces_before"][1]
                and trace[i - 1]["effect"][0] >= 4
                and not any(trace[i - 1]["board"])
            ]
            assert expected == [row["lock"] for row in rec["roots"]]
            for row in rec["roots"]:
                i = row["lock"] - 1
                p, h, *q = trace[i]["pieces_before"]
                assert (row["public"], row["hold"], row["mask"]) == (
                    [p, *q],
                    h,
                    context[i],
                )
                root = row["extended"]["root"]
                assert root["stopped"] is None
                probabilities.append(
                    root["target_suffixes"] / root["total_future_suffixes"]
                )
                capped += "extended_first_pass" in row
                cont = row["extended"]["continuation"]
                keys = cont["keys"]
                assert cont["played"] == len(keys)
                if not keys:
                    assert not cont["credit"] and not root["target_suffixes"]
                    continue
                played, credit = replay(g, i, keys, rules, env)
                assert credit == cont["credit"] and keys[0] == root["keys"]
                assert list(board_key(played[0]["board"])) == root["first_after"]
                assert played[0]["hold"] == root["first_hold"]
                goal = (
                    len(played) == 10 and not any(played[-1]["board"]) and credit >= 13
                )
                assert goal == (cont["status"] == "goal")
                reached += goal
                replays += len(keys)
        summary[label] = dict(
            roots=len(probabilities),
            probability=mean(probabilities),
            goals=reached,
            replay_locks=replays,
            capped_first_pass=capped,
        )
    return summary


def timed(data, source, rules, env):
    games = {g["seed"]: g for g in source["selected"]}
    assert len(data["rows"]) == len(games)
    wins = {"closed": [], "expanded": []}
    for row in data["rows"]:
        g = games.pop(row["seed"])
        i = row["lock"] - 1
        for label, r in row["results"].items():
            if r["keys"]:
                first, _ = replay(g, i, [r["keys"]], rules, env)
                assert list(board_key(first[0]["board"])) == r["board"]
                assert first[0]["hold"] == r["hold"] and r["eligible"] and r["exact"]
            wins[label].append(r["win"] / r["total"] if r["eligible"] else None)
    common = [
        [a, b]
        for a, b in zip(*wins.values(), strict=True)
        if a is not None and b is not None
    ]
    return dict(
        no_result={k: v.count(None) for k, v in wins.items()},
        non_returns_as_zero={k: mean(a or 0 for a in v) for k, v in wins.items()},
        common={
            k: mean(v) for k, v in zip(wins, zip(*common, strict=True), strict=True)
        },
        common_favored_union=sum(b > a for a, b in common),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = load(P / "tsd_discovery_public02.json")
    overlay = load(P / "tsd_discovery_overlay01.json.gz", data["hashes"]["discovery"])
    source = load(D / "live_fork_survival_confirm512_16.json", data["hashes"]["source"])
    load(P / "terminal_tsd_pc2_prefix_atlas01.json.gz", data["hashes"]["prefix"])
    assert not set(source["seeds"]) & set(overlay["seeds"])
    rules, env = shapes_and_kicks(), core()
    receipt = dict(
        discovery=discovery(overlay, rules, env),
        public=public(data, source, rules, env),
        timed=timed(load(P / "tsd_timed_entries01.json"), source, rules, env),
    )
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as f:
        json.dump(receipt, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
