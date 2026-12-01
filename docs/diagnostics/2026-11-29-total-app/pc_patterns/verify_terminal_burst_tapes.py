"""Replay terminal clear bursts against their frozen natural reset tapes."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import PIECES, landing, payable, seed_draws, shapes_and_kicks
from terminal_tsd_pc2 import pack, rows
from visible_survival_audit import core, real_replay


def check_atlas(atlas, rules):
    targets = {tuple(s) for s in atlas["targets"]}
    starts = {}
    counts = {}
    for group in atlas["arcs"]:
        seq = tuple(group["lines"])
        assert seq not in starts and seq and all(1 <= n <= 4 for n in seq)
        assert sum(seq) <= 4
        rest = starts[seq[1:]] if len(seq) > 1 else {0}
        initial = set()
        keys_seen = set()
        rows_before = (36 + 4) - sum(seq)
        for before, piece, after, spin, keys in group["actions"]:
            assert before.bit_count() == 10 * sum(seq) - 4 * len(seq)
            assert before >> (10 * (4 - sum(seq))) << (10 * (4 - sum(seq))) == before
            assert after in rest and (spin or len(seq) == 1)
            assert 1 <= len(keys) <= 15 and keys[-1] == 10
            assert all(2 <= key <= 9 for key in keys[:-1])
            physical = before, piece, after, spin
            assert physical not in keys_seen
            keys_seen.add(physical)
            board = rows(before)
            pose, cells = landing(board, piece, keys, rules)
            assert pose[-1] == spin and (spin != 2 or piece == 6)
            for y, x in cells:
                assert rows_before <= y < 40 and not board[y] & (1 << x)
                board[y] |= 1 << x
            kept = [bits for bits in board if bits != 1023]
            assert len(kept) == 40 - seq[0]
            assert [0] * seq[0] + kept == rows(after)
            initial.add(before)
        starts[seq] = initial
        counts[",".join(map(str, seq))] = len(keys_seen)
    assert targets <= starts.keys() and all(sum(s) == 4 for s in targets)
    return counts


def witness_at(game, index, public_root, witness, rules, env):
    natural = game["trajectory"]
    assert index > 0 and not any(natural[index - 1]["board"])
    bank, combo = natural[index - 1]["effect"][:2]
    raw = tuple(PIECES.index(p) for p in seed_draws(game["seed"], len(natural) + 9))
    cursor = sum(
        1 + int(e["keys"][0] == 1 and not e["pieces_before"][1])
        for e in natural[:index]
    )
    hand = natural[index]["pieces_before"][1]
    word = raw[cursor : cursor + 10]
    assert list(word) == public_root["raw"] and hand == public_root["hold"] > 0
    assert natural[index]["pieces_before"] == [word[0], hand, *word[1:6]]
    assert bank >= 4 and cursor + 16 <= len(raw) and len(witness["keys"]) == 10
    replay = real_replay(game, index, witness["keys"], rules, env)
    start = 10 - len(witness["lines"])
    assert [e["effect"][2] for e in replay] == [0] * start + witness["lines"]
    assert not any(replay[-1]["board"])
    assert not any(e["break_bank"] or e["effect"][4] for e in replay)
    assert pack(replay[start - 1]["board"]) == witness["target"]
    assert replay[-1]["hold"] == witness["end_hold"]
    generated = sum(e["effect"][3] for e in replay)
    end_bank, end_combo = replay[-1]["effect"][:2]
    assert end_bank - bank == len(witness["lines"]) == witness["net_bank"]
    assert generated == witness["generated"]
    assert generated + payable(end_bank) - payable(bank) == witness["value"]
    assert end_combo == len(witness["lines"]) - 1
    rows_actual = natural[index : index + 10]
    final = rows_actual[-1]
    generated_actual = sum(e["effect"][3] for e in rows_actual)
    bank_actual, combo_actual = final["effect"][:2]
    credit_actual = generated_actual + payable(bank_actual) - payable(bank)
    assert credit_actual == public_root["factual_credit"]
    assert public_root["factual_empty"] == (not any(final["board"]))
    same = (
        not any(final["board"])
        and final["pieces_after"][1] == witness["end_hold"]
        and combo_actual == end_combo
    )
    return dict(
        credit=witness["value"],
        credit_actual=credit_actual,
        same_handoff=same,
        factual_cells=sum(m.bit_count() for m in final["board"]),
        end_combo=end_combo,
        incoming_combo=combo,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("atlas", "cohort", "source", "pilot", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    payload = {
        key: getattr(args, key).read_bytes()
        for key in ("atlas", "cohort", "source", "pilot")
    }
    digests = {key: sha256(source).hexdigest() for key, source in payload.items()}
    atlas = json.loads(gzip.decompress(payload["atlas"]))
    cohort = json.loads(payload["cohort"])
    source = json.loads(payload["source"])
    pilot = json.loads(payload["pilot"])
    assert pilot["atlas_sha256"] == digests["atlas"]
    assert pilot["cohort_sha256"] == digests["cohort"]
    assert cohort["source_sha256"] == digests["source"]
    rules, env = shapes_and_kicks(), core()
    counts = check_atlas(atlas, rules)
    result = dict(hashes=digests, atlas_edge_counts=counts, arms={})
    print("atlas", counts, flush=True)
    for arm, games in cohort["arms"].items():
        counts = Counter()
        verified = []
        for reg, got, game in zip(games, pilot["arms"][arm], source[arm], strict=True):
            assert reg["seed"] == got["seed"] == game["seed"]
            reg_roots = reg["entries"][:1] if pilot["first_only"] else reg["entries"]
            for root, row in zip(reg_roots, got["entries"], strict=True):
                lock = row["lock"]
                assert lock == root["lock"]
                if pilot["first_only"]:
                    assert not any(
                        section["pieces_before"][1]
                        and game["trajectory"][i - 1]["effect"][0] >= 4
                        and not any(game["trajectory"][i - 1]["board"])
                        for i, section in enumerate(game["trajectory"][: lock - 1])
                        if i and i + 10 <= game["locks"]
                    )
                counts["roots"] += 1
                old = bool(root["options"])
                counts["earlier_family"] += old
                witness = row["witness"]
                if witness is None:
                    assert "9" not in root["options"]
                    if old:
                        counts["earlier_only"] += 1
                    continue
                answer = witness_at(game, lock - 1, root, witness, rules, env)
                verified.append(dict(seed=reg["seed"], lock=lock, **answer))
                counts["bursts"] += 1
                counts["new_vs_earlier_family"] += not old
                counts["above_13"] += answer["credit"] > 13
                counts["beat_factual"] += answer["credit"] > answer["credit_actual"]
                counts["positive_same_handoff"] += answer["same_handoff"] and (
                    answer["credit"] > answer["credit_actual"]
                )
                counts["core_keys_including_prefix"] += lock - 1 + 10
        result["arms"][arm] = dict(counts=counts, witnesses=verified)
        print(arm, dict(counts), flush=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
