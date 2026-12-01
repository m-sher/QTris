"""Check that the published atlas retains every verified natural-tape witness."""

from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import shapes_and_kicks
from public_pressure_verify import move_board
from terminal_tsd_pc2 import pack, rows
from terminal_tsd_pc2_atlas import BUILDS, CATALOG_SHA, T, TRACE_SHA


def check_atlas(atlas, base):
    rules = shapes_and_kicks()
    assert atlas["catalog_sha256"] == base["catalog_sha256"] == CATALOG_SHA
    assert atlas["engine_sha256"] == base["engine_sha256"]
    targets = set()
    witnessed = 0
    for games in base["arms"].values():
        for game in games:
            for root in game["roots"]:
                if "witness" not in root:
                    continue
                witness = root["witness"]
                hold, board = root["shown"][1], 0
                tape = root["actual_hindsight_tape"]
                for depth, keys in enumerate(witness["keys"]):
                    active = tape[depth]
                    swap = keys[0] == 1
                    piece = hold if swap else active
                    expected, clears, spin, _ = move_board(
                        rows(board), active, hold, keys, rules
                    )
                    after = pack(expected)
                    if depth < BUILDS:
                        group = atlas["layers"][depth][str(board)]
                        assert not clears and [piece, after, keys[int(swap) :]] in group
                    elif depth == BUILDS:
                        assert piece == T and clears == 2 and spin == 2
                        candidates = atlas["finishes"][str(board)]
                        candidates = [
                            link
                            for link in candidates
                            if link[:2] == [after, keys[int(swap) :]]
                        ]
                        assert candidates and board == witness["target"]
                        targets.add(board)
                    else:
                        assert not after and clears == 2
                        assert [piece, keys[int(swap) :]] in [
                            link[2:] for link in candidates
                        ]
                    board, hold = after, active if swap else hold
                assert hold == witness["end_hold"]
                witnessed += 1
    return dict(witnesses_in_atlas=witnessed, represented_target_boards=len(targets))


def check_public(public, base):
    assert public["source_sha256"] == base["source_sha256"] == TRACE_SHA
    sampled = checked_locks = 0
    for arm, known in base["arms"].items():
        for a, b in zip(known, public["arms"][arm], strict=True):
            assert a["seed"] == b["seed"]
            for oracle, public_root in zip(a["roots"], b["roots"], strict=True):
                assert oracle["lock"] == public_root["lock"]
                roots = [public_root[k]["root"] for k in ("closed", "atlas", "union")]
                if all(root["stopped"] is None for root in roots):
                    assert (
                        roots[2]["total_future_suffixes"]
                        == roots[1]["total_future_suffixes"]
                        == roots[0]["total_future_suffixes"]
                    )
                    assert roots[2]["target_suffixes"] >= max(
                        root["target_suffixes"] for root in roots[:2]
                    )
                if public_root["atlas"]["continuation"]["status"] == "goal":
                    assert "witness" in oracle
                for graph in ("closed", "atlas", "union"):
                    checked_locks += public_root[graph]["continuation"]["played"]
                ranking = roots[1].get("first_action_rank")
                if ranking is not None:
                    assert all(edge["exact"] for edge in ranking)
                    assert (
                        max((edge["targets"] for edge in ranking), default=0)
                        == roots[1]["target_suffixes"]
                    )
                    sampled += 1
    return dict(full_rank_roots=sampled, public_path_checked_locks=checked_locks)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("hindsight", type=Path)
    p.add_argument("public", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    atlas_bytes = a.atlas.read_bytes()
    public_bytes = a.public.read_bytes()
    atlas, proof, public = map(
        lambda raw: json.loads(decompress(raw)),
        (atlas_bytes, a.hindsight.read_bytes(), public_bytes),
    )
    assert public["atlas_sha256"] == sha256(atlas_bytes).hexdigest()
    result = dict(
        **check_atlas(atlas, proof),
        **check_public(public, proof),
        public_sha256=sha256(decompress(public_bytes)).hexdigest(),
        atlas_sha256=public["atlas_sha256"],
    )
    with a.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(result)


if __name__ == "__main__":
    main()
