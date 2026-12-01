"""Test development-only depth-four burst edges on disjoint public openings."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path

from burst_depth4_catalog import origins
from chain_audit import payable
from retro_book import score_lock
from terminal_tsd_pc2_public import (
    Book,
    NativePublic,
    P,
    ROOT,
    PackedBook,
    atlas_book,
    board_key,
    closed2649,
    core,
    load_library,
    native_library,
    public_path,
    query,
    records,
    rows,
    shapes_and_kicks,
    variants,
)
from visible_survival_audit import real_replay
from burst_public_value import overlay


def graph_edges(raw):
    for d, b, a, p, n, base, keys in raw:
        yield from variants(
            (d, board_key(rows(b))),
            (d + 1, board_key(rows(a))),
            p,
            n,
            base,
            tuple(keys),
        )


def host_prefix(records, missing):
    keep = set(missing)
    added = []
    for depth in reversed(range(4)):
        layer = [r for r in records if r[0] == depth and r[2] in keep]
        added.extend(layer)
        keep = {r[1] for r in layer}
    return added


def known_routes(book, indices, board, raw, hand, combo):
    start = indices.get((10 - len(raw), board_key(rows(board))))
    if start is None:
        return None

    @lru_cache(maxsize=None)
    def visit(node, step, held, c):
        if step == len(raw):
            return (0, ()) if book.nodes[node] == (10, ()) else None
        active = raw[step]
        winner = None
        for swap, p, h in ((False, active, held), (True, held, active)):
            for (after, lines, base), keys in book.edges.get((node, p, swap), ()):
                b, next_c, attack = score_lock(4, c, lines, base)
                if b < 4:
                    continue
                tail = visit(after, step + 1, h, next_c)
                if tail:
                    got = attack + payable(b) - 4 + tail[0], (keys, *tail[1])
                    if winner is None or got[0] > winner[0]:
                        winner = got
        return winner

    return visit(start, 0, hand, combo)


def visible_depth4(game, anchors, before, after, old_idx, new_idx, rules, env):
    output = []
    trace = game["trajectory"]
    counts = Counter()
    for i, mask, _ in origins(game):
        counts["eligible"] += 1
        if mask not in anchors:
            continue
        counts["registered_anchor"] += 1
        turn = i + 4
        active, hold, *preview = trace[turn]["pieces_before"]
        raw = (active, *preview)
        bank, combo = trace[turn - 1]["effect"][:2]
        baseline = known_routes(before, old_idx, mask, raw, hold, combo)
        treatment = known_routes(after, new_idx, mask, raw, hold, combo)
        assert treatment or not baseline
        old = baseline[0] if baseline else 0
        new = treatment[0] if treatment else 0
        assert new >= old
        actual = trace[turn : turn + 6]
        actual_credit = (
            sum(x["effect"][3] for x in actual)
            + payable(actual[-1]["effect"][0])
            - payable(bank)
        )
        row = dict(
            lock=turn + 1,
            origin=mask,
            known=raw,
            hold=hold,
            base=old,
            extended=new,
            factual=actual_credit,
            factual_empty=not any(actual[-1]["board"]),
        )
        if new > old:
            keys = treatment[1]
            proof = real_replay(game, turn, keys, rules, env)
            assert len(proof) == 6 and not any(proof[-1]["board"])
            assert not any(e["break_bank"] for e in proof)
            attack = sum(x["effect"][3] for x in proof)
            end_bank, end_combo = proof[-1]["effect"][:2]
            assert attack + payable(end_bank) - payable(bank) == new
            row.update(
                keys=keys,
                generated=attack,
                net_bank=payable(end_bank) - payable(bank),
                same_handoff=(
                    not any(actual[-1]["board"])
                    and proof[-1]["hold"] == actual[-1]["pieces_after"][1]
                    and end_combo == actual[-1]["effect"][1]
                ),
            )
            counts["core_keys"] += turn + 6
        output.append(row)
    return dict(counts=counts, rows=output)


def empty_contexts(game):
    from chain_audit import PIECES, seed_draws
    from revealed_survival_audit import masks

    tape = tuple(PIECES.index(p) for p in seed_draws(game["seed"], game["locks"] + 15))
    cursor = 0
    for i, (e, remainder) in enumerate(
        zip(game["trajectory"], masks(game["trajectory"]), strict=True)
    ):
        hand = e["pieces_before"][1]
        raw = tape[cursor : cursor + 16]
        assert e["pieces_before"] == [raw[0], hand, *raw[1:6]]
        cursor += 1 + int(not hand and e["keys"][0] == 1)
        if not i or not hand or i + 10 > game["locks"]:
            continue
        bank, combo = game["trajectory"][i - 1]["effect"][:2]
        if bank >= 4 and not any(game["trajectory"][i - 1]["board"]):
            yield i, raw, (raw[:6], remainder, hand, bank, combo)


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("catalog", "source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--all", action="store_true")
    p.add_argument("--visible-only", action="store_true")
    args = p.parse_args()
    if args.output.exists() or (args.all and args.visible_only):
        p.error("Use a fresh output and one empty-seam scope")
    source_bytes, catalog_bytes = args.source.read_bytes(), args.catalog.read_bytes()
    source = json.loads(source_bytes)
    catalog = json.loads(gzip.decompress(catalog_bytes))
    source_sha = sha256(source_bytes).hexdigest()
    anchors = set(catalog["discovery"]["anchors"])
    arms = ("selected", "paired_fit")
    seeds = {g["seed"] for arm in arms for g in source[arm]}
    assert seeds == set(source["seeds"]) and seeds.isdisjoint(catalog["seeds"])
    ninth = P / "terminal_tsd_pc2_prefix_atlas01.json.gz"
    burst = P / "burst_discovery_overlay01.json.gz"
    control = json.loads((P / "burst_discovery_public02.json").read_bytes())
    value14 = json.loads((P / "burst_public_value01.json").read_bytes())
    assert control["hashes"] == {
        "prefix": sha256(ninth.read_bytes()).hexdigest(),
        "discovery": sha256(burst.read_bytes()).hexdigest(),
        "source": source_sha,
    }
    assert value14["inputs"] == {
        "ninth": control["hashes"]["prefix"],
        "burst": control["hashes"]["discovery"],
        "source": source_sha,
    }
    closed, closed_hashes = closed2649()
    assert closed_hashes == control["closed"] == value14["closed"]
    old_records = [
        *records(closed),
        *atlas_book(json.loads(gzip.decompress(ninth.read_bytes()))),
        *overlay(json.loads(gzip.decompress(burst.read_bytes()))),
    ]
    before = Book(old_records)
    old_idx = {node: i for i, node in enumerate(before.nodes)}
    missing = sorted(m for m in anchors if (4, board_key(rows(m))) not in old_idx)
    suffix = list(graph_edges(catalog["suffix_records"]))
    prefix = list(graph_edges(host_prefix(catalog["prefix_records"], missing)))
    prefix_edges = len(prefix)
    after = Book([*old_records, *prefix, *suffix])
    new_idx = {node: i for i, node in enumerate(after.nodes)}
    del old_records, prefix, suffix
    native_path = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    native_sha = sha256(native_path.read_bytes()).hexdigest()
    assert native_sha == control["native"]
    rules, env = shapes_and_kicks(), core()
    report = dict(
        catalog_sha256=sha256(catalog_bytes).hexdigest(),
        source_sha256=source_sha,
        baseline=control["hashes"],
        native_sha256=native_sha,
        missing_old_anchors=missing,
        host_prefix_edges=prefix_edges,
        nodes=[len(before.nodes), len(after.nodes)],
        all_empty_seams=args.all,
        visible_only=args.visible_only,
        arms={},
    )
    with NativePublic(load_library(native_path), PackedBook(after)) as planner:
        for arm in arms:
            games = report["arms"][arm] = []
            for game, base13, base14 in zip(
                source[arm], control["arms"][arm], value14["arms"][arm], strict=True
            ):
                assert game["seed"] == base13["seed"] == base14["seed"]
                direct = visible_depth4(
                    game, anchors, before, after, old_idx, new_idx, rules, env
                )
                indexed = {row["lock"]: row for row in base13["roots"]}
                empty = []
                if not args.visible_only:
                    for i, raw, ctx in empty_contexts(game):
                        lock = i + 1
                        o = indexed[lock]
                        targets = (13, 14) if lock == base14["lock"] else (13,)
                        witness = {}
                        for target in targets:
                            old = (
                                o["extended"]
                                if target == 13
                                else base14["results"]["burst"]["14"]
                            )
                            action, receipt = query(
                                planner,
                                planner.book.roots,
                                *ctx,
                                target,
                                ms=2500,
                                nodes=10000000,
                            )
                            path = public_path(
                                game,
                                i,
                                raw,
                                ctx,
                                planner,
                                action,
                                receipt,
                                rules,
                                env,
                                credit_target=target,
                            )
                            base_target = (
                                old["root"]["target_suffixes"]
                                if target == 13
                                else old["targets"]
                            )
                            mass = (
                                old["root"]["total_future_suffixes"]
                                if target == 13
                                else old["total"]
                            )
                            if receipt["stopped"] is None:
                                assert receipt["total_future_suffixes"] == mass
                                assert receipt["target_suffixes"] >= base_target
                            witness[target] = dict(
                                base_targets=base_target,
                                worlds=mass,
                                base_status=old["continuation"]["status"],
                                root=receipt,
                                path=path,
                            )
                        empty.append(dict(lock=lock, results=witness))
                        if not args.all:
                            break
                games.append(dict(seed=game["seed"], depth4=direct, empty=empty))
                print(arm, game["seed"], direct["counts"], len(empty), flush=True)
                tmp = args.output.with_suffix(".partial")
                tmp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
                tmp.replace(args.output)


if __name__ == "__main__":
    main()
