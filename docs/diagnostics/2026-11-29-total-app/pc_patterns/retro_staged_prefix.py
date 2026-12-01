"""Discover PC10 prefixes that preserve escape routes across public reveals."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import sys

from chain_audit import PIECES, landing, score, seed_draws, shapes_and_kicks
from column_pc_repair import ColumnPC
from known_book_keycheck import core
from mcts_pc_options import digest, independent_step, lock_keys, public_roots
from retro_bellman import reveal_sequences
from retro_book import payable, revealed
from retro_close import audit_edges
from retro_cold import NativePublic
from retro_drought_approach import Move, production
from retro_merge import board_key
from retro_reentry import load_rollout
from retro_rollout_helpers import load_graph, step_book
from retro_tile_order import covers
from retro_transforms import expand_nodes
from retro_warm import PackedBook, load_library


TARGET = 12
WIDTH = 128
PREFIXES = 12
GROUPS = 3
CHILDREN = 12


def ordinal(*values):
    return sha256(json.dumps(values).encode()).digest()


def contexts(path, per_seed, rules):
    data = json.loads(path.read_bytes())
    out = []
    for game in data["episodes"]:
        seed = game["seed"]
        raw = tuple(map(PIECES.index, seed_draws(seed, game["locks"] + 18)))
        cursor = 0
        available = []
        for i, board, bank, combo, pieces, mask in public_roots(game, rules):
            visible = (pieces[0], *pieces[2:])
            assert raw[cursor : cursor + 6] == visible
            if not any(board) and pieces[1] and bank >= 4 and i + 10 <= game["locks"]:
                available.append(
                    dict(
                        seed=seed,
                        lock=i + 1,
                        public=(visible, mask, pieces[1], bank, combo),
                        actual=raw[cursor : cursor + 17],
                    )
                )
            keys = lock_keys(game["trajectory"][i]["keys"])
            cursor += 1 + (keys[0] == 1 and not pieces[1])
        available.sort(key=lambda r: ordinal("staged-prefix-v1", seed, r["lock"]))
        out.extend(available[:per_seed])
    return out


def stream(root, hidden):
    visible, mask, *_ = root["public"]
    remaining = revealed(mask, hidden)
    tail = tuple(piece for piece in range(1, 8) if remaining & (1 << (piece - 1)))
    return (*visible, *hidden, *tail, *range(1, 8))


def exact(native, node, public, target=TARGET):
    action, receipt = native.decide(
        (node,),
        *public,
        target,
        deadline=perf_counter() + 8,
        nodes=20_000_000,
    )
    if receipt["stopped"] is not None:
        raise RuntimeError("Exact graph evaluation did not resolve")
    return action, receipt


def sig(action):
    if action:
        return action.board, action.held, action.lines, action.base, action.keys[0] == 1
    return None


def dead_reveals(native, root):
    lost = Counter()

    def visit(node, public, target, depth):
        visible, mask, hold, bank, combo = public
        action, stats = exact(native, node, public, target)
        mass, won = stats["total_future_suffixes"], stats["target_suffixes"]
        if won == 0:
            lost[depth] += mass
        elif won < mass:
            assert depth < 4 and action is not None and action.consumed == 1
            b, c, _, attack, _ = step_book(action, bank, combo)["effect"]
            need = target - attack - payable(b) + payable(bank)
            for more, remaining in reveal_sequences(mask, 1):
                visit(
                    action.states[0],
                    ((*visible[1:], *more), remaining, action.held, b, c),
                    need,
                    depth + 1,
                )
        return mass - won

    want = visit(native.book.roots[0], root["public"], TARGET, 0)
    assert sum(lost.values()) == want
    return lost


def fixed_value(native, root, candidate):
    visible, mask, hold, bank, combo = root["public"]
    b, c, _, generated, _ = step_book(candidate, bank, combo)["effect"]
    credit = generated + payable(b) - payable(bank)
    return sum(
        exact(
            native,
            candidate.states[0],
            ((*visible[1:], *more), after, candidate.held, b, c),
            TARGET - credit,
        )[1]["target_suffixes"]
        for more, after in reveal_sequences(mask, 1)
    )


def evaluate(native, root, first=None, fixed=False):
    visible, _, hold, _, _ = root["public"]
    action, receipt = exact(native, native.book.roots[0], root["public"])
    report = {
        key: receipt[key]
        for key in (
            "total_future_suffixes",
            "completed_suffixes",
            "target_suffixes",
            "attempted_credit",
            "attempted_locks",
            "milliseconds",
            "keys",
        )
    }
    report["effect"] = sig(action)
    _, pc_receipt = exact(native, native.book.roots[0], root["public"], 0)
    report["any_pc_suffixes"] = pc_receipt["completed_suffixes"]
    if fixed and first:
        candidate = next(
            opt
            for opt in native.book.choices(native.book.roots, *visible[:2], hold)
            if sig(opt) == first
        )
        report["fixed_first_target"] = fixed_value(native, root, candidate)
    return report


def graph_play(native, root, raw, rules, environment=None):
    known, mask, hold, bank, combo = root["public"]
    board = [0] * 40
    start_bank = bank
    node = native.book.roots[0]
    earned, steps = 0, []
    for i in range(10):
        action, forecast = exact(
            native,
            node,
            (raw[i : i + 6], mask, hold, bank, combo),
            TARGET - earned - payable(bank) + payable(start_bank),
        )
        if action is None or forecast["target_suffixes"] == 0:
            break
        row = step_book(action, bank, combo)
        board, bank, combo, hold = independent_step(
            board, raw[i], hold, bank, combo, row, rules
        )
        earned += row["effect"][3]
        mask = revealed(mask, raw[i + 6 : i + 7])
        steps.append(row)
        node = action.states[0]
    if environment and steps:
        original = known, root["public"][2], [0] * 40, start_bank, root["public"][4]
        production(environment, root["seed"], original, raw, dict(steps=steps))
    return dict(
        locks=len(steps),
        completed=len(steps) == 10 and not any(board),
        credit=earned + payable(bank) - payable(start_bank),
        keys=[s["keys"] for s in steps],
    )


@dataclass(frozen=True)
class Prefix:
    board: tuple
    hold: int
    bank: int
    combo: int
    credit: int = 0
    moves: tuple = ()
    cost: float = 0


def native_children(engine, parents, visible, depth):
    tail = visible[depth:]
    batch = engine.enumerate(
        [r.board for r in parents],
        [(tail[0], r.hold, *tail[1:], *([1] * depth)) for r in parents],
        [r.bank for r in parents],
        [r.combo for r in parents],
    )
    seen = {}
    for owner, p in enumerate(parents):
        for i in range(batch.offsets[owner], batch.offsets[owner + 1]):
            bank, combo, lines, attack, died = map(int, batch.effects[i])
            if died or bank < p.bank or batch.boards[i, :-4].any():
                continue
            board = tuple(map(int, batch.boards[i]))
            held = int(batch.next_pieces[i, 1])
            k = board, held, bank, combo
            earned = p.credit + attack + payable(bank) - payable(p.bank)
            if k in seen and seen[k].credit >= earned:
                continue
            move = Move(
                board,
                held,
                bank,
                combo,
                lines,
                attack,
                lock_keys(batch.keys[i].tolist()),
            )
            seen[k] = Prefix(
                board,
                held,
                bank,
                combo,
                earned,
                (*p.moves, move),
                float(batch.board_cost[i]),
            )
    return list(seen.values())


def diverse(paths, limit):
    groups = defaultdict(list)
    for p in sorted(paths, key=lambda x: (x.cost - 3 * x.credit, x.board, x.hold)):
        opening = p.moves[0]
        shape = opening.board, opening.hold
        groups[shape].append(p)
    ranked = []
    while groups and len(ranked) < limit:
        for shape in list(groups):
            ranked.append(groups[shape].pop(0))
            if not groups[shape]:
                del groups[shape]
            if len(ranked) == limit:
                break
    return ranked


def static_support(prefix, raw):
    cells = sum(row.bit_count() for row in prefix.board)
    height, extra = divmod(cells + 4 * len(raw), 10)
    if extra or not height or any(prefix.board[:-height]):
        return False
    board = sum(
        row << (10 * y) for y, row in enumerate(reversed(prefix.board[-height:]))
    )
    inventory = sum(1 << (4 * (piece - 1)) for piece in (*raw, prefix.hold))
    return covers(((1 << (10 * height)) - 1) ^ board, inventory, height)


def teacher_groups(native, root, maximum, rules, adaptive):
    visible, mask, *_ = root["public"]
    groups = []
    for hidden, tail_mask in sorted(
        reveal_sequences(mask, 3),
        key=lambda item: ordinal(root["seed"], item[0]),
    ):
        finals = tuple(p[0] for p, _ in reveal_sequences(tail_mask, 1))
        if adaptive or len(finals) >= 2:
            groups.append((hidden, finals))
        if len(groups) >= maximum:
            break
    baseline = {}
    for hidden, finals in groups:
        for last in finals:
            raw = stream(root, (*hidden, last))
            result = graph_play(native, root, raw, rules)
            baseline[(*hidden, last)] = (
                result["completed"] and result["credit"] >= TARGET
            )
    return groups, baseline


def path_value(witnesses):
    return (
        sum(w[0] for w in witnesses),
        len(witnesses),
        sum(w[2].credit + w[3].credit for w in witnesses),
    )


def shared_policy(witnesses, ply=0):
    if not witnesses:
        return []
    if ply == 4:
        return [max(witnesses, key=lambda w: w[2].credit + w[3].credit)]
    actions = defaultdict(lambda: defaultdict(list))
    for w in witnesses:
        _, raw, prefix, _ = w
        actions[prefix.moves[ply].keys][raw[ply]].append(w)
    return max(
        (
            [w for group in children.values() for w in shared_policy(group, ply + 1)]
            for children in actions.values()
        ),
        key=path_value,
    )


def discover(native, engine, solver, root, rules, args):
    began = perf_counter()
    visible, _, hold, bank, combo = root["public"]
    groups, baseline = teacher_groups(
        native, root, args.groups, rules, args.adaptive_prefix
    )
    minimum = 1 if args.adaptive_prefix else 2
    frontier = [Prefix((0,) * 40, hold, bank, combo)]
    widths = []
    for depth in range(3):
        candidates = native_children(engine, frontier, visible, depth)
        widths.append(len(candidates))
        frontier = diverse(candidates, WIDTH if depth < 2 else 3 * WIDTH)
    ranked = []
    for p in frontier:
        supported = sum(
            sum(static_support(p, (*visible[3:], *hidden, last)) for last in finals)
            >= minimum
            for hidden, finals in groups
        )
        if supported:
            ranked.append((supported, p))
    ranked.sort(key=lambda item: (-item[0], item[1].cost - 3 * item[1].credit))
    status = Counter()
    all_proofs = []
    best = None
    prefix_sample = [p for _, p in ranked[: args.prefixes]]
    for p in prefix_sample:
        child_list = native_children(engine, [p], visible, 3)
        branches = {}
        for hidden, finals in groups:
            rated = []
            for c in child_list:
                good = [
                    piece
                    for piece in finals
                    if static_support(c, (*visible[4:], *hidden, piece))
                ]
                if len(good) >= minimum and any(
                    not baseline[(*hidden, a)] for a in good
                ):
                    rated.append((len(good), c, good))
            rated.sort(key=lambda ent: (-ent[0], ent[1].cost - 3 * ent[1].credit))
            best_group = None
            for _, c, choices in rated[:CHILDREN]:
                proofs = []
                for last in choices:
                    tail = (*visible[4:], *hidden, last)
                    result = solver.solve(
                        c.board,
                        tail,
                        c.hold,
                        c.bank,
                        c.combo,
                        locks=6,
                        deadline=perf_counter() + args.child_ms / 1000,
                        min_credit=max(0, TARGET - c.credit),
                        max_nodes=100_000,
                    )
                    status[result.status] += 1
                    if result.plan:
                        proofs.append((last, result.plan))
                        if args.adaptive_prefix:
                            raw = (*hidden, last)
                            all_proofs.append((not baseline[raw], raw, c, result.plan))
                newly = sum(not baseline[(*hidden, last)] for last, _ in proofs)
                status["candidate_with_strict_proof"] += bool(proofs)
                status["candidate_with_shared_strict_proof"] += len(proofs) >= 2
                group_rank = newly, len(proofs), sum(path.credit for _, path in proofs)
                if (
                    newly
                    and len(proofs) >= 2
                    and (best_group is None or group_rank > best_group[0])
                ):
                    best_group = group_rank, c, proofs
            if best_group:
                branches[hidden] = best_group
        if not branches:
            continue
        quality = (
            sum(q[0][0] for q in branches.values()),
            len(branches),
            sum(q[0][1] for q in branches.values()),
            p.credit,
        )
        if best is None or quality > best[0]:
            best = quality, p, branches
    report = dict(
        **root,
        world_groups=len(groups),
        sampled_worlds=len(baseline),
        baseline_worlds=sum(baseline.values()),
        enumerated=widths,
        ranked_prefixes=len(ranked),
        tried_prefixes=len(prefix_sample),
        searches=status,
        milliseconds=(perf_counter() - began) * 1000,
    )
    if args.adaptive_prefix:
        paths = shared_policy(all_proofs)
        quality = path_value(paths)
        report["best_supported_group"] = quality
        report["distinct_missed_proofs"] = len({w[1] for w in all_proofs if w[0]})
        return paths if quality[0] >= 2 else None, report
    if best is not None:
        _, _, branches = best
        return [
            (not baseline[(*hidden, last)], (*hidden, last), child, plan)
            for hidden, (_, child, proofs) in branches.items()
            for last, plan in proofs
        ], report
    return best, report


def certify(book, root, paths, rules, environment, index):
    visible, mask, hold, bank, combo = root["public"]
    coords = []
    traces = []
    placements = {}
    for missed, hidden, child, plan in paths:
        raw = stream(root, hidden)
        moves = [
            *child.moves,
            *(
                Move(
                    step.board,
                    step.hold,
                    step.bank,
                    step.combo,
                    step.lines,
                    step.attack,
                    step.keys,
                )
                for step in plan.steps
            ),
        ]
        board, h, b, c = [0] * 40, hold, bank, combo
        credit = 0
        new = []
        for i, move in enumerate(moves):
            if i < 4:
                history = i, hidden[:i]
                assert placements.setdefault(history, move.keys) == move.keys
            use_hold = move.keys[0] == 1
            kind = h if use_hold else raw[i]
            pose, _ = landing(board, kind, move.keys[int(use_hold) :], rules)
            row = move.record()
            _, base, _ = score(move.lines, pose[-1], not any(move.board), b, c)
            after, b, c, h = independent_step(board, raw[i], h, b, c, row, rules)
            assert b == move.bank and h == move.hold
            source, destination = (i, board_key(board)), (i + 1, board_key(after))
            coords.append(
                (source, kind, use_hold, destination, move.lines, base, move.keys)
            )
            before, following = index.get(source), index.get(destination)
            if (
                before is None
                or following is None
                or not any(
                    effect == (following, move.lines, base)
                    for effect, _ in book.edges.get((before, kind, use_hold), ())
                )
            ):
                new.append(i + 1)
            board = after
            credit += move.attack
        credit += payable(b) - payable(bank)
        assert len(moves) == 10 and not any(board) and credit >= TARGET
        original = visible, hold, [0] * 40, bank, combo
        production(
            environment,
            root["seed"],
            original,
            raw,
            dict(
                steps=[move.record() for move in moves],
            ),
        )
        traces.append(
            dict(
                revealed=hidden[:3],
                last=hidden[3],
                newly_supported=missed,
                credit=credit,
                new_locks=new,
                keys=[m.keys for m in moves],
            )
        )
    return coords, dict(found=path_value(paths), routes=traces)


def graft(book, coords):
    old = set(book.nodes)
    new = {n for edge in coords for n in (edge[0], edge[3])}
    expand_nodes(book, new - old)
    ids = {n: i for i, n in enumerate(book.nodes)}
    mapping = defaultdict(dict)
    added = []
    for source, kind, use_hold, target, lines, base, keys in coords:
        a, b = ids[source], ids[target]
        branch = a, kind, use_hold
        if branch not in mapping:
            mapping[branch] = dict(book.edges.get(branch, ()))
        identity = b, lines, base
        if identity in mapping[branch]:
            continue
        mapping[branch][identity] = keys
        added.append((a, kind, use_hold, b, lines, base, keys))
    for b, entries in mapping.items():
        book.edges[b] = tuple(sorted(entries.items()))
    assert audit_edges(book, added, 157902, len(added)) == len(added)
    book.choices.cache_clear()
    return dict(new_boards=sorted(new - old), edges=added)


def restore_coordinates(book, added):
    nodes = sorted(
        set(book.nodes) | {(d, tuple(board)) for d, board in added["new_boards"]}
    )
    return [
        (nodes[a], kind, use_hold, nodes[b], lines, base, tuple(keys))
        for a, kind, use_hold, b, lines, base, keys in added["edges"]
    ]


def probe_proof_starts(native, proof_roots):
    reports = []
    for root in proof_roots:
        visible, _, hold, _, _ = root["public"]
        keys = tuple(root["proof"]["routes"][0]["keys"][0])
        action = next(
            (
                opt
                for opt in native.book.choices(native.book.roots, *visible[:2], hold)
                if opt.keys == keys
            ),
            None,
        )
        reports.append(
            dict(
                seed=root["seed"],
                lock=root["lock"],
                keys=keys,
                target=fixed_value(native, root, action) if action else None,
            )
        )
    return reports


def compare(native, root, rules, environment, stage_audit, baseline=None):
    row = evaluate(
        native,
        root,
        baseline["effect"] if baseline else None,
        fixed=bool(baseline),
    )
    row["factual"] = graph_play(native, root, root["actual"], rules, environment)
    if stage_audit:
        row["first_impossible_after_reveals"] = dead_reveals(native, root)
    if baseline:
        assert row["target_suffixes"] >= baseline["target_suffixes"]
        assert row["any_pc_suffixes"] >= baseline["any_pc_suffixes"]
        assert (
            not baseline["effect"]
            or row["fixed_first_target"] >= baseline["target_suffixes"]
        )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in (
        "book",
        "closure",
        "overlay",
        "native",
        "repair",
        "training",
        "report",
    ):
        p.add_argument(field, type=Path)
    p.add_argument("holdout", nargs="+", type=Path)
    p.add_argument("--training-limit", type=int, default=8)
    p.add_argument("--child-ms", type=float, default=10)
    p.add_argument("--prefixes", type=int, default=PREFIXES)
    p.add_argument("--groups", type=int, default=GROUPS)
    p.add_argument("--adaptive-prefix", action="store_true")
    p.add_argument("--stage-audit", action="store_true")
    p.add_argument("--frozen-graft", type=Path)
    p.add_argument("--holdout-per-seed", type=int, default=1)
    args = p.parse_args()
    if args.report.exists():
        p.error("Use a fresh output filename")
    rules, environment = shapes_and_kicks(), core()
    discovered = contexts(args.training, 1, rules)[: args.training_limit]
    heldout = [
        r for path in args.holdout for r in contexts(path, args.holdout_per_seed, rules)
    ]
    assert not ({r["seed"] for r in discovered} & {r["seed"] for r in heldout})
    book = load_graph(args.book, args.closure, args.overlay)
    idx = {n: i for i, n in enumerate(book.nodes)}
    library = load_library(args.native)
    solver, engine = ColumnPC(args.repair), load_rollout()
    coords, receipts, proof_roots = [], [], []
    if args.frozen_graft:
        prior = json.loads(args.frozen_graft.read_bytes())
        for path in (
            args.book,
            args.closure,
            args.overlay,
            args.native,
            args.repair,
            args.training,
            *args.holdout,
        ):
            assert prior["hashes"][path.name] == digest(path)
        seen = {(r["seed"], r["lock"]) for r in prior["cohorts"]}
        heldout = [r for r in heldout if (r["seed"], r["lock"]) not in seen]
        assert {r["seed"] for r in heldout}.isdisjoint(
            r["seed"] for r in prior["reports"]
        )
        coords = restore_coordinates(book, prior["added"])
        proof_roots = [r for r in prior["reports"] if "proof" in r]
        discovered = []
    roots = discovered + heldout
    with NativePublic(library, PackedBook(book), 20) as native:
        for root in discovered:
            candidate, row = discover(native, engine, solver, root, rules, args)
            if candidate:
                route, evidence = certify(
                    book, root, candidate, rules, environment, idx
                )
                if any(trace["new_locks"] for trace in evidence["routes"]):
                    coords.extend(route)
                    row["proof"] = evidence
            receipts.append(row)
            print(
                "discovery",
                row["seed"],
                row["lock"],
                row.get("proof", {}).get("found"),
                row["ranked_prefixes"],
                row["searches"],
                round(row["milliseconds"]),
                flush=True,
            )
        baseline = [
            compare(native, root, rules, environment, args.stage_audit)
            for root in roots
        ]
        proof_before = probe_proof_starts(native, proof_roots)
    added = graft(book, coords)
    with NativePublic(library, PackedBook(book), 20) as native:
        changed = [
            compare(native, root, rules, environment, args.stage_audit, row)
            for root, row in zip(roots, baseline, strict=True)
        ]
        proof_after = probe_proof_starts(native, proof_roots)
    assert "tensorflow" not in sys.modules
    cohorts = [
        dict(
            cohort="discovery" if i < len(discovered) else "heldout",
            **root,
            baseline=base,
            extended=variant,
        )
        for i, (root, base, variant) in enumerate(
            zip(roots, baseline, changed, strict=True)
        )
    ]
    payload = json.dumps(
        dict(
            settings=dict(
                width=WIDTH,
                prefixes=args.prefixes,
                groups=args.groups,
                children=CHILDREN,
                child_ms=args.child_ms,
                adaptive_prefix=args.adaptive_prefix,
                stage_audit=args.stage_audit,
                holdout_per_seed=args.holdout_per_seed,
            ),
            hashes={
                q.name: digest(q)
                for q in (
                    args.book,
                    args.closure,
                    args.overlay,
                    args.native,
                    args.repair,
                    args.training,
                    *args.holdout,
                )
            },
            reports=receipts,
            added=added,
            cohorts=cohorts,
            proof_starts=[
                dict(baseline=b, expanded=a)
                for b, a in zip(proof_before, proof_after, strict=True)
            ],
            frozen_graft_sha256=digest(args.frozen_graft)
            if args.frozen_graft
            else None,
        ),
        separators=(",", ":"),
    )
    with args.report.open("x") as f:
        f.write(payload + "\n")
    print("added", len(added["edges"]), len(added["new_boards"]), flush=True)


if __name__ == "__main__":
    main()
