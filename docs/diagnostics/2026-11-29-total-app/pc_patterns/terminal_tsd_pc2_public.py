"""Compare the compiled TSD-to-PC2 atlas and closed2649 on public empty roots."""

from argparse import ArgumentParser
from collections import defaultdict
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from qtris.survival.live_pc10 import native_library
from retro_book import revealed, score_lock
from retro_close import load_overlay
from retro_cold import NativePublic
from retro_merge import MergedBook, board_key
from retro_transforms import load_transforms
from retro_warm import PackedBook, load_library
from revealed_survival_audit import masks, offers
from terminal_tsd_pc2 import rows
from terminal_tsd_pc2_atlas import CATALOG_SHA, HORIZON, T, TRACE_SHA
from terminal_tsd_pc2_compile import FORMAT
from visible_survival_audit import core, real_replay

P = Path(__file__).resolve().parent
ROOT = P.parents[3]


class Book:
    def __init__(self, records):
        self.nodes = tuple(
            sorted({(d, b) for origin, end, *_ in records for d, b in (origin, end)})
        )
        indices = {node: i for i, node in enumerate(self.nodes)}
        self.roots = (indices[0, ()],)
        edges = defaultdict(dict)
        for before, after, piece, clears, base, keys in records:
            keys = tuple(keys)
            swap = keys[0] == 1
            edge = indices[after], clears, base
            branch = edges[indices[before], piece, swap]
            prior = branch.get(edge)
            if prior is None or (len(keys), keys) < (len(prior), prior):
                branch[edge] = keys
        self.edges = {
            branch: tuple(sorted(arcs.items())) for branch, arcs in edges.items()
        }

    def done(self, states):
        return self.nodes[states[0]] == (HORIZON, ())


def records(book):
    for (source, piece, _), arcs in book.edges.items():
        for (target, clears, base), keys in arcs:
            yield book.nodes[source], book.nodes[target], piece, clears, base, keys


def variants(before, after, piece, clears, base, keys):
    yield before, after, piece, clears, base, keys
    if len(keys) < 15:
        yield before, after, piece, clears, base, (1, *keys)


def atlas_book(atlas):
    for depth, layer in enumerate(atlas["layers"]):
        for before, edges in layer.items():
            origin = depth, board_key(rows(int(before)))
            for piece, mask, keys in edges:
                yield from variants(
                    origin, (depth + 1, board_key(rows(mask))), piece, 0, 0, keys
                )
    for before, finishes in atlas["finishes"].items():
        origin = 8, board_key(rows(int(before)))
        for after_t, t_keys, piece, pc_keys in finishes:
            middle = 9, board_key(rows(after_t))
            yield from variants(origin, middle, T, 2, 5, t_keys)
            yield from variants(middle, (10, ()), piece, 2, 6, pc_keys)


def closed2649():
    base = (P / "retro_capture192_book.json").read_bytes()
    book = MergedBook(json.loads(base))
    closure = P / "retro_closure_full01.json.gz"
    book_sha = sha256(base).hexdigest()
    load_overlay(book, closure, book_sha)
    growth = P / "retro_retile_closed2649_01.json.gz"
    load_transforms(book, growth, book_sha, sha256(closure.read_bytes()).hexdigest())
    return book, {
        "capture": book_sha,
        "closure": sha256(closure.read_bytes()).hexdigest(),
        "retile": sha256(growth.read_bytes()).hexdigest(),
    }


def query(
    planner, node, shown, mask, held, bank, combo, target, *, ms=1000, nodes=3_000_000
):
    return planner.decide(
        node,
        shown,
        mask,
        held,
        bank,
        combo,
        target,
        nodes=nodes,
        deadline=perf_counter() + ms / 1000,
    )


def root_actions(planner, shown, mask, held, bank, combo, expected):
    book = planner.book
    root = book.roots[0]
    result = []
    for swap in (False, True):
        if swap and shown[0] == held:
            continue
        kind = held if swap else shown[0]
        after_hold = shown[0] if swap else held
        for (node, cleared, base), keys in book.edges.get((root, kind, swap), ()):
            assert cleared == base == 0
            target = completed = mass = 0
            exact = True
            for revealed_piece in offers(mask):
                after_mask = revealed(mask, [revealed_piece])
                _, branch = query(
                    planner,
                    (node,),
                    (*shown[1:], revealed_piece),
                    after_mask,
                    after_hold,
                    bank,
                    -1,
                    13,
                )
                if branch["stopped"] is not None:
                    exact = False
                    break
                target += branch["target_suffixes"]
                completed += branch["completed_suffixes"]
                mass += branch["total_future_suffixes"]
            result.append(
                dict(
                    keys=keys,
                    after=book.nodes[node][1],
                    held=after_hold,
                    exact=exact,
                    targets=target if exact else None,
                    completions=completed if exact else None,
                    mass=mass if exact else None,
                )
            )
    if all(r["exact"] for r in result):
        assert (
            max((r["targets"] for r in result), default=0)
            == expected["target_suffixes"]
        )
        assert all(r["mass"] == expected["total_future_suffixes"] for r in result)
    return sorted(
        result,
        key=lambda r: (
            r["targets"] is None,
            -(r["targets"] or 0),
            len(r["keys"]),
            r["keys"],
        ),
    )


def public_path(
    game,
    index,
    raw,
    context,
    planner,
    first,
    root_result,
    rules,
    environment,
    *,
    credit_target=13,
):
    shown, mask, held, bank, combo = context
    board = ()
    node = planner.book.roots
    path = []
    modeled = []
    total = 0
    stopped = None
    for offset in range(HORIZON):
        assert shown == raw[offset : offset + 6]
        if offset:
            action, evidence = query(
                planner, node, shown, mask, held, bank, combo, credit_target - total
            )
        else:
            action, evidence = first, root_result
        if evidence["stopped"] is not None:
            stopped = evidence["stopped"]
            break
        if action is None or not evidence["target_suffixes"]:
            break
        assert action.consumed == 1
        next_bank, next_combo, attack = score_lock(
            bank, combo, action.lines, action.base
        )
        total += attack + payable(next_bank) - payable(bank)
        board, held, bank, combo = action.board, action.held, next_bank, next_combo
        path.append(action.keys)
        modeled.append((board, held, bank, combo, attack))
        node = action.states
        if offset + 1 == HORIZON:
            break
        next_piece = raw[offset + 6]
        mask = revealed(mask, [next_piece])
        shown = (*shown[1:], next_piece)
    status = stopped or (
        "goal"
        if len(path) == HORIZON and not board and total >= credit_target
        else "no_route"
    )
    if path:
        replay = real_replay(game, index, path, rules, environment)
        for actual, forecast in zip(replay, modeled, strict=True):
            assert (
                board_key(actual["board"]),
                actual["hold"],
                *actual["effect"][:2],
                actual["effect"][3],
            ) == forecast
            assert not actual["break_bank"]
    return dict(status=status, played=len(path), keys=path, credit=total)


def study(game, planners, rules, environment, rank=False, retry_locks=()):
    trace = game["trajectory"]
    tape = tuple(PIECES.index(p) for p in seed_draws(game["seed"], len(trace) + 10))
    cursor = 0
    result = []
    for i, (event, remaining) in enumerate(zip(trace, masks(trace), strict=True)):
        held = event["pieces_before"][1]
        raw = tape[cursor : cursor + HORIZON + 6]
        assert event["pieces_before"] == [raw[0], held, *raw[1:6]]
        cursor += 1 + int(event["keys"][0] == 1 and not held)
        if not i or not held or i + HORIZON > len(trace):
            continue
        previous = trace[i - 1]
        bank, combo = previous["effect"][:2]
        if any(previous["board"]) or bank < 4:
            continue
        if retry_locks and i + 1 not in retry_locks:
            continue
        shown = raw[:6]
        context = shown, remaining, held, bank, combo
        row = dict(lock=i + 1, public=shown, hold=held, mask=remaining)
        for label, planner in planners.items():
            limits = dict(ms=2000, nodes=10_000_000) if retry_locks else {}
            action, outcome = query(planner, planner.book.roots, *context, 13, **limits)
            if action is not None:
                outcome.update(first_after=action.board, first_hold=action.held)
            if rank and label == "atlas" and not result and outcome["stopped"] is None:
                outcome["first_action_rank"] = root_actions(planner, *context, outcome)
            routed = public_path(
                game, i, raw, context, planner, action, outcome, rules, environment
            )
            row[label] = dict(root=outcome, continuation=routed)
        result.append(row)
    return dict(seed=game["seed"], roots=result)


def retry_union(source, receipt, planner, rules, environment):
    for arm, games in receipt["arms"].items():
        for original, previous in zip(source[arm], games, strict=True):
            assert original["seed"] == previous["seed"]
            capped = {
                r["lock"]: r for r in previous["roots"] if r["union"]["root"]["stopped"]
            }
            if not capped:
                continue
            revised = study(
                original, {"union": planner}, rules, environment, retry_locks=capped
            )
            for result in revised["roots"]:
                root = capped[result["lock"]]
                root["union_first_pass"] = root["union"]
                root["union"] = result["union"]
                print(
                    arm,
                    original["seed"],
                    result["lock"],
                    result["union"]["root"],
                    flush=True,
                )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--rank", action="store_true")
    p.add_argument("--retry", type=Path)
    args = p.parse_args()
    if args.out.exists() or not 1 <= args.count <= 16:
        p.error("Choose a fresh output and a valid seed count")
    a, raw = (path.read_bytes() for path in (args.atlas, args.trace))
    assert sha256(raw).hexdigest() == TRACE_SHA
    data = json.loads(decompress(a))
    assert data["format"] == FORMAT and data["catalog_sha256"] == CATALOG_SHA
    source = json.loads(raw)
    closed, fingerprints = closed2649()
    atlas = list(atlas_book(data))
    native = native_library(
        P / "retro_bellman_anytime.cpp",
        ROOT / "build/pc10",
        headers=(P / "retro_bellman_native_v2.cpp",),
    )
    lib = load_library(native)
    union = Book([*records(closed), *atlas])
    from contextlib import ExitStack

    rules, environment = shapes_and_kicks(), core()
    if args.retry:
        receipt = json.loads(args.retry.read_bytes())
        assert receipt["atlas_sha256"] == sha256(a).hexdigest()
        assert receipt["source_sha256"] == TRACE_SHA
        assert receipt["planner_sha256"] == sha256(native.read_bytes()).hexdigest()
        with NativePublic(lib, PackedBook(union)) as planner:
            retry_union(source, receipt, planner, rules, environment)
        assert "tensorflow" not in sys.modules
        with args.out.open("x") as file:
            file.write(json.dumps(receipt, separators=(",", ":")) + "\n")
        return
    books = dict(closed=closed, atlas=Book(atlas), union=union)
    result = dict(
        source_sha256=TRACE_SHA,
        atlas_sha256=sha256(a).hexdigest(),
        planner_sha256=sha256(native.read_bytes()).hexdigest(),
        closed2649=fingerprints,
        rank_scope="first eligible root per game"
        if args.rank
        else "best native action only",
        arms={},
        graph_sizes={key: len(book.nodes) for key, book in books.items()},
    )
    pending = args.out.with_suffix(".partial")
    with ExitStack() as stack:
        planners = {
            label: stack.enter_context(NativePublic(lib, PackedBook(book)))
            for label, book in books.items()
        }
        for arm in ("selected", "paired_fit"):
            result["arms"][arm] = []
            for g in source[arm][: args.count]:
                row = study(g, planners, rules, environment, args.rank)
                result["arms"][arm].append(row)
                pending.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                print(
                    arm,
                    g["seed"],
                    len(row["roots"]),
                    [
                        sum(
                            r[k]["continuation"]["status"] == "goal"
                            for r in row["roots"]
                        )
                        for k in books
                    ],
                    flush=True,
                )
    assert "tensorflow" not in sys.modules
    pending.rename(args.out)


if __name__ == "__main__":
    main()
