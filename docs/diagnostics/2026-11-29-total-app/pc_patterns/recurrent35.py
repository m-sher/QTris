"""Search for preserving five-bag cycles on nonempty, reset-reachable boards."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from chain_audit import PIECES, landing, score, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import ledger, lock_keys, public_roots
from pc10_early_pc5 import output, read, replay
from pressure_preterminal_audit import fast_holes, height
from retro_boundary_hold_value import ordinal
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_surface_returns import SurfaceReturns

LOCKS = 35
WIDTH = 128
TRAIN_TAILS = 3
TEST_TAILS = 8
MIN_STOCK = 20
TARGET = 42
SAVED_SUFFIX = 5
SUFFIX_SECONDS = 0.12
MOTIF_CAP = 4
BITS = np.array([i.bit_count() for i in range(1024)], dtype=np.uint8)
COLS = 1 << np.arange(10, dtype=np.uint16)


def stock(board):
    return sum(int(r).bit_count() for r in board)


def pin(args):
    if digest(args.source) != read(args.verified)["inputs"]["actual"]:
        raise ValueError("Starting traces must match the verified discovery panel")
    rules = shapes_and_kicks()
    data = read(args.source)
    natural = []
    census = Counter()
    for game in data["episodes"]:
        seed = game["seed"]
        roots, cursor = [], 0
        for i, board, bank, combo, pieces, mask in public_roots(game, rules):
            if (
                cursor % 7 == 0
                and bank >= 4
                and combo == -1
                and pieces[1]
                and stock(board) >= MIN_STOCK
                and i + LOCKS <= game["locks"]
                and game["trajectory"][i]["decision_reason"] == "anytime_mcts"
            ):
                if mask.bit_count() != 1:
                    raise ValueError("The bag phase must be publicly identified")
                roots.append(
                    dict(
                        seed=seed,
                        lock=i + 1,
                        cursor=cursor,
                        board=board,
                        hold=pieces[1],
                        bank=bank,
                        combo=combo,
                        stock=stock(board),
                        profile=[height(board), fast_holes(tuple(board))],
                    )
                )
            cursor += 1 + int(
                lock_keys(game["trajectory"][i]["keys"])[0] == 1 and not pieces[1]
            )
        census[seed] = len(roots)
        if not roots:
            raise ValueError("Missing a natural surface for a discovery seed")
        natural.append(
            max(
                roots,
                key=lambda r: (
                    r["stock"],
                    ordinal("surface35-root-v1", seed, r["lock"]),
                ),
            )
        )
    output(
        args.out,
        dict(
            source_sha256=digest(args.source),
            verification_sha256=digest(args.verified),
            census=census,
            natural=natural,
            width=WIDTH,
            training_tails=TRAIN_TAILS,
            test_tails=TEST_TAILS,
            target_credit=TARGET,
        ),
    )


def tape(root, index, testing):
    namespace = "recurrent35-test-v1" if testing else "recurrent35-discovery-v1"
    rng = Random(
        str((namespace, root["seed"], root["lock"], root.get("derived", False), index))
    )
    raw = tuple(p for _ in range(6) for p in rng.sample(range(1, 8), 7))
    assert_law(raw)
    return raw


def assert_law(raw):
    for i in range(0, len(raw) - 6, 7):
        if set(raw[i : i + 7]) != set(range(1, 8)):
            raise ValueError("A tape is outside the full-bag support")


@dataclass
class Layer:
    boards: np.ndarray
    holds: np.ndarray
    banks: np.ndarray
    combos: np.ndarray
    generated: np.ndarray
    uplift: np.ndarray
    parents: np.ndarray | None = None
    keys: np.ndarray | None = None
    effects: np.ndarray | None = None


def initial(root):
    return Layer(
        np.array([root["board"]], dtype=np.uint16),
        np.array([root["hold"]]),
        np.array([root["bank"]]),
        np.array([root["combo"]]),
        np.array([0]),
        np.array([0]),
    )


def order_distinct(ordered, boards, holds, bank, combo):
    axes = np.column_stack(
        (
            boards[ordered],
            holds[ordered],
            combo[ordered] + 1,
            np.minimum(bank[ordered], 4),
        )
    ).astype(np.uint16)
    blob = (
        np.ascontiguousarray(axes)
        .view(np.dtype((np.void, axes.shape[1] * axes.dtype.itemsize)))
        .ravel()
    )
    _, first = np.unique(blob, return_index=True)
    return ordered[np.sort(first)]


def diverse(ordered, cells, holds, combo, uplift):
    stop = 2 * WIDTH // 3
    selected = list(ordered[:stop])
    quotas = set()
    for j in ordered[stop:]:
        group = min(5, combo[j]), int(cells[j]) // 8, int(holds[j]), min(6, uplift[j])
        if group not in quotas:
            quotas.add(group)
            selected.append(j)
            if len(selected) == WIDTH:
                return np.array(selected)
    picked = set(selected)
    selected.extend(
        [j for j in ordered[stop:] if j not in picked][: WIDTH - len(selected)]
    )
    return np.asarray(selected, dtype=np.int64)


def advance(engine, frontier, root, raw, count, combo_bias, close_guide, closing, last):
    obs = np.column_stack(
        (
            np.full(len(frontier.holds), raw[count - 1]),
            frontier.holds,
            np.tile(raw[count : count + 5], (len(frontier.holds), 1)),
        )
    )
    batch = engine.enumerate(frontier.boards, obs, frontier.banks, frontier.combos)
    parent = np.repeat(np.arange(len(frontier.banks)), np.diff(batch.offsets))
    b, combos, lines, attack, died = batch.effects.T
    shape = batch.boards
    cells = BITS[shape].sum(axis=1)
    heights = np.where(cells > 0, 40 - np.argmax(shape != 0, axis=1), 0)
    holds = batch.next_pieces[:, 1]
    admitted = (died == 0) & (b == frontier.banks[parent] + (lines > 0)) & (cells > 0)
    admitted &= (
        (cells <= 80) & (heights <= 14) & (cells + 4 * (LOCKS - count) >= root["stock"])
    )
    if last:
        admitted &= (
            (cells == root["stock"])
            & (holds == root["hold"])
            & (combos == root["combo"])
        )
        admitted &= heights <= max(8, root["profile"][0] + 2)
    idx = np.flatnonzero(admitted)
    if not len(idx):
        return None, len(parent)
    generated = frontier.generated[parent] + attack
    normal = np.where(lines == 4, 4, np.maximum(0, lines - 1))
    bases = np.where(batch.moves[:, 4] == 2, 2 * lines, normal) + (lines > 0)
    added_uplift = attack - bases
    if (added_uplift[idx] < 0).any():
        raise ValueError("Native generated score contradicts the mature non-PC base")
    uplift = frontier.uplift[parent] + added_uplift
    premium = generated + b - root["bank"] + 0.30 * (cells.astype(int) - root["stock"])
    near = ((BITS[shape[:, -8:]] >= 7) & (BITS[shape[:, -8:]] < 10)).sum(axis=1)
    rank = (
        premium
        - 0.065 * batch.board_cost
        + combo_bias * np.clip(combos, 0, 6)
        + 0.18 * near
    )
    rank -= 0.15 * np.maximum(heights - 9, 0) ** 2
    if closing and not last:
        remaining = LOCKS - count
        rows_needed = (cells.astype(int) + 4 * remaining - root["stock"]) // 10
        admitted &= rows_needed <= 4 * (remaining - 1)
        if root["hold"] not in raw[count:LOCKS]:
            admitted &= holds == root["hold"]
        if count >= 24:
            rank -= 0.65 * np.abs(rows_needed - 0.4 * (remaining - 1))
        if combo_bias > 1:
            rank += 1.35 * uplift + 0.25 * np.clip(combos, 0, 6) ** 2
        idx = np.flatnonzero(admitted)
        if not len(idx):
            return None, len(parent)
    if close_guide and count >= 22:
        distance = BITS[shape ^ np.asarray(root["board"], dtype=np.uint16)].sum(axis=1)
        rank -= min(1.0, (count - 21) / 11) * 0.26 * distance
    order = idx[np.lexsort((idx, batch.board_cost[idx], -rank[idx]))]
    order = order_distinct(order, shape, holds, b, combos)
    selected = diverse(order, cells, holds, combos, uplift) if not last else order
    return Layer(
        shape[selected],
        holds[selected],
        b[selected],
        combos[selected],
        generated[selected],
        uplift[selected],
        parent[selected],
        batch.keys[selected],
        batch.effects[selected],
    ), len(parent)


def unfold(layers, slot):
    result = []
    for layer in reversed(layers[1:]):
        result.append(
            dict(
                keys=lock_keys(layer.keys[slot].tolist()),
                board=layer.boards[slot].tolist(),
                effect=layer.effects[slot].tolist(),
                hold=int(layer.holds[slot]),
            )
        )
        slot = int(layer.parents[slot])
    return result[::-1]


def close_suffix(solver, root, raw, layers, work):
    at = len(layers) - 1
    layer = layers[-1]
    target = np.asarray(root["board"], dtype=np.uint16)
    goal_columns = np.count_nonzero(target[:, None] & COLS, axis=0)
    volumes = BITS[layer.boards].sum(axis=1).astype(int)
    rows = (volumes + 4 * SAVED_SUFFIX - root["stock"]) // 10
    columns = np.count_nonzero(layer.boards[:, :, None] & COLS, axis=1) - goal_columns
    compatible = np.flatnonzero((rows >= 0) & (columns <= rows[:, None]).all(axis=1))
    distance = BITS[layer.boards ^ target].sum(axis=1)
    prefix_credit = layer.generated + layer.banks - root["bank"]
    ranked = compatible[
        np.lexsort(
            (
                compatible,
                distance[compatible],
                -prefix_credit[compatible] + 0.35 * distance[compatible],
            )
        )
    ]
    deadline = perf_counter() + SUFFIX_SECONDS
    strongest = None
    for i in ranked[:16]:
        if perf_counter() >= deadline:
            break
        bank, combo, held = (
            int(layer.banks[i]),
            int(layer.combos[i]),
            int(layer.holds[i]),
        )
        visible = (raw[at], held, *raw[at + 1 : at + 6])
        for clear_count in range(
            min(SAVED_SUFFIX, rows[i]), (rows[i] + 3) // 4 - 1, -1
        ):
            if perf_counter() >= deadline:
                break
            stopper = min(deadline, perf_counter() + 0.009)
            status, results, effort, _ = solver.query(
                layer.boards[i],
                target,
                visible,
                bank,
                combo,
                SimpleNamespace(ms=9, nodes=160_000),
                deadline=stopper,
                endpoint=(
                    SAVED_SUFFIX,
                    root["hold"],
                    bank + clear_count,
                    root["combo"],
                ),
            )
            work[status] += 1
            work["suffix_nodes"] += effort.get("nodes", 0)
            if not results:
                continue
            suffix = results["any_hold"]["steps"]
            converted = [{**m, "effect": m["effects"]} for m in suffix]
            steps = [*unfold(layers, i), *converted]
            if not all(any(x["board"]) for x in steps):
                raise ValueError(
                    "A twenty-cell target cannot be rebuilt after a last-five PC"
                )
            gain = ledger(steps, root["bank"])
            new = gain["credit"], steps
            if strongest is None or strongest[0] < new[0]:
                strongest = new
    return strongest


def cert(steps, root, raw, rules):
    board = root["board"]
    bank, combo, held = root["bank"], root["combo"], root["hold"]
    moves, award = Counter(), 0
    for active, event in zip(raw[:LOCKS], steps, strict=True):
        keys = event["keys"]
        swap = int(keys[0] == 1)
        piece = held if swap else active
        stone, _ = landing(board, piece, keys[swap:], rules)
        lines = event["effect"][2]
        _, base, difficult = score(
            lines, stone[-1], not any(event["board"]), bank, combo
        )
        if any(event["board"]) and (not lines or difficult):
            award += event["effect"][3] - base
        else:
            raise ValueError("Recurrent certificate contains a PC or bank spend")
        moves[PIECES[piece]] += 1
        board = event["board"]
        held = event["hold"]
        bank, combo = event["effect"][:2]
    summary = ledger(steps, root["bank"])
    if (
        summary["rows"] != 14
        or moves != dict.fromkeys(PIECES[1:], 5)
        or (held, combo) != (root["hold"], root["combo"])
        or summary["credit"] > 38 + award
    ):
        raise ValueError("Stock, supply or combo identity is inconsistent")
    return dict(
        **summary, combo_uplift=award, board=board, hold=held, bank=bank, steps=steps
    )


def solve(root, raw, engine, solver, rules, combo_bias, exact_guide, closing):
    began = perf_counter()
    layers = [initial(root)]
    work = Counter()
    exact = None
    for p in range(1, LOCKS + 1):
        row, enumerated = advance(
            engine,
            layers[-1],
            root,
            raw,
            p,
            combo_bias,
            exact_guide,
            closing,
            p == LOCKS,
        )
        work["enumerated"] += enumerated
        if row is None:
            break
        layers.append(row)
        if p == LOCKS - SAVED_SUFFIX:
            exact = close_suffix(solver, root, raw, layers, work)
    any_surface = None
    if len(layers) == LOCKS + 1:
        leaf = layers[-1]
        score_end = leaf.generated + leaf.banks - root["bank"]
        first_by_score = np.argsort(-score_end, kind="stable")
        for i in first_by_score:
            board = leaf.boards[i].tolist()
            is_exact = board == root["board"]
            if is_exact and (exact is None or exact[0] < score_end[i]):
                exact = int(score_end[i]), unfold(layers, i)
            if (
                any_surface is None
                and fast_holes(tuple(board)) <= root["profile"][1] + 3
            ):
                any_surface = int(score_end[i]), unfold(layers, i)
    outcomes = {
        key: cert(path[1], root, raw, rules) if path else None
        for key, path in (("any_surface", any_surface), ("identity", exact))
    }
    return dict(**outcomes, work=work, seconds=perf_counter() - began)


def source_tapes(source):
    return {
        game["seed"]: (
            game["trajectory"],
            tuple(map(PIECES.index, seed_draws(game["seed"], game["locks"] + 50))),
        )
        for game in source["episodes"]
    }


def snapshot_replay(root, raw, source, environment, rules, suffix=()):
    trail, originals = source[root["seed"]]
    prefix = trail[: root["lock"] - 1]
    before = originals[: root["cursor"]]
    steps = [*prefix, *root.get("setup", []), *suffix]
    drawn = (*before, *root.get("setup_draws", []), *raw)
    if not steps or len(drawn) < 6:
        raise ValueError("No from-reset path to the supplied board")
    return replay(
        environment,
        root["seed"],
        (drawn[:6], 0, 0, -1, -1),
        drawn,
        steps,
        [0] * 40,
        rules,
    )


def best_pair(left, right):
    answer = {}
    for key in ("any_surface", "identity"):
        plans = [value[key] for value in (left, right) if value[key] is not None]
        answer[key] = (
            max(plans, key=lambda v: (v["credit"], v["combo_uplift"]))
            if plans
            else None
        )
    return answer


def one_case(root, raw, context, closing):
    engine, solver, rules = context[:3]
    assert_law(raw)
    lanes = [
        solve(
            root,
            raw,
            engine,
            solver,
            rules,
            combo_bias=bias,
            exact_guide=guided,
            closing=closing,
        )
        for bias, guided in ((0.25, False), (1.1, True))
    ]
    witnesses = best_pair(*lanes)
    from_reset = 0
    for witness in witnesses.values():
        if witness:
            from_reset += snapshot_replay(
                root, raw, context[3], context[4], rules, witness["steps"]
            )
    return dict(
        raw=raw,
        witnesses=witnesses,
        replayed_locks=from_reset,
        lanes=[{k: entry[k] for k in ("work", "seconds")} for entry in lanes],
    )


def process(args):
    saved = read(args.cohort)
    if digest(args.source) != saved["source_sha256"]:
        raise ValueError("The reachability source differs from the pinned fixture")
    engine, solver, rules = (
        load_rollout(),
        SurfaceReturns(args.library, endpoint=True),
        shapes_and_kicks(),
    )
    source, environment = source_tapes(read(args.source)), core()
    ctx = engine, solver, rules, source, environment
    results = []
    testing = args.func is test
    for root in saved["frozen" if testing else "natural"]:
        worlds = []
        _, initial_raw = source[root["seed"]]
        setup_keys = snapshot_replay(
            root, tape(root, 0, testing), source, environment, rules
        )
        archived_prefix, _ = source[root["seed"]]
        prefix_attack = sum(m["effect"][3] for m in archived_prefix[: root["lock"] - 1])
        setup_attack = sum(move["effect"][3] for move in root.get("setup", []))
        arming = dict(
            replayed_locks=setup_keys,
            generated=prefix_attack + setup_attack,
            payable=root["bank"],
        )
        for i in range(TEST_TAILS if testing else TRAIN_TAILS):
            if i == 0 and not testing:
                raw = initial_raw[root["cursor"] : root["cursor"] + 42]
            else:
                raw = tape(root, i, testing)
            result = one_case(root, raw, ctx, args.closing)
            worlds.append(result)
            print(
                "test" if testing else "mine",
                root["seed"],
                root["lock"],
                i,
                [
                    plan["credit"] if plan else None
                    for plan in result["witnesses"].values()
                ],
                flush=True,
            )
        if not testing:
            moves, _ = source[root["seed"]]
            archived = ledger(
                moves[root["lock"] - 1 : root["lock"] + LOCKS - 1], root["bank"]
            )
            archived["identical"] = (
                moves[root["lock"] + LOCKS - 2]["board"] == root["board"]
            )
        else:
            archived = None
        results.append(dict(root=root, worlds=worlds, archived=archived, arming=arming))
    if "tensorflow" in sys.modules:
        raise ValueError("The experiment loaded a neural framework")
    output(
        args.out,
        dict(
            results=results,
            source_sha256=digest(args.source),
            cohort_sha256=digest(args.cohort),
            library_sha256=digest(args.library),
            closing=args.closing,
            testing=testing,
        ),
    )


def mine(args):
    process(args)


def test(args):
    process(args)


def freeze(args):
    source = read(args.discovery)
    if source["testing"]:
        raise ValueError("Only discovery orders can contribute motifs")
    observations = source["results"]
    if args.also:
        extra = read(args.also)
        if extra["testing"] or any(
            extra[k] != source[k]
            for k in ("source_sha256", "cohort_sha256", "library_sha256")
        ):
            raise ValueError(
                "The second discovery pass must use the same registered cohort"
            )
        observations = [*observations, *extra["results"]]
    possibilities = []
    for row in observations:
        root = row["root"]
        original = max(
            (
                w["witnesses"]["identity"] or w["witnesses"]["any_surface"]
                for w in row["worlds"]
            ),
            key=lambda q: (q is not None, q["credit"] if q else 0),
        )
        if original:
            possibilities.append((original["credit"], original["combo_uplift"], root))
        for order in row["worlds"]:
            witness = order["witnesses"]["any_surface"]
            if not witness or witness["board"] == root["board"]:
                continue
            derived = dict(
                **{k: root[k] for k in ("seed", "lock", "cursor", "combo", "stock")},
                board=witness["board"],
                hold=witness["hold"],
                bank=witness["bank"],
                profile=[height(witness["board"]), fast_holes(tuple(witness["board"]))],
                setup=witness["steps"],
                setup_draws=order["raw"][:LOCKS],
                derived=True,
                setup_credit=witness["credit"],
            )
            possibilities.append((witness["credit"], witness["combo_uplift"], derived))
    by_shape = {}
    ranks = sorted(
        possibilities,
        key=lambda v: (
            -v[0],
            -v[1],
            ordinal("recurrent35-motif-v1", v[2]["seed"], v[2]["board"]),
        ),
    )
    for score_end, uplift, root in ranks:
        key = tuple(root["board"]), root["hold"]
        by_shape.setdefault(
            key, dict(root, discovery_credit=score_end, discovery_uplift=uplift)
        )
    if not by_shape:
        raise ValueError("No equal-stock discovery witness")
    chosen = list(by_shape.values())
    original = next((m for m in chosen if not m.get("derived")), None)
    natural = [original] if original else []
    by_origin = {}
    for motif in chosen:
        if motif.get("derived"):
            by_origin.setdefault(motif["seed"], motif)
    derived = list(by_origin.values())[: MOTIF_CAP - len(natural)]
    if len(natural) + len(derived) < MOTIF_CAP:
        natural.extend(m for m in chosen if not m.get("derived") and m != original)
    output(
        args.out,
        dict(
            frozen=(*natural[: MOTIF_CAP - len(derived)], *derived),
            source_sha256=source["source_sha256"],
            discovery_sha256=digest(args.discovery),
            other_discovery_sha256=digest(args.also) if args.also else None,
            root_material=MIN_STOCK,
            cohort_size=MOTIF_CAP,
        ),
    )


def archive(args):
    rules = shapes_and_kicks()
    result = {}
    for path in (args.source, *args.also):
        counts = Counter()
        entries = []
        for game in read(path)["episodes"]:
            trace = game["trajectory"]
            cursor = 0
            for i, board, bank, combo, pieces, _ in public_roots(game, rules):
                phase = cursor % 7
                cursor += 1 + int(lock_keys(trace[i]["keys"])[0] == 1 and not pieces[1])
                if (
                    phase
                    or bank < 4
                    or not pieces[1]
                    or not any(board)
                    or trace[i]["decision_reason"] != "anytime_mcts"
                    or i + LOCKS > len(trace)
                ):
                    continue
                window = trace[i : i + LOCKS]
                counts["phase_zero_windows"] += 1
                if any(not any(x["board"]) for x in window):
                    continue
                counts["nonempty_throughout"] += 1
                end = window[-1]
                if stock(end["board"]) != stock(board) or (
                    end["pieces_after"][1],
                    end["effect"][1],
                ) != (pieces[1], combo):
                    continue
                counts["same_stock_hold_combo"] += 1
                gain = ledger(window, bank)
                exact = end["board"] == board
                entry = dict(
                    seed=game["seed"],
                    lock=i + 1,
                    board=board,
                    hold=pieces[1],
                    combo=combo,
                    exact=exact,
                    **gain,
                )
                entries.append(entry)
                counts["higher_combo_start"] += int(combo >= 0)
                counts["strict_reference_family"] += int(
                    combo == -1 and stock(board) >= MIN_STOCK
                )
                counts["exact_board_return"] += exact
                counts["any_surface_target"] += int(gain["credit"] >= TARGET)
                counts["exact_board_target"] += int(exact and gain["credit"] >= TARGET)
        result[path.name] = dict(
            sha256=digest(path), counts=counts, equal_stock=entries
        )
        print(
            path.name, dict(counts), max((e["credit"] for e in entries), default=None)
        )
    output(args.out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    stage = (
        ("pin", ("source", "verified", "out"), pin),
        ("mine", ("source", "cohort", "library", "out"), mine),
        ("freeze", ("discovery", "out"), freeze),
        ("test", ("source", "cohort", "library", "out"), test),
        ("archive", ("source", "out"), archive),
    )
    for name, fields, func in stage:
        command = sub.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
        if name in ("mine", "test"):
            command.add_argument("--closing", action="store_true")
        if name == "freeze":
            command.add_argument("--also", type=Path)
        if name == "archive":
            command.add_argument("--also", type=Path, nargs="*", default=())
        command.set_defaults(func=func)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh artifact")
    args.func(args)


if __name__ == "__main__":
    main()
