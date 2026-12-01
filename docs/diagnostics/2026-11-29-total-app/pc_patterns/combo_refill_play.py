"""Arm and replay the frozen charged-combo geometries on lawful separate orders."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from random import Random
import sys

import numpy as np

from chain_audit import PIECES, score, seed_draws, shapes_and_kicks
from combo_refill_motif import GOAL, board_height, compact, full
from known_book_keycheck import core
from mcts_pc_options import ledger, lock_keys, public_roots
from pc10_early_pc5 import output, read, replay
from public_streak_teacher import native_step, piece_queue
from retro_boundary_hold_value import ordinal
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_tile_order import covers

MAX_FILL = 14
MAX_NODES = 4_000
ARM_WORLDS = 4
TEST_ORDERS = 64
ARM_CAP = 8
CONDITIONAL_PREFIXES = 6
CONDITIONAL_TAILS = 8
JOINT_PAIR_CAP = 1_200
JOINT_NODE_CAP = 360
MOTIF_LENGTH = len(GOAL)
T = PIECES.index("T")
ALL = 127


def extend(prior, size, namespace, tag):
    tail = []
    phase = len(prior) % 7
    remaining = set(range(1, 8)) - set(prior[-phase:]) if phase else set(range(1, 8))
    if len(remaining) != 7 - phase:
        raise ValueError("Prefix does not define a legal fixed bag phase")
    rng = Random(str((namespace, *tag)))
    tail.extend(rng.sample(sorted(remaining), len(remaining)))
    while len(tail) < size:
        tail.extend(rng.sample(range(1, 8), 7))
    return tuple(tail)


def public_previews(prior):
    phase = len(prior) % 7
    current = (
        sorted(set(range(1, 8)) - set(prior[-phase:])) if phase else list(range(1, 8))
    )
    window = min(6, len(current))
    for known in permutations(current, window):
        for extra in permutations(range(1, 8), 6 - window):
            yield (*known, *extra)


def current_mask(prior):
    phase = len(prior) % 7
    return ALL ^ sum(1 << (p - 1) for p in prior[-phase:]) if phase else ALL


@lru_cache(maxsize=90_000)
def legal_word(word, hold, mask):
    if not word:
        return True
    mask = mask or ALL
    kind = word[0]
    bit = 1 << (kind - 1)
    if bit & mask and legal_word(word[1:], hold, mask ^ bit):
        return True
    if hold == kind:
        for next_kind in range(1, 8):
            bit = 1 << (next_kind - 1)
            if (
                bit & mask
                and next_kind != hold
                and legal_word(word[1:], next_kind, mask ^ bit)
            ):
                return True
    return False


def fixture(raw, hold, bank, combo):
    return raw[:6], 0, hold, bank, combo


def reset_verify(environment, origin, prefix, raw, changes, rules):
    whole = (*prefix, *raw)
    if any(
        set(whole[i : i + 7]) != set(range(1, 8)) for i in range(0, len(whole) - 6, 7)
    ):
        raise ValueError("The production verifier received an illegal bag sequence")
    return replay(
        environment,
        origin["seed"],
        fixture(whole, 0, -1, -1),
        whole,
        changes,
        [0] * 40,
        rules,
    )


def supply_covers(gaps, raw, reserve, allowed, height):
    amounts = Counter((*raw, reserve))
    packed = sum(amount << (4 * (kind - 1)) for kind, amount in amounts.items())
    return any(
        covers(gaps, packed - (1 << (4 * (kind - 1))), height)
        for kind in amounts
        if kind in allowed
    )


def fill(engine, start, target, raw, hold, bank, combo, allowed):
    """Find a real no-clear build with the prescribed ending reserve set."""
    target_height = board_height(target)
    cells = target.bit_count() - start.bit_count()
    if start & ~target or not 0 <= cells <= 4 * MAX_FILL or cells % 4:
        return None, "material", 0
    locks = cells // 4
    if not supply_covers(target ^ start, raw[:locks], hold, allowed, target_height):
        return None, "static", 0
    visited = 0
    stopped = False

    @lru_cache(maxsize=MAX_NODES)
    def visit(board, at, held):
        nonlocal visited, stopped
        if at == locks:
            return () if board == target and held in allowed else None
        if visited >= MAX_NODES:
            stopped = True
            return None
        if not supply_covers(
            target ^ board, raw[at:locks], held, allowed, target_height
        ):
            return None
        visited += 1
        combo_now = combo if not at else -1
        batch = engine.enumerate(
            [full(board)],
            [piece_queue(raw[at : at + 6], held)],
            [bank],
            [combo_now],
        )
        indices = np.flatnonzero(np.all(batch.effects == [bank, -1, 0, 0, 0], axis=1))
        for i in indices:
            after = compact(batch.boards[i])
            if after & ~target:
                continue
            remaining = visit(after, at + 1, int(batch.next_pieces[i, 1]))
            if remaining is not None:
                return (native_step(batch, i), *remaining)
        return None

    route = visit(start, 0, hold)
    return (
        route,
        "witness" if route is not None else "cap" if stopped else "no_keys",
        visited,
    )


@lru_cache(maxsize=50_000)
def supply_matches(word, raw, hold):
    if not word:
        return True
    return (
        word[0] == raw[0]
        and supply_matches(word[1:], raw[1:], hold)
        or word[0] == hold
        and supply_matches(word[1:], raw[1:], raw[0])
    )


def burst(
    engine, start, raw, hold, bank, combo, known, goal=GOAL, *, carry_combo=False
):
    """Use only the shown active, held and upcoming pieces to prove the full burst."""
    for word, steps in known:
        if not supply_matches(word, raw[: len(goal)], hold):
            continue
        branch = [(hold, bank, combo, ())]
        board = start
        for j, (piece, expected) in enumerate(zip(word, steps, strict=True)):
            lines, spin, attack = goal[j]
            next_states = {}
            for held, b, c, prefix in branch:
                expected_attack = (
                    score(lines, spin, False, b, c)[0][2] if carry_combo else attack
                )
                visible = (*raw[j:6], *((1,) * j))
                batch = engine.enumerate(
                    [board], [piece_queue(visible, held)], [b], [c]
                )
                moved = np.where(batch.moves[:, 0], held, visible[0])
                after = np.asarray(expected["board"])
                indices = np.flatnonzero(
                    (moved == piece)
                    & (batch.moves[:, 4] == spin)
                    & np.all(
                        batch.effects == [b + 1, c + 1, lines, expected_attack, 0],
                        axis=1,
                    )
                    & np.all(batch.boards == after, axis=1)
                )
                for i in indices:
                    move = native_step(batch, i)
                    next_states.setdefault(
                        move["hold"], (move["hold"], b + 1, c + 1, (*prefix, move))
                    )
            branch = list(next_states.values())
            board = expected["board"]
            if not branch:
                break
        if branch:
            return branch[0][-1]
    return None


def natural_origins(source, scored=False):
    rules = shapes_and_kicks()
    g = {}
    for game in source["episodes"]:
        seed = game["seed"]
        path = game["trajectory"]
        raw = tuple(map(PIECES.index, seed_draws(seed, game["locks"] + 55)))
        cursor = 0
        states = []
        for i, board, bank, combo, pieces, _ in public_roots(game, rules):
            visible = pieces[0], *pieces[2:]
            if raw[cursor : cursor + 6] != visible:
                raise ValueError("Trace cursor differs from the public preview")
            if bank >= 4 and pieces[1] and (combo == -1 or scored):
                states.append(
                    dict(
                        seed=seed,
                        index=i,
                        cursor=cursor,
                        bits=compact(board),
                        stock=sum(x.bit_count() for x in board),
                        bank=bank,
                        combo=combo,
                        hold=pieces[1],
                    )
                )
            cursor += 1 + int(lock_keys(path[i]["keys"])[0] == 1 and not pieces[1])
        g[seed] = path, raw, states
    return g


def arm(args):
    model = read(args.motifs)
    if digest(args.source) != model["source_sha256"]:
        raise ValueError(
            "The motif and arming source must be the same discovery cohort"
        )
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    games = natural_origins(read(args.source))
    states = [root for _, _, roots in games.values() for root in roots]
    motif_groups = {}
    for plan in model["motifs"]:
        motif_groups.setdefault(plan["bits"], []).append(plan)
    counts = Counter(natural_roots=len(states), shapes=len(motif_groups))
    armed = []
    for number, (target, choices) in enumerate(motif_groups.items(), 1):
        words = [tuple(row["word"]) for row in choices]
        related = [
            s
            for s in states
            if not (s["bits"] & ~target)
            and (target.bit_count() - s["stock"]) % 4 == 0
            and 0 <= target.bit_count() - s["stock"] <= 4 * MAX_FILL
        ]
        counts["subset_pairs"] += len(related)
        if not related:
            continue
        related.sort(
            key=lambda s: (
                -s["stock"],
                ordinal("combo-arming-v1", s["seed"], s["index"], target),
            )
        )
        found = []
        for root in related:
            prefix, original, _ = games[root["seed"]]
            before = original[: root["cursor"]]
            for trial in range(ARM_WORLDS):
                raw = (
                    original[root["cursor"] :]
                    if not trial
                    else extend(
                        before,
                        60,
                        "combo-arming-discovery-v1",
                        (root["seed"], root["index"], trial),
                    )
                )
                allowed = set(range(1, 8))
                if args.require_supply:
                    locks = (target.bit_count() - root["stock"]) // 4
                    mask = current_mask((*before, *raw[:locks]))
                    allowed = {
                        h for h in allowed if any(legal_word(w, h, mask) for w in words)
                    }
                    if not allowed:
                        counts["phase_supply_impossible"] += 1
                        continue
                route, status, visited = fill(
                    engine,
                    root["bits"],
                    target,
                    raw,
                    root["hold"],
                    root["bank"],
                    root["combo"],
                    allowed,
                )
                counts[status] += 1
                counts["expanded"] += visited
                if route is None:
                    continue
                end_hold = route[-1]["hold"] if route else root["hold"]
                tail = raw[len(route) :]
                traits = [(tuple(m["word"]), m["steps"]) for m in choices]
                finish = burst(
                    engine, full(target), tail, end_hold, root["bank"], -1, traits
                )
                steps = [*prefix[: root["index"]], *route, *(finish or ())]
                checked = reset_verify(environment, root, before, raw, steps, rules)
                counts["replay_locks"] += checked
                rec = dict(
                    root=root,
                    target=target,
                    setup=route,
                    setup_draws=raw[: len(route)],
                    supply=raw[: len(route) + 30],
                    held=end_hold,
                    armed_burst=finish,
                    trial=trial,
                    traits=traits,
                )
                found.append(rec)
                if finish:
                    break
            if found:
                break
        if found:
            chosen = max(found, key=lambda x: bool(x["armed_burst"]))
            armed.append(chosen)
            if chosen["armed_burst"]:
                counts["same_discovery_tape_bursts"] += 1
        if number % 64 == 0:
            print(
                "arm", number, len(motif_groups), len(armed), dict(counts), flush=True
            )
    armed.sort(
        key=lambda r: (
            not r["armed_burst"],
            len(r["setup"]),
            ordinal(
                "combo-frozen-arm-v1",
                r["target"],
                r["root"]["seed"],
                r["root"]["index"],
            ),
        )
    )
    if "tensorflow" in sys.modules:
        raise ValueError("The arming check must stay CPU-only")
    output(
        args.out,
        dict(
            source_sha256=digest(args.source),
            motifs_sha256=digest(args.motifs),
            counts=counts,
            armed=armed,
            frozen=armed[:ARM_CAP],
            require_supply=args.require_supply,
        ),
    )


def loose_inventory(mask, hold, draws):
    mask = mask or ALL
    current = mask.bit_count()
    future = (max(draws - current, 0) + 6) // 7
    return sum(
        (int(bool(mask & (1 << i))) + future + int(hold == i + 1)) << (4 * i)
        for i in range(7)
    )


def joint_fill(engine, start, target, hold, bank, combo, mask, words, node_cap):
    visited = 0
    stopped = False
    top = board_height(target)

    @lru_cache(maxsize=5_000)
    def visit(board, reserve, rem):
        nonlocal visited, stopped
        draws = (target.bit_count() - board.bit_count()) // 4
        if not draws:
            return ((), ()) if any(legal_word(w, reserve, rem) for w in words) else None
        if visited >= node_cap:
            stopped = True
            return None
        inventory = loose_inventory(rem, reserve, draws)
        if not covers(board ^ target, inventory, top):
            return None
        visited += 1
        rem = rem or ALL
        active = [p for p in range(1, 8) if rem & (1 << (p - 1))]
        c = combo if board == start else -1
        batch = engine.enumerate(
            [full(board)] * len(active),
            [[p, reserve, 1, 1, 1, 1, 1] for p in active],
            [bank] * len(active),
            [c] * len(active),
        )
        for i, piece in enumerate(active):
            lo, hi = batch.offsets[i : i + 2]
            endings = set()
            for slot in range(lo, hi):
                if batch.effects[slot].tolist() != [bank, -1, 0, 0, 0]:
                    continue
                after = compact(batch.boards[slot])
                held = int(batch.next_pieces[slot, 1])
                if after & ~target or (after, held) in endings:
                    continue
                endings.add((after, held))
                result = visit(after, held, rem ^ (1 << (piece - 1)))
                if result is not None:
                    path, raw = result
                    return (native_step(batch, slot), *path), (piece, *raw)
        return None

    witness = visit(start, hold, mask)
    return (
        witness,
        "witness" if witness is not None else "cap" if stopped else "exhausted",
        visited,
    )


def joint_arming(args):
    data = read(args.motifs)
    if data["source_sha256"] != digest(args.source):
        raise ValueError("Joint arming uses the registered discovery prefix source")
    games = natural_origins(read(args.source), scored=args.own_exit)
    natural = [r for _, _, roots in games.values() for r in roots]
    trial_pairs, stats, catalog = [], Counter(), {}
    for move in data["motifs"]:
        target = move["bits"]
        catalog.setdefault(target, []).append(move)
    by_refill = set()
    for target, templates in catalog.items():
        top = board_height(target)
        discovered_exits = set()
        for a in templates:
            end = compact(a["steps"][-1]["board"])
            if not end & ~target and covers(
                target ^ end, sum(10 << (4 * i) for i in range(7)), top
            ):
                by_refill.add(target)
                origin = a["origin"]
                discovered_exits.add((origin["seed"], origin["index"] - 1, end))
        for root in natural:
            if (
                args.own_exit
                and (root["seed"], root["index"], root["bits"]) not in discovered_exits
            ):
                continue
            gap = target.bit_count() - root["stock"]
            if 0 <= gap <= 4 * MAX_FILL and not gap % 4 and not root["bits"] & ~target:
                _, raw, _ = games[root["seed"]]
                mask = current_mask(raw[: root["cursor"]])
                max_stock = loose_inventory(mask, root["hold"], gap // 4)
                if covers(target ^ root["bits"], max_stock, top):
                    trial_pairs.append((target, root, gap, mask))
    order = sorted(
        trial_pairs,
        key=lambda r: (
            r[0] not in by_refill,
            r[2],
            ordinal("combo-joint-v1", r[0], r[1]["seed"], r[1]["index"]),
        ),
    )
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    stats.update(
        loose_candidates=len(trial_pairs), refill_tileable_shapes=len(by_refill)
    )
    selected, tried = {}, []
    for target, root, _, mask in order:
        if len(tried) >= JOINT_PAIR_CAP:
            break
        if target in selected:
            continue
        traits = [(tuple(r["word"]), r["steps"]) for r in catalog[target]]
        found, status, visited = joint_fill(
            engine,
            root["bits"],
            target,
            root["hold"],
            root["bank"],
            root["combo"],
            mask,
            [w for w, _ in traits],
            args.node_cap,
        )
        tried.append(
            dict(
                seed=root["seed"],
                lock=root["index"] + 1,
                target=target,
                status=status,
                nodes=visited,
            )
        )
        stats[status] += 1
        stats["visited"] += visited
        if not found:
            continue
        setup, setup_draws = found
        held = setup[-1]["hold"] if setup else root["hold"]
        source_steps, raw, _ = games[root["seed"]]
        before = raw[: root["cursor"]]
        spent = (*before, *setup_draws)
        for shown in public_previews(spent):
            if not any(
                supply_matches(w, shown[:MOTIF_LENGTH], held) for w, _ in traits
            ):
                continue
            proof = burst(engine, full(target), shown, held, root["bank"], -1, traits)
            if not proof:
                continue
            hidden = extend(
                (*spent, *shown), 32, "combo-joint-discovery-v1", (target, shown)
            )
            draw = (*setup_draws, *shown, *hidden)
            checked = reset_verify(
                environment,
                root,
                before,
                draw,
                [*source_steps[: root["index"]], *setup, *proof],
                rules,
            )
            stats["verified_locks"] += checked
            selected[target] = dict(
                root=root,
                target=target,
                setup=setup,
                setup_draws=setup_draws,
                held=held,
                armed_burst=proof,
                supply=draw,
                traits=traits,
                refill_tileable=target in by_refill,
            )
            print(
                "armed",
                root["seed"],
                root["index"],
                target in by_refill,
                stats,
                flush=True,
            )
            break
        if target not in selected:
            stats["symbolic_burst_only"] += 1
        if len(selected) >= ARM_CAP:
            break
    output(
        args.out,
        dict(
            source_sha256=digest(args.source),
            motifs_sha256=digest(args.motifs),
            counts=stats,
            attempted=tried,
            frozen=list(selected.values()),
            own_exit=args.own_exit,
            node_cap=args.node_cap,
        ),
    )


def stock_refill(engine, state, suffix, locks=10):
    board, hold = state["board"], state["hold"]
    bank, combo = state["effect"][:2]
    route = []
    for i in range(locks):
        obs = piece_queue(suffix[i : i + 6], hold)
        batch = engine.enumerate([board], [obs], [bank], [combo])
        keep = np.flatnonzero(np.all(batch.effects == [bank, -1, 0, 0, 0], axis=1))
        if not len(keep):
            return None
        step = native_step(batch, int(keep[np.argmin(batch.board_cost[keep])]))
        route.append(step)
        board, hold, combo = step["board"], step["hold"], -1
    return route


def score_trial(
    engine, environment, rules, root, target, held, prefix, before, tail, streak
):
    summary = ledger(streak, root["bank"])
    if summary["credit"] != 20 or summary["rows"] != 6:
        raise ValueError("Burst differs from the registered paid motif")
    exit = streak[-1]
    returned, status, nodes = fill(
        engine,
        compact(exit["board"]),
        target,
        tail[MOTIF_LENGTH:],
        exit["hold"],
        exit["effect"][0],
        exit["effect"][1],
        {held},
    )
    rebuilt = stock_refill(engine, exit, tail[MOTIF_LENGTH:])
    realized = {
        "refill": returned,
        "refill_status": status,
        "refill_nodes": nodes,
        "stock_only_refill": rebuilt,
    }
    completed = (
        [returned, rebuilt] if returned and rebuilt else [returned or rebuilt or ()]
    )
    verified = 0
    for chosen in completed:
        verified += reset_verify(
            environment, root, before, tail, [*prefix, *streak, *chosen], rules
        )
    if returned or rebuilt:
        whole = ledger([*streak, *(returned or rebuilt)], root["bank"])
        if whole["ending_cells"] != target.bit_count() or whole["credit"] != 20:
            raise ValueError("Refill did not recover its spent material")
        realized["charged"] = whole
    return dict(**realized, replayed_locks=verified, raw=tail)


def test(args):
    data = read(args.armed)
    if digest(args.source) != data["source_sha256"]:
        raise ValueError("Test uses the same armed prefix source")
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    games = natural_origins(read(args.source))
    rows = []
    for frozen in data["frozen"]:
        root, target = frozen["root"], frozen["target"]
        original, raw, _ = games[root["seed"]]
        before = (*raw[: root["cursor"]], *frozen["setup_draws"])
        prefix = [*original[: root["index"]], *frozen["setup"]]
        held = frozen["held"]
        known = [(tuple(w), s) for w, s in frozen["traits"]]
        eligible, support, denominator = [], 0, 0
        for preview in public_previews(before):
            denominator += 1
            if any(supply_matches(w, preview[:MOTIF_LENGTH], held) for w, _ in known):
                support += 1
                proof = burst(
                    engine, full(target), preview, held, root["bank"], -1, known
                )
                if proof:
                    eligible.append((preview, proof))
        distinct = {}
        for a, b in sorted(
            eligible,
            key=lambda pair: ordinal("combo-public-preview-v1", target, pair[0]),
        ):
            distinct.setdefault(a[:MOTIF_LENGTH], (a, b))
        conditioned = []
        for shown, proof in list(distinct.values())[:CONDITIONAL_PREFIXES]:
            for trial in range(CONDITIONAL_TAILS):
                lay = extend(
                    (*before, *shown),
                    50,
                    "combo-refill-conditioned-v1",
                    (target, shown, trial),
                )
                tail = (*shown, *lay)
                conditioned.append(
                    dict(
                        public=shown,
                        **score_trial(
                            engine,
                            environment,
                            rules,
                            root,
                            target,
                            held,
                            prefix,
                            before,
                            tail,
                            proof,
                        ),
                    )
                )
        results = []
        for trial in range(TEST_ORDERS):
            tail = extend(before, 56, "combo-refill-heldout-v1", (target, trial))
            details = {"shown": tail[:6]}
            possible = any(
                supply_matches(w, tail[:MOTIF_LENGTH], held) for w, _ in known
            )
            details["ordered_supply_matches"] = possible
            streak = burst(
                engine,
                full(target),
                tail,
                held,
                root["bank"],
                -1,
                known,
            )
            details["streak"] = streak
            if streak:
                details.update(
                    score_trial(
                        engine,
                        environment,
                        rules,
                        root,
                        target,
                        held,
                        prefix,
                        before,
                        tail,
                        streak,
                    )
                )
            results.append(details)
        rows.append(
            dict(
                fixture=frozen,
                trials=results,
                conditioned=conditioned,
                public_worlds=denominator,
                supply_worlds=support,
                executable_worlds=len(eligible),
                distinct_five_lock_orders=len(distinct),
                public_witnesses=eligible,
            )
        )
        print(
            root["seed"],
            root["index"],
            sum(bool(x["streak"]) for x in results),
            flush=True,
        )
    output(args.out, dict(armed_sha256=digest(args.armed), rows=rows))


def initialized(args):
    catalog = read(args.motifs)["motifs"]
    geometric = []
    subset = 0
    for row in catalog:
        target = row["bits"]
        end = compact(row["steps"][-1]["board"])
        if end & ~target:
            continue
        subset += 1
        if covers(
            target ^ end, sum(10 << (4 * i) for i in range(7)), board_height(target)
        ):
            geometric.append(row)
    selected = [*geometric, *[r for r in catalog if r not in geometric][:3]]
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    fallback = []
    for row in selected:
        target, word = row["bits"], tuple(row["word"])
        known = [(word, row["steps"])]
        possible = [
            (mask, h)
            for mask in range(1, ALL + 1)
            for h in range(1, 8)
            if legal_word(word, h, mask)
        ]
        for mask, held in sorted(
            possible,
            key=lambda p: (p[1] != T, ordinal("combo-initialized-v1", target, p)),
        ):
            prior = tuple(i for i in range(1, 8) if not mask & (1 << (i - 1)))
            for shown in public_previews(prior):
                if not supply_matches(word, shown[:MOTIF_LENGTH], held):
                    continue
                proof = burst(engine, full(target), shown, held, 4, -1, known)
                if not proof:
                    continue
                break
            else:
                continue
            break
        else:
            continue
        trails = []
        box = proof[-1]
        for trial in range(CONDITIONAL_TAILS):
            raw = (
                *shown,
                *extend(
                    (*prior, *shown), 30, "combo-initialized-refill-v1", (target, trial)
                ),
            )
            returned, status, _ = fill(
                engine,
                compact(box["board"]),
                target,
                raw[MOTIF_LENGTH:],
                box["hold"],
                box["effect"][0],
                box["effect"][1],
                {held},
            )
            relaxed, any_hold_status, _ = fill(
                engine,
                compact(box["board"]),
                target,
                raw[MOTIF_LENGTH:],
                box["hold"],
                box["effect"][0],
                box["effect"][1],
                set(range(1, 8)),
            )
            replacement = stock_refill(engine, box, raw[MOTIF_LENGTH:])
            path = [*proof, *(returned or replacement or ())]
            checked = replay(
                environment,
                515173,
                fixture(raw, held, 4, -1),
                raw,
                path,
                full(target),
                rules,
            )
            if relaxed and not returned:
                checked += replay(
                    environment,
                    515173,
                    fixture(raw, held, 4, -1),
                    raw,
                    [*proof, *relaxed],
                    full(target),
                    rules,
                )
            trails.append(
                dict(
                    raw=raw,
                    refill_status=status,
                    exact_refill=returned,
                    any_hold_status=any_hold_status,
                    any_hold_refill=relaxed,
                    stock_refill=replacement,
                    key_locks=checked,
                    result=ledger(path, 4),
                )
            )
        fallback.append(
            dict(
                target=target,
                hold=held,
                prior=prior,
                public=shown,
                burst=proof,
                geometric_refill=row in geometric,
                trails=trails,
            )
        )
    output(
        args.out,
        dict(
            motifs_sha256=digest(args.motifs),
            geometric_subset=subset,
            geometric_refill=len(geometric),
            entries=fallback,
            initial_boards_staged=True,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    stages = (
        ("arm", ("source", "motifs", "out"), arm),
        ("joint", ("source", "motifs", "out"), joint_arming),
        ("test", ("source", "armed", "out"), test),
        ("initialized", ("motifs", "out"), initialized),
    )
    for name, fields, func in stages:
        command = sub.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
        if name == "arm":
            command.add_argument("--require-supply", action="store_true")
        if name == "joint":
            command.add_argument("--own-exit", action="store_true")
            command.add_argument("--node-cap", type=int, default=JOINT_NODE_CAP)
        command.set_defaults(func=func)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    args.func(args)


if __name__ == "__main__":
    main()
