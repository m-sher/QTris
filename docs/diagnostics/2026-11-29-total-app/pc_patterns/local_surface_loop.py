"""Certify short nonempty returns above a fixed buried base."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from chain_audit import landing, shapes_and_kicks
from combo_refill_play import current_mask, supply_matches
from known_book_keycheck import core
from mcts_pc_options import ledger, lock_keys, volume
from natural_spin_charge import native_cells
from pc10_early_pc5 import draw_positions, output, public, read, replay
from public_streak_teacher import native_step
from retro_bellman import reveal_sequences
from retro_reentry import load_rollout
from retro_retile_closure import digest
from retro_surface_returns import REFLECT, SurfaceReturns, contrast
from verify_stock_neutral_finish import upper


LOCKS = 5
MIN_CREDIT = 6
NODE_CAP = 12_000


def cuts(board):
    cells = occupied_rows = 0
    for cut, row in enumerate(board[:-1], 1):
        cells += row.bit_count()
        occupied_rows += bool(row)
        if cells > 16 or occupied_rows > 2:
            break
        if cells in (4, 8, 12, 16) and any(board[cut:]):
            yield cut, LOCKS - cells // 4


def column_shapes(rules):
    shapes = defaultdict(set)
    for kind, orientations in rules[0].items():
        for shape in orientations:
            lo, hi = min(x for _, x in shape), max(x for _, x in shape)
            for first in range(10 - hi + lo):
                shapes[first, kind].add(
                    sum(1 << (4 * (first + col - lo)) for _, col in shape)
                )
    return shapes


def column_filter(rules):
    shapes = column_shapes(rules)
    high = sum(8 << (4 * col) for col in range(10))

    @lru_cache(maxsize=100_000)
    def fit(deficit, supply):
        if not deficit:
            return True
        first = ((deficit & -deficit).bit_length() - 1) // 4
        return any(
            fit(deficit - shape, (*supply[:i], *supply[i + 1 :]))
            for i, kind in enumerate(supply)
            if i == 0 or kind != supply[i - 1]
            for shape in shapes[first, kind]
            if ((deficit | high) - shape) & high == high
        )

    def possible(board, cut, left, raw, hold, target=None):
        top = board[:cut]
        if target is None and sum(bool(row) for row in top) > left:
            return False
        deficit = [left - sum((row >> x) & 1 for row in top) for x in range(10)]
        if target is not None:
            deficit = [
                d + sum((row >> x) & 1 for row in target[:cut])
                for x, d in enumerate(deficit)
            ]
        if min(deficit) < 0 or max(deficit) >= 8:
            return False
        packed = sum(d << (4 * i) for i, d in enumerate(deficit))
        return fit(packed, tuple(sorted((*raw, hold))))

    return possible


def transformed_tops(board, cut):
    occupied = tuple(
        (y, x) for y, row in enumerate(board[:cut]) for x in range(10) if row & (1 << x)
    )
    targets = defaultdict(list)
    for mirror in (False, True):
        for dx in (0, -1, 1, -2, 2):
            for dy in (0, -1, 1):
                cells = tuple(
                    (y + dy, (9 - x if mirror else x) + dx) for y, x in occupied
                )
                if any(not (0 <= y < cut and 0 <= x < 10) for y, x in cells):
                    continue
                target = [0] * cut
                for y, x in cells:
                    target[y] |= 1 << x
                targets[tuple(target)].append((mirror, dx, dy))
    return targets


def top_signature(board, cut):
    top = next(y for y, row in enumerate(board[:cut]) if row)
    union = 0
    for row in board[top:cut]:
        union |= row
    left = (union & -union).bit_length() - 1
    return tuple(row >> left for row in board[top:cut]), top, left


class Solver:
    def __init__(self, native, rules):
        self.native, self.rules = native, rules
        self.columns = column_filter(rules)

    def moves(self, board, hand, bank, combo, raw, at, cut):
        shown = (*raw[at:], *((1,) * at))[:6]
        batch = self.native.enumerate(
            [board], [[shown[0], hand, *shown[1:]]], [bank], [combo]
        )
        for slot, native in enumerate(batch.moves):
            b, c, lines, attack, died = map(int, batch.effects[slot])
            if died or b < bank:
                continue
            piece = hand if native[0] else shown[0]
            if any(row >= cut for row, _ in native_cells(native, piece, self.rules)):
                continue
            reserve = int(batch.next_pieces[slot, 1])
            after = tuple(map(int, batch.boards[slot]))
            if after[cut:] != board[cut:]:
                raise ValueError("An above-base lock changed buried rows")
            yield (
                slot,
                batch,
                after,
                reserve,
                b,
                c,
                lines,
                attack,
                piece,
                int(native[4]),
            )

    def solve(self, board, position, cut, burn, needed=MIN_CREDIT):
        raw, _, hold, bank, combo = position
        board = tuple(board)
        base = (*((0,) * cut), *board[cut:])
        targets = transformed_tops(board, cut)
        work = Counter()
        started = perf_counter()

        def collect(state, hand, b, c, at, rows, points, path, types):
            if upper(raw[at:burn], hand, 0, rows, c) < needed - points:
                return
            if not self.columns(state, cut, rows, raw[at:burn], hand):
                return
            if at == burn:
                if state != base or rows:
                    raise ValueError(
                        "The removed surface does not reduce to the untouched base"
                    )
                old = bare.get(hand)
                if old is None or (points, b) > old[:2]:
                    bare[hand] = (points, b, c, path, types)
                return
            k = state, hand, b, c, at, rows
            if checked.get(k, -1) >= points:
                return
            checked[k] = points
            if work["burn_states"] >= NODE_CAP:
                work["capped"] = 1
                return
            work["burn_states"] += 1
            for (
                slot,
                batch,
                after,
                reserve,
                nb,
                nc,
                lines,
                attack,
                piece,
                spin,
            ) in self.moves(state, hand, b, c, raw, at, cut):
                if lines <= rows:
                    collect(
                        after,
                        reserve,
                        nb,
                        nc,
                        at + 1,
                        rows - lines,
                        points + attack + nb - b,
                        (*path, native_step(batch, slot)),
                        (*types, (piece, spin)),
                    )

        def rebuild(state, hand, b, c, at, candidate_tops, path, types):
            if at == LOCKS:
                yield state, hand, path, types
                return
            k = state, hand, at
            if k in refill_seen:
                return
            refill_seen.add(k)
            if work["build_states"] >= NODE_CAP:
                work["capped"] = 1
                return
            work["build_states"] += 1
            for (
                slot,
                batch,
                after,
                reserve,
                nb,
                nc,
                lines,
                _,
                piece,
                spin,
            ) in self.moves(state, hand, b, c, raw, at, cut):
                if lines:
                    continue
                compatible = [
                    t
                    for t in candidate_tops
                    if all(
                        not have & ~want
                        for have, want in zip(after[:cut], t, strict=True)
                    )
                ]
                if compatible:
                    yield from rebuild(
                        after,
                        reserve,
                        nb,
                        nc,
                        at + 1,
                        compatible,
                        (*path, native_step(batch, slot)),
                        (*types, (piece, spin)),
                    )

        bare, checked, plans = {}, {}, {}
        collect(board, hold, bank, combo, 0, 2, 0, (), ())
        for hand, (points, b, c, prefix, parsed) in bare.items():
            refill_seen = set()
            for finish, reserve, suffix, types in rebuild(
                base, hand, b, c, burn, list(targets), (), ()
            ):
                events = (*prefix, *suffix)
                route = dict(
                    plan=events,
                    roles=(*parsed, *types),
                    target=finish,
                    transforms=targets[finish[:cut]],
                    ledger=ledger(events, bank),
                )
                if route["ledger"]["credit"] != points or volume(finish) != volume(
                    board
                ):
                    raise ValueError("A rebuilt surface lost stock or credit")
                label = "identity" if finish == board else "transformed"
                rank = points, route["ledger"]["generated"], reserve == hold
                if label not in plans or rank > plans[label][0]:
                    plans[label] = rank, route
        return dict(
            cut=cut,
            burn=burn,
            bare_holds=sorted(bare),
            work=work,
            ms=1000 * (perf_counter() - started),
            plans={k: route for k, (_, route) in plans.items()},
        )


def collect(args, solver, environment, rules):
    data = {}
    for file in args.sources:
        census, observed = Counter(), []
        source = read(file)
        for game in source["episodes"]:
            states, raw, cursors = draw_positions(game, rules)
            trace = game["trajectory"]
            for i, state in enumerate(states[:-4]):
                _, board, bank, _, pieces, _ = state
                if (
                    bank < 4
                    or not pieces[1]
                    or not any(board)
                    or trace[i]["decision_reason"] != "anytime_mcts"
                ):
                    continue
                census["roots"] += 1
                candidates, visible = [], public(state)
                for cut, burn in cuts(board):
                    census["cuts"] += 1
                    if (
                        upper(visible[0][:burn], pieces[1], 0, 2, visible[4])
                        < MIN_CREDIT
                    ):
                        continue
                    census["scoring_cuts"] += 1
                    result = solver.solve(board, visible, cut, burn)
                    if result["bare_holds"]:
                        census["bare"] += 1
                    if result["plans"]:
                        factual = ledger(trace[i : i + LOCKS], bank)
                        for plan in result["plans"].values():
                            plan["verified"] = replay(
                                environment,
                                game["seed"],
                                public(states[0]),
                                raw,
                                [*trace[:i], *plan["plan"]],
                                states[0][1],
                                rules,
                            )
                            plan["delta"] = contrast(plan["ledger"], factual)
                        result["factual"] = factual
                    candidates.append(result)
                if candidates:
                    observed.append(
                        dict(
                            seed=game["seed"],
                            lock=i + 1,
                            board=board,
                            public=visible,
                            candidates=candidates,
                        )
                    )
            print(file.name, game["seed"], census, flush=True)
        data[file.name] = dict(census=census, roots=observed)
    return data


def valid_cuts(board):
    top = next(i for i, row in enumerate(board) if row)
    for cut in range(top + 1, min(top + 5, 40)):
        if any(board[cut:]):
            yield cut


def partial_targets(board):
    full_mirror = tuple(REFLECT[row] for row in board)
    targets = {}
    for cut in valid_cuts(board):
        for working, names in transformed_tops(board, cut).items():
            finish = (*working, *board[cut:])
            if finish in (tuple(board), full_mirror):
                continue
            targets[finish] = cut, names
    return targets


def partial_return(solver, native, board, state, args):
    raw, _, hold, bank, combo = public(state)
    points = Counter()
    plans = []
    if upper(raw[:LOCKS], hold, 0, 2, combo) < MIN_CREDIT:
        return points, plans
    points["bound_roots"] += 1
    for target, (cut, names) in partial_targets(board).items():
        points["targets"] += 1
        if not solver.columns(board, cut, 2, raw[:LOCKS], hold, target):
            continue
        points["column_targets"] += 1
        status, outcomes, work, ms = native.query(
            board, target, state[4], bank, combo, args, cut=cut
        )
        points[status] += 1
        points["nodes"] += work["nodes"]
        points["witness_targets"] += bool(outcomes)
        best = outcomes.get("any_hold")
        if best is None or best["credit"] < MIN_CREDIT:
            continue
        points["paid_targets"] += 1
        plans.append(
            dict(
                cut=cut,
                transforms=names,
                target=target,
                result=best,
                status=status,
                ms=ms,
                work=work,
            )
        )
    return points, plans


def check_plan(board, cut, hand, raw, steps, rules):
    before = tuple(board)
    roles = []
    for active, step in zip(raw[: len(steps)], steps, strict=True):
        keys = lock_keys(step["keys"])
        swapped = keys[0] == 1
        kind = hand if swapped else active
        move, cells = landing(before, kind, keys[swapped:], rules)
        if (
            any(row >= cut for row, _ in cells)
            or tuple(step["board"][cut:]) != before[cut:]
        ):
            raise ValueError("Independent geometry detects a changed buried base")
        before = tuple(step["board"])
        hand = step["hold"]
        if "effects" in step:
            step["effect"] = step.pop("effects")
        roles.append((kind, move[-1], step["effect"][2]))
    return tuple(roles)


def partial_collect(args, solver, environment, rules):
    native = SurfaceReturns(args.library, above_cut=True)
    reports = {}
    for file in args.sources:
        census, supported = Counter(), []
        for game in read(file)["episodes"]:
            states, raw, cursors = draw_positions(game, rules)
            trajectory = game["trajectory"]
            for i, state in enumerate(states[:-4]):
                _, board, bank, _, pieces, _ = state
                if (
                    bank < 4
                    or not pieces[1]
                    or not any(board)
                    or trajectory[i]["decision_reason"] != "anytime_mcts"
                ):
                    continue
                census["roots"] += 1
                counts, plans = partial_return(solver, native, board, state, args)
                census.update(counts)
                if not plans:
                    continue
                original = ledger(trajectory[i : i + LOCKS], bank)
                for item in plans:
                    item["roles"] = check_plan(
                        board,
                        item["cut"],
                        pieces[1],
                        raw[cursors[i] :],
                        item["result"]["steps"],
                        rules,
                    )
                    item["verified"] = replay(
                        environment,
                        game["seed"],
                        public(states[0]),
                        raw,
                        [*trajectory[:i], *item["result"]["steps"]],
                        states[0][1],
                        rules,
                    )
                    item["delta"] = contrast(item["result"], original)
                supported.append(
                    dict(
                        seed=game["seed"],
                        lock=i + 1,
                        board=board,
                        public=public(state),
                        original=original,
                        plans=plans,
                    )
                )
            print("partial", file.name, game["seed"], census, flush=True)
        reports[file.name] = dict(census=census, roots=supported)
    return reports


def index_roots(sources, rules):
    games, roots = {}, defaultdict(list)
    for file in sources:
        for game in read(file)["episodes"]:
            states, raw, cursors = draw_positions(game, rules)
            seed = game["seed"]
            games[seed] = game, states, raw, cursors
            for i, state in enumerate(states[:-4]):
                _, board, bank, _, pieces, _ = state
                if (
                    bank < 4
                    or not pieces[1]
                    or not any(board)
                    or game["trajectory"][i]["decision_reason"] != "anytime_mcts"
                ):
                    continue
                for cut in valid_cuts(board):
                    sig, top, left = top_signature(board, cut)
                    roots[sig].append((file.name, seed, i, cut, top, left))
    return games, roots


def shift_above(board, cut, peer, peer_cut, dy, dx):
    result = [0] * peer_cut + list(peer[peer_cut:])
    for y, row in enumerate(board[:cut]):
        if not row:
            continue
        shifted = row << dx if dx >= 0 else row >> -dx
        if (
            not (0 <= y + dy < peer_cut)
            or shifted >= 1024
            or shifted.bit_count() != row.bit_count()
        ):
            return None
        result[y + dy] = shifted
    return tuple(result)


def play_template(solver, board, targets, roles, cut, visible, held, bank, combo):
    frontier = {held: (bank, combo, ())}
    for at, (wanted, wanted_role) in enumerate(zip(targets, roles, strict=True)):
        next_frontier = {}
        here = board if not at else targets[at - 1]
        for reserve, (b, c, path) in frontier.items():
            for slot, batch, after, h, nb, nc, lines, _, piece, spin in solver.moves(
                here, reserve, b, c, visible, at, cut
            ):
                if after == wanted and (piece, spin, lines) == tuple(wanted_role):
                    next_frontier.setdefault(
                        h, (nb, nc, (*path, native_step(batch, slot)))
                    )
        frontier = next_frontier
        if not frontier:
            return None
    return max(
        (trial[-1] for trial in frontier.values()),
        key=lambda seq: ledger(seq, bank)["credit"],
    )


def transplant(solver, root, plan, peers, games, environment, rules):
    counts, certificates, alternates = Counter(), [], []
    cut = plan["cut"]
    signature, y, x = top_signature(root["board"], cut)
    roles = plan.get("roles") or check_plan(
        root["board"],
        cut,
        root["public"][2],
        root["public"][0],
        plan["result"]["steps"],
        rules,
    )
    word = tuple(role[0] for role in roles)
    for panel, seed, index, peer_cut, top, left in peers[signature]:
        if seed == root["seed"]:
            continue
        game, states, raw, cursors = games[seed]
        observation = states[index]
        board = tuple(observation[1])
        if board[peer_cut:] == tuple(root["board"][cut:]):
            continue
        counts["peer_different_base"] += 1
        visible, _, hand, bank, combo = public(observation)
        recorded_support = supply_matches(word, visible[:LOCKS], hand)
        counts["word_fits"] += recorded_support
        translated = tuple(
            shift_above(s["board"], cut, board, peer_cut, top - y, left - x)
            for s in plan["result"]["steps"]
        )
        if any(rows is None for rows in translated):
            continue
        counts["fits_walls"] += 1
        original = ledger(game["trajectory"][index : index + LOCKS], bank)

        def witness(path, tape, matched):
            result = ledger(path, bank)
            checked = replay(
                environment,
                seed,
                public(states[0]),
                tape,
                [*game["trajectory"][:index], *path],
                states[0][1],
                rules,
            )
            evidence = dict(
                seed=seed,
                lock=index + 1,
                panel=panel,
                cut=peer_cut,
                verified=checked,
                steps=path,
                ledger=result,
            )
            if matched:
                evidence["delta"] = contrast(result, original)
            return evidence

        if recorded_support:
            path = play_template(
                solver, board, translated, roles, peer_cut, visible, hand, bank, combo
            )
            if path:
                counts["playable"] += 1
                counts["paid"] += ledger(path, bank)["credit"] >= MIN_CREDIT
                certificates.append(witness(path, raw, True))

        consumed = raw[: cursors[index]]
        lawful = [
            (draws, mask)
            for draws, mask in reveal_sequences(current_mask(consumed), LOCKS)
            if supply_matches(word, draws, hand)
        ]
        counts["alternative_supported"] += bool(lawful)
        for draws, mask in lawful:
            tail = (*draws, *reveal_sequences(mask, 6)[0][0])
            path = play_template(
                solver, board, translated, roles, peer_cut, tail[:6], hand, bank, combo
            )
            if path and ledger(path, bank)["credit"] >= MIN_CREDIT:
                counts["alternative_paid"] += 1
                alternates.append(
                    dict(raw_tail=tail, **witness(path, (*consumed, *tail), False))
                )
                break
    return dict(counts=counts, witnesses=certificates, alternate_witnesses=alternates)


def close_again(root, plan, native, solver, args, environment, rules):
    visible, mask, hold, bank, combo = root["public"]
    first = plan["result"]["steps"]
    settled = first[-1]
    b, c = settled["effect"][:2]
    residual = 12 - plan["result"]["credit"]
    counts, witnesses = Counter(), []
    offline = SimpleNamespace(ms=args.second_ms, nodes=args.second_nodes)
    for tail, tail_mask in reveal_sequences(mask, 4):
        counts["worlds"] += 1
        drawn = (visible[5], *tail)
        reserve = settled["hold"]
        if upper(drawn, reserve, 0, 2, c) < residual:
            continue
        counts["score_matches"] += 1
        if not solver.columns(
            settled["board"], plan["cut"], 2, drawn, reserve, root["board"]
        ):
            continue
        counts["column_matches"] += 1
        pieces = (drawn[0], reserve, *drawn[1:], 1)
        status, solutions, work, elapsed = native.query(
            settled["board"], root["board"], pieces, b, c, offline, cut=plan["cut"]
        )
        counts[status] += 1
        best = solutions.get("any_hold")
        if best is None or best["credit"] < residual:
            continue
        counts["paid"] += 1
        steps = best["steps"]
        check_plan(settled["board"], plan["cut"], reserve, drawn, steps, rules)
        padding = reveal_sequences(tail_mask, 6)[0][0]
        raw = (*visible, *tail, *padding)
        checked = replay(
            environment,
            root["seed"],
            (visible, mask, hold, bank, combo),
            raw,
            [*first, *steps],
            root["board"],
            rules,
        )
        witnesses.append(
            dict(
                tail=tail,
                steps=steps,
                verified=checked,
                status=status,
                ms=elapsed,
                work=work,
            )
        )
    return dict(counts=counts, witnesses=witnesses)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--reuse-census", type=Path)
    parser.add_argument("--ms", type=float, default=12)
    parser.add_argument("--nodes", type=int, default=250_000)
    parser.add_argument("--second-ms", type=float, default=500)
    parser.add_argument("--second-nodes", type=int, default=3_000_000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    rules = shapes_and_kicks()
    solver, environment = Solver(load_rollout(), rules), core()
    inputs = {p.name: digest(p) for p in args.sources}
    result = (
        read(args.reuse_census)
        if args.reuse_census
        else dict(inputs=inputs, cohorts=collect(args, solver, environment, rules))
    )
    if result["inputs"] != inputs:
        raise ValueError("The census input graphs differ")
    if args.library:
        native_hash = digest(args.library)
        if args.reuse_census:
            if (
                result["native_library_sha256"] != native_hash
                or result["native_ms_per_target"] != args.ms
            ):
                raise ValueError("The earlier census used a different native profile")
        else:
            result["partial"] = partial_collect(args, solver, environment, rules)
        result["native_library_sha256"] = native_hash
        result["native_ms_per_target"] = args.ms
        result["second_ms_per_target"] = args.second_ms
        result["second_nodes_per_target"] = args.second_nodes
        native = SurfaceReturns(args.library, above_cut=True)
        games, peers = index_roots(args.sources, rules)
        for report in result["partial"].values():
            for row in report["roots"]:
                for plan in row["plans"]:
                    plan["peer_transfer"] = transplant(
                        solver, row, plan, peers, games, environment, rules
                    )
                    plan["public_second"] = close_again(
                        row, plan, native, solver, args, environment, rules
                    )
                    print(
                        "secondary",
                        row["seed"],
                        row["lock"],
                        plan["peer_transfer"]["counts"],
                        plan["public_second"]["counts"],
                        flush=True,
                    )
    output(args.output, result)


if __name__ == "__main__":
    main()
