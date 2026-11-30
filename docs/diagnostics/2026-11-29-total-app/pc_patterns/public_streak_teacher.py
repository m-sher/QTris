"""Test stock-limited scoring-pair labels on natural public fallback roots."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from chain_audit import assert_live, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger, lock_keys, public_roots
from pc10_early_pc5 import read, replay, output
from pressure_preterminal_audit import fast_holes, height
from retro_boundary_hold_summary import estimate
from retro_boundary_hold_value import fallback, ordinal, raw_tail
from retro_reentry import load_rollout
from retro_retile_closure import digest

PER_SEED = 4
WORLDS = 4
TEACH_HORIZON = 8
WIDTH = 12
FOLLOW_HORIZON = 24
HORIZONS = (8, FOLLOW_HORIZON)
PANELS = ("dev", "rep")
THRESHOLD = 0.25


def pin(args):
    expected = read(args.verified)["inputs"]
    if (digest(args.dev), digest(args.rep)) != (
        expected["actual"],
        expected["other_actual"],
    ):
        raise ValueError(
            "Maturity and scorer assumptions require verified closed2649 traces"
        )
    rules = shapes_and_kicks()
    cohort = {}
    for panel in PANELS:
        census = {}
        roots = []
        for game in read(getattr(args, panel))["episodes"]:
            seed = game["seed"]
            candidates = []
            for i, board, bank, combo, pieces, mask in public_roots(game, rules):
                event = game["trajectory"][i]
                if (
                    not any(board)
                    or bank < 4
                    or not pieces[1]
                    or event["decision_reason"] != "anytime_mcts"
                    or i + FOLLOW_HORIZON > game["locks"]
                ):
                    continue
                candidates.append(
                    dict(
                        seed=seed,
                        lock=i + 1,
                        board=board,
                        public=((pieces[0], *pieces[2:]), mask, pieces[1], bank, combo),
                        factual=dict(
                            keys=lock_keys(event["keys"]),
                            board=event["board"],
                            effect=event["effect"],
                            hold=event["pieces_after"][1],
                        ),
                    )
                )
            census[seed] = len(candidates)
            candidates.sort(
                key=lambda r: ordinal("scoring-pair-root-v1", seed, r["lock"])
            )
            if len(candidates) < PER_SEED:
                raise ValueError("Insufficient prospective roots for a source seed")
            roots.extend(candidates[:PER_SEED])
        cohort[panel] = {"roots": roots, "eligible_by_seed": census}
    output(
        args.out,
        dict(
            sources={
                name: digest(getattr(args, name)) for name in (*PANELS, "verified")
            },
            teacher=dict(worlds=WORLDS, beam_width=WIDTH, horizon=TEACH_HORIZON),
            eval_horizon=FOLLOW_HORIZON,
            cohort=cohort,
        ),
    )


def native_step(batch, slot):
    return dict(
        keys=lock_keys(batch.keys[slot].tolist()),
        board=batch.boards[slot].tolist(),
        effect=batch.effects[slot].tolist(),
        hold=int(batch.next_pieces[slot, 1]),
    )


def piece_queue(visible, hold):
    return visible[0], hold, *visible[1:]


def support(handles):
    max_gain, ready = 0, 0
    for _, _, lines, attack, died in handles:
        if not died and lines:
            max_gain = max(max_gain, int(attack))
            ready += 1
    return max_gain, ready


def attributes(board, strength, count):
    masses = np.array([int(r).bit_count() for r in board[-7:]])
    cols = np.zeros(10, dtype=int)
    for y, row in enumerate(board):
        for x in range(10):
            if not cols[x] and row & (1 << x):
                cols[x] = 40 - y
    return [
        max(cols),
        int(cols.sum()),
        np.abs(np.diff(cols)).sum(),
        fast_holes(tuple(board)),
        sum(masses),
        *masses[-4:],
        strength,
        min(count, 10),
    ]


def shortlist(engine, root):
    visible, mask, hold, bank, combo = root["public"]
    base = root["factual"]
    base_key = tuple(base["board"]), tuple(base["effect"]), base["hold"]
    options = engine.enumerate(
        [root["board"]], [piece_queue(visible, hold)], [bank], [combo]
    )
    choices = {}
    factual = None
    for slot, (new_bank, _, lines, _, died) in enumerate(options.effects):
        if died or new_bank < bank:
            continue
        move = native_step(options, slot)
        key = tuple(move["board"]), tuple(move["effect"]), move["hold"]
        if key == base_key:
            factual = slot
        elif not lines:
            choices.setdefault(key, slot)
    if factual is None:
        raise ValueError(
            "The recorded physical move is absent from the native keep set"
        )
    indices = [factual, *(slot for slot in choices.values() if slot != factual)]
    holds = options.next_pieces[indices, 1]
    second = engine.enumerate(
        options.boards[indices],
        [piece_queue((*visible[1:], 1), h) for h in holds],
        options.effects[indices, 0],
        options.effects[indices, 1],
    )
    ready = []
    for j, slot in enumerate(indices):
        segment = second.effects[second.offsets[j] : second.offsets[j + 1]]
        filters = segment[:, 0] >= options.effects[slot, 0]
        ready.append(support(segment[filters]))
    values = []
    near = sorted(
        range(1, len(indices)),
        key=lambda j: (options.board_cost[indices[j]], indices[j]),
    )
    prepared = sorted(
        range(1, len(indices)),
        key=lambda j: (
            -ready[j][0],
            -ready[j][1],
            options.board_cost[indices[j]],
            indices[j],
        ),
    )
    for j in dict.fromkeys([0, *near[:3], *prepared[:3]]):
        slot = indices[j]
        move = base if j == 0 else native_step(options, slot)
        shape = attributes(move["board"], *ready[j])
        _, nc, lines, attack, _ = move["effect"]
        held = move["hold"]
        features = [
            *shape,
            lines,
            attack,
            nc,
            int(move["keys"][0] == 1),
            int(options.moves[slot, 4]),
            sum(p == 6 for p in visible[:3]) * shape[-2],
            sum(p == 6 for p in visible[3:]) * shape[-2],
            int(held == 6),
            int(visible[1] == held),
            int(mask & (1 << 5) != 0),
            shape[3] - fast_holes(tuple(root["board"])),
        ]
        values.append(
            dict(move=move, features=[float(x) for x in features], native_slot=slot)
        )
    return values


@dataclass
class Branch:
    group: int
    steps: tuple
    credit: int
    rows: int
    previous: int
    previous_margin: int
    hit: bool


def candidate_score(branch):
    return branch.credit - 3 * branch.rows


def teach(engine, root, choices, raw, stratified):
    _, _, _, bank, _ = root["public"]
    branches = []
    for j, choice in enumerate(choices):
        move = choice["move"]
        b, _, lines, gross, _ = move["effect"]
        if any(move["board"]):
            branches.append(Branch(j, (move,), gross + b - bank, lines, 0, 0, False))
    result = [{"best": None, "streak": None} for _ in choices]
    top, enclosed = (
        max(7, height(root["board"]) + 2),
        fast_holes(tuple(root["board"])) + 2,
    )
    for lock in range(2, TEACH_HORIZON + 1):
        if not branches:
            break
        ancestor = [p.steps[-1] for p in branches]
        horizon_queue = raw[lock - 1 : lock + 5]
        banks = np.array([s["effect"][0] for s in ancestor])
        batch = engine.enumerate(
            [s["board"] for s in ancestor],
            [piece_queue(horizon_queue, s["hold"]) for s in ancestor],
            banks,
            [s["effect"][1] for s in ancestor],
        )
        origin = np.repeat(np.arange(len(ancestor)), np.diff(batch.offsets))
        nb, nc, lines, gross, died = batch.effects.T
        alive = (nb >= banks[origin]) & (died == 0) & batch.boards.any(axis=1)
        prior_credit = np.array([b.credit for b in branches])[origin]
        rows = np.array([b.rows for b in branches])[origin] + lines
        single = gross + nb - banks[origin]
        credit = prior_credit + single
        last = np.array([b.previous for b in branches])[origin]
        last_margin = np.array([b.previous_margin for b in branches])[origin]
        margin = single - 3 * lines
        first_build = np.array([b.steps[0]["effect"][2] == 0 for b in branches])[origin]
        hit = np.array([b.hit for b in branches])[origin] | (
            first_build
            & (lines > 0)
            & (last >= 2)
            & (lock - last <= 2)
            & (last_margin + margin >= 0)
            & (lock <= 6)
        )
        groups = np.array([b.group for b in branches])[origin]
        ranks = credit - 3 * rows - 0.07 * batch.board_cost + 0.2 * (lines > 0)
        next_branches = []
        for group in range(len(choices)):
            for has_hit in (False, True):
                legal = alive & (groups == group) & (hit == has_hit)
                if lock == TEACH_HORIZON:
                    legal &= (rows >= 2) & (~batch.boards[:, : 40 - top].any(axis=1))
                ordered = np.flatnonzero(legal)
                if lock == TEACH_HORIZON:
                    order = np.lexsort(
                        (batch.board_cost[ordered], 3 * rows[ordered] - credit[ordered])
                    )
                else:
                    order = np.argsort(-ranks[ordered], kind="stable")
                ordered = ordered[order]
                visited = set()
                selected, overflow = [], []
                quotas = Counter()
                for slot in ordered:
                    old = branches[origin[slot]]
                    old_move = old.steps[-1]
                    recent = lock if lines[slot] else old.previous
                    recent_margin = (
                        int(margin[slot]) if lines[slot] else old.previous_margin
                    )
                    key = (
                        batch.boards[slot].tobytes(),
                        batch.next_pieces[slot, 1],
                        nc[slot],
                        recent,
                        recent_margin,
                    )
                    if key in visited:
                        continue
                    visited.add(key)
                    row_bucket = min(2, rows[slot])
                    full_bucket = stratified and quotas[row_bucket] >= WIDTH // 3
                    if lock < TEACH_HORIZON and full_bucket and len(overflow) >= WIDTH:
                        continue
                    new = Branch(
                        group,
                        (*old.steps, native_step(batch, slot)),
                        int(credit[slot]),
                        int(rows[slot]),
                        recent,
                        recent_margin,
                        has_hit,
                    )
                    if lock == TEACH_HORIZON:
                        if fast_holes(tuple(new.steps[-1]["board"])) > enclosed:
                            continue
                        if result[group]["best"] is None or candidate_score(
                            new
                        ) > candidate_score(result[group]["best"]):
                            result[group]["best"] = new
                        if has_hit and (
                            result[group]["streak"] is None
                            or candidate_score(new)
                            > candidate_score(result[group]["streak"])
                        ):
                            result[group]["streak"] = new
                        break
                    if (
                        new.credit < old.credit
                        or new.steps[-1]["effect"][0] < old_move["effect"][0]
                    ):
                        raise ValueError(
                            "Teacher accrued a lower preserving bank or credit"
                        )
                    if full_bucket:
                        overflow.append(new)
                    else:
                        selected.append(new)
                        quotas[row_bucket] += 1
                    if len(selected) >= WIDTH:
                        break
                next_branches.extend((selected + overflow)[:WIDTH])
        branches = next_branches
    return result


def label(args):
    cohort = read(args.cohort)
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    reports = {}
    verified = 0
    for panel, data in cohort["cohort"].items():
        labelled = []
        for root in data["roots"]:
            entries = shortlist(engine, root)
            cases = []
            for i in range(WORLDS):
                raw = raw_tail(root, i, TEACH_HORIZON + 8, "scoring-pair-teacher-v1")
                result = teach(engine, root, entries, raw, args.stratified)
                records = []
                paths = set()
                for r in result:
                    plans = {}
                    for kind, branch in r.items():
                        if branch is None:
                            plans[kind] = None
                            continue
                        signature = tuple(tuple(s["keys"]) for s in branch.steps)
                        if signature not in paths:
                            verified += replay(
                                environment,
                                root["seed"],
                                root["public"],
                                raw,
                                branch.steps,
                                root["board"],
                                rules,
                            )
                            paths.add(signature)
                        plans[kind] = dict(
                            adjusted=candidate_score(branch), steps=branch.steps
                        )
                    records.append(plans)
                cases.append(dict(raw=raw, classes=records))
            targets = []
            for j in range(len(entries)):
                gains = []
                hits = 0
                for case in cases:
                    control = case["classes"][0]["best"]
                    opinion = case["classes"][j]["streak"]
                    common = case["classes"][j]["best"]
                    hits += opinion is not None
                    if control is None or common is None:
                        continue
                    gains.append((opinion or common)["adjusted"] - control["adjusted"])
                targets.append(
                    dict(
                        peer_worlds=len(gains),
                        streak_worlds=hits,
                        mean_gain=float(np.mean(gains))
                        if len(gains) == WORLDS
                        else None,
                    )
                )
            labelled.append(
                dict(root=root, candidates=entries, targets=targets, worlds=cases)
            )
            print(
                panel,
                len(labelled),
                root["seed"],
                root["lock"],
                max(t["streak_worlds"] for t in targets),
                flush=True,
            )
        reports[panel] = labelled
    if "tensorflow" in sys.modules:
        raise ValueError("CPU label generation loaded TensorFlow")
    output(
        args.out,
        dict(
            cohort_sha256=digest(args.cohort),
            stratified=args.stratified,
            panels=reports,
            verified_locks=verified,
        ),
    )


def targets(row):
    return [
        i
        for i, quality in enumerate(row["targets"])
        if i and quality["mean_gain"] is not None and quality["streak_worlds"] >= 3
    ]


def fit(rows):
    x, y = [], []
    for row in rows:
        base = np.array(row["candidates"][0]["features"])
        winners = set(targets(row))
        for i in range(1, len(row["candidates"])):
            after = np.array(row["candidates"][i]["features"])
            score = row["targets"][i]["mean_gain"]
            if score is not None:
                x.append(after - base)
                y.append(score if i in winners else min(0, score))
    z = np.array(x)
    scale = np.maximum(np.std(z, axis=0), 0.2)
    normalized = z / scale
    weights = np.linalg.solve(
        normalized.T @ normalized + 8 * np.eye(z.shape[1]), normalized.T @ y
    )
    return weights / scale


def choices(row, weights):
    oracle = max(targets(row), key=lambda j: row["targets"][j]["mean_gain"], default=0)
    if oracle and row["targets"][oracle]["mean_gain"] <= THRESHOLD:
        oracle = 0
    base = np.array(row["candidates"][0]["features"])
    scores = [
        (np.array(entry["features"]) - base) @ weights for entry in row["candidates"]
    ]
    ranker = int(np.argmax(scores))
    if scores[ranker] <= THRESHOLD:
        ranker = 0
    unrestricted = []
    for i in range(1, len(scores)):
        pairs = [
            (c["classes"][0]["best"], c["classes"][i]["best"]) for c in row["worlds"]
        ]
        if all(a and b for a, b in pairs):
            advantage = np.mean([b["adjusted"] - a["adjusted"] for a, b in pairs])
            if advantage > THRESHOLD:
                unrestricted.append((advantage, -i))
    generic_teacher = -max(unrestricted)[1] if unrestricted else 0
    return {
        "mcts": 0,
        "teacher": oracle,
        "student": ranker,
        "geometry": min(1, len(scores) - 1),
        "generic_teacher": generic_teacher,
    }


def play(engine, root, first, raw, rules):
    _, _, hold, bank, combo = root["public"]
    board = root["board"]
    steps, ends = [], {}
    for i in range(FOLLOW_HORIZON):
        visible = raw[i : i + 6]
        move = first if not i else fallback(engine, board, visible, hold, bank, combo)
        if move is None:
            break
        before = bank
        board, bank, combo, hold = independent_step(
            board, visible[0], hold, bank, combo, move, rules
        )
        assert_live(board)
        if bank < before or hold != move["hold"]:
            raise ValueError(
                "Evaluation continuation spent the bank or lost hold parity"
            )
        steps.append(move)
        if i + 1 in HORIZONS:
            end = ledger(steps, root["public"][3])
            ends[i + 1] = dict(
                **end, adjusted=end["credit"] + 0.3 * end["ending_cells"]
            )
    return dict(steps=steps, ends=ends)


def summary(rows):
    metrics = ("generated", "net_bank", "credit", "ending_cells", "adjusted")
    reports = {}
    for arm in ("teacher", "student", "geometry", "generic_teacher"):
        horizon = {}
        for h in HORIZONS:
            paired = defaultdict(list)
            count = 0
            for row in rows:
                for t in row["trials"]:
                    a, b = (t["arms"][k]["ends"].get(h) for k in (arm, "mcts"))
                    if a and b:
                        count += 1
                        paired[row["seed"]].append([a[k] - b[k] for k in metrics])
            horizon[h] = dict(
                compared=count,
                delta=dict(zip(metrics, estimate(paired), strict=True))
                if paired
                else {},
            )
        reports[arm] = dict(
            changes=sum(r["chosen"][arm] != 0 for r in rows), horizons=horizon
        )
    return reports


def evaluate(args):
    labels = read(args.labels)
    fit_rows = labels["panels"]["dev"]
    weights = fit(fit_rows)
    rules, engine, environment = shapes_and_kicks(), load_rollout(), core()
    rows, verified = [], 0
    for entry in labels["panels"]["rep"]:
        root = entry["root"]
        chosen = choices(entry, weights)
        trials = []
        for i in range(WORLDS):
            raw = raw_tail(root, i, FOLLOW_HORIZON + 8, "scoring-pair-test-v1")
            alternatives = {}
            for j in sorted(set(chosen.values())):
                branch = play(engine, root, entry["candidates"][j]["move"], raw, rules)
                verified += replay(
                    environment,
                    root["seed"],
                    root["public"],
                    raw,
                    branch["steps"],
                    root["board"],
                    rules,
                )
                alternatives[j] = branch
            trials.append(
                dict(raw=raw, arms={arm: alternatives[j] for arm, j in chosen.items()})
            )
        rows.append(
            dict(seed=root["seed"], lock=root["lock"], chosen=chosen, trials=trials)
        )
    if "tensorflow" in sys.modules:
        raise ValueError("CPU evaluation loaded TensorFlow")
    output(
        args.out,
        dict(
            label_sha256=digest(args.labels),
            verified=verified,
            weights=weights.tolist(),
            labels_by_panel={
                name: dict(
                    Counter(
                        max((t["streak_worlds"] for t in row["targets"]), default=0)
                        for row in data
                    )
                )
                for name, data in labels["panels"].items()
            },
            summary=summary(rows),
            rows=rows,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, arguments, function in (
        ("pin", ("dev", "rep", "verified", "out"), pin),
        ("label", ("cohort", "out"), label),
        ("evaluate", ("labels", "out"), evaluate),
    ):
        cmd = sub.add_parser(name)
        for x in arguments:
            cmd.add_argument(x, type=Path)
        if name == "label":
            cmd.add_argument("--stratified", action="store_true")
        cmd.set_defaults(run=function)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    args.run(args)


if __name__ == "__main__":
    main()
