"""Export exact public MCTS action targets and observed discounted value labels."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path

import numpy as np

from distill_preview import CAPACITY, classes, digest, pack_root, read_data, write_data
from fit_pairs import INPUTS, SPECS, split_groups
from offline_frontier import native_modules
from public_mcts_review import verify
from student_combo_targets import NAMES, replay_step, seed_draws, shapes_and_kicks


FORMAT = "qtris-public-mcts-trace-labels-v1"
DEFAULT_RESERVED = Path(__file__).with_name("sold_pc18_distill_holdout01.json")
DIAGNOSTIC, TRAIN, VALIDATION = range(3)
PAD = 11


def return_windows(effects, horizons, gamma):
    """Discount each paid-bank increment and generated attack at the lock that earned it."""
    length = len(effects)
    earned = effects[:, 3].astype(np.float64)
    potential = np.where((effects[:, 0] >= 4) & (effects[:, 4] == 0), effects[:, 0], 0)
    increment = np.diff(np.r_[0, potential]).astype(np.float64)
    productive = np.where(effects[:, 0] > np.r_[-1, effects[:-1, 0]], earned, 0)
    arrays = {
        name: np.zeros((length, len(horizons)), np.float32)
        for name in (
            "discounted_realized",
            "discounted_net_payable",
            "discounted_productive",
        )
    }
    observed = np.zeros((length, len(horizons)), np.int32)
    resolved = np.zeros_like(observed, dtype=bool)
    death = np.zeros_like(resolved)
    source = (earned, increment, productive)
    discounts = gamma ** np.arange(min(max(horizons), length), dtype=np.float64)
    dies = bool(length and effects[-1, 4])
    for i in range(length):
        for h, horizon in enumerate(horizons):
            span = min(horizon, length - i)
            reaches_death = dies and i + span == length
            death[i, h] = reaches_death
            observed[i, h] = span
            resolved[i, h] = span == horizon or reaches_death
            for target, values in zip(arrays.values(), source, strict=True):
                target[i, h] = np.dot(discounts[:span], values[i : i + span])
    return dict(
        **arrays,
        value_target=arrays["discounted_realized"] + arrays["discounted_net_payable"],
        value_mask=resolved,
        value_observed_locks=observed,
        value_death=death,
    )


def canonical(keys):
    keys = tuple(int(k) for k in keys)
    if 10 not in keys:
        raise ValueError("Recorded action lacks HARD_DROP")
    end = keys.index(10)
    if not (1 <= end + 1 <= 15) or keys[end + 1 :] != (PAD,) * (len(keys) - end - 1):
        raise ValueError("Recorded keys continue past HARD_DROP")
    return keys[: end + 1]


def remaining_bag(raw, cursor):
    revealed = cursor + 6
    phase = revealed % 7
    bag = raw[revealed - phase : revealed]
    return 127 ^ sum(1 << (kind - 1) for kind in bag) if phase else 0


def action_identity(before, event):
    held = before[1]
    advance = 1 + (event["keys"][0] == 1 and not held)
    return (
        tuple(event["board"]),
        tuple(event["effect"]),
        event["pieces_after"][1],
        advance,
    )


def selected_episode_flags(game):
    trace = game["trajectory"]
    attempts = len(game.get("timings", ()))
    all_matched = (
        game.get("mcts_matches") == attempts
        and attempts in (len(trace), len(trace) + 1)
    ) or (
        not attempts
        and not game.get("censored")
        and game.get("mcts_matches") == len(trace)
    )
    selected = []
    work = game.get("completed_simulations_by_decision", ())
    for i, event in enumerate(trace):
        reason = event.get("decision_reason")
        confirmed = (
            reason in {"mcts_keep", "mcts_inactive"}
            if reason is not None
            else all_matched
        )
        if reason == "anytime_mcts":
            confirmed = i < len(work) and work[i] > 0
        selected.append(
            event.get("mcts_selected", event.get("used_inference", confirmed)) is True
        )
    return selected


def candidate_class(
    batch, ids, key_slots, keys, effects, board, after_hold, after=None
):
    exact = key_slots.get(keys)
    if exact is not None and (
        (batch.boards[exact] == board).all()
        and (batch.effects[exact] == effects).all()
        and batch.next_pieces[exact, 1] == after_hold
    ):
        predicted = batch.next_pieces[exact]
        if after is None or np.all((predicted == -1) | (predicted == after)):
            return int(ids[exact]), "exact_key"
    survivors = np.all(batch.boards == board, axis=1)
    survivors &= np.all(batch.effects == effects, axis=1)
    survivors &= batch.next_pieces[:, 1] == after_hold
    survivors &= batch.moves[:, 0] == (keys[0] == 1)
    if after is not None:
        predicted = batch.next_pieces
        survivors &= np.all((predicted == -1) | (predicted == after), axis=1)
    found = np.flatnonzero(survivors)
    possible = set(map(int, ids[found]))
    if len(possible) == 1 and -1 not in possible:
        return possible.pop(), "effect_alias"
    return -1, "outside_admitted_or_unmapped"


def map_visits(event, batch, ids, key_slots, board, public, bank, combo, rules):
    raw = tuple([int(public[0]), *map(int, public[2:])])
    visit_counts = np.zeros(CAPACITY, np.int64)
    seen = np.zeros(CAPACITY, bool)
    coverage = Counter()
    for given_keys, count in event.get("search_targets", ()):
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Expected nonnegative integer search visits")
        keys = canonical(given_keys)
        simulated = replay_step(board, raw, 0, int(public[1]), bank, combo, keys, rules)
        group, method = candidate_class(
            batch,
            ids,
            key_slots,
            keys,
            simulated.effects,
            simulated.board,
            simulated.hold,
        )
        coverage[method] += 1
        if group < 0:
            coverage["unmapped_native_visits"] += count
            continue
        seen[group] = True
        visit_counts[group] += count
    return visit_counts, seen, coverage


def extract_root(batch, event, board, public, bank, combo, selected, rules, counts):
    if len(batch.moves) > CAPACITY:
        counts["capacity_skipped"] += 1
        return None
    ids, reps = classes(batch, bank)
    key_slots = {canonical(row): i for i, row in enumerate(batch.keys)}
    chosen_keys = canonical(event["keys"])
    group, match = candidate_class(
        batch,
        ids,
        key_slots,
        chosen_keys,
        event["effect"],
        event["board"],
        event["pieces_after"][1],
        event["pieces_after"],
    )
    counts[match] += 1
    counts["legal_candidate_slots"] += len(batch.moves)
    counts["admitted_classes"] += len(reps)
    counts["forced_keep"] += len(reps) == 1
    counts["single_or_no_keep"] += len(reps) < 2
    counts["unverified_search_selection"] += not selected
    counts["selected_not_admissible_or_unmapped"] += selected and group < 0
    policy_mask = selected and group >= 0 and len(reps) >= 2
    target = np.zeros(CAPACITY, np.float32)
    if policy_mask:
        target[group] = 1
    visits, seen, work = (
        map_visits(
            event, batch, ids, key_slots, board.tolist(), public, bank, combo, rules
        )
        if policy_mask
        else (np.zeros(CAPACITY, np.int64), np.zeros(CAPACITY, bool), Counter())
    )
    counts.update({f"visit_{name}": value for name, value in work.items()})
    mass = int(visits.sum())
    visit_mask = policy_mask and mass > 0 and not work["unmapped_native_visits"]
    if visit_mask:
        counts["visit_policy_rows"] += 1
        counts["visit_top_agrees_with_execution"] += bool(visits[group] == visits.max())
    counts["one_hot_policy_rows"] += policy_mask
    return dict(
        **pack_root(board, public, bank, combo, batch.moves),
        class_ids=ids,
        admitted_classes=np.arange(CAPACITY) < len(reps),
        selected_class=np.int32(group),
        search_selected=np.bool_(selected),
        policy_target=target,
        policy_mask=np.bool_(policy_mask),
        visit_target=(visits / mass).astype(np.float32)
        if visit_mask
        else np.zeros(CAPACITY, np.float32),
        visit_counts=visits,
        visit_seen=seen,
        visit_mask=np.bool_(visit_mask),
        chosen_keys=np.asarray(
            (*chosen_keys, *([PAD] * (15 - len(chosen_keys)))), dtype=np.int8
        ),
    )


HYBRID_CONTROLLER = "public closed-book PC10 with anytime QTris MCTS fallback"
PLANNER_REASONS = {
    "pc_book_cold",
    "pc_book_warm",
    "pc_book_salvage",
    "pc_repair",
    "pc_target_repair",
    "public_pc_finish",
}


def parse_source(path, include_hybrid=False):
    data = json.loads(path.read_text())
    hybrid = (
        include_hybrid
        and data.get("controller") == HYBRID_CONTROLLER
        and data.get("book_sha256")
        and data.get("enforce_deadline")
    )
    if not data.get("episodes") or not (
        hybrid or "public" in data.get("determinization", "")
    ):
        raise ValueError(
            f"Expected an archived first-party public MCTS report at {path}"
        )
    if any(g.get("locks") != len(g.get("trajectory", ())) for g in data["episodes"]):
        raise ValueError(f"Trace length differs from episode locks at {path}")
    return data


def rows_for(source, engine, rules, args, counts):
    from student_combo_targets import Step

    batch_type = import_module(engine.__module__).RolloutBatch
    for game in source["episodes"]:
        verify(game, rules)
        trace = game["trajectory"]
        if not trace:
            continue
        raw = tuple(map(NAMES.index, seed_draws(game["seed"], len(trace) + 8)))
        effects = np.array([event["effect"] for event in trace], np.int32)
        returns = return_windows(effects, args.horizons, args.gamma)
        selected = selected_episode_flags(game)
        skipped_search = np.r_[0, np.cumsum(~np.asarray(selected, dtype=bool))]
        rows = np.arange(len(trace))[:, None]
        stops = rows + returns["value_observed_locks"]
        returns["value_search_only_mask"] = returns["value_mask"] & (
            skipped_search[stops] == skipped_search[rows]
        )
        draw, before = 0, Step((0,) * 40, (-1, -1, 0, 0, 0), (), 0, 0, 0, 0)
        sampled = []
        for i, event in enumerate(trace):
            public = np.asarray(event["pieces_before"], np.int32)
            if i % args.stride == 0:
                sampled.append((i, before, public, draw, event))
            draw += 1 + (event["keys"][0] == 1 and not public[1])
            before = Step(
                tuple(event["board"]),
                tuple(event["effect"]),
                (),
                draw,
                event["pieces_after"][1],
                0,
                0,
            )
        for start in range(0, len(sampled), 48):
            cohort = sampled[start : start + 48]
            batch = engine.enumerate(
                [root.board for _, root, _, _, _ in cohort],
                [public for _, _, public, _, _ in cohort],
                [root.bank for _, root, _, _, _ in cohort],
                [root.combo for _, root, _, _, _ in cohort],
            )
            for j, (i, root, public, draw, event) in enumerate(cohort):
                counts["sampled_roots"] += 1
                lo, hi = batch.offsets[j : j + 2]
                section = slice(lo, hi)
                local = batch_type(
                    np.array([0, hi - lo], np.int64),
                    batch.moves[section],
                    batch.keys[section],
                    batch.boards[section],
                    batch.effects[section],
                    batch.next_pieces[section],
                    batch.board_cost[section],
                )
                record = extract_root(
                    local,
                    event,
                    np.array(root.board, np.uint16),
                    public,
                    root.bank,
                    root.combo,
                    selected[i]
                    or (
                        getattr(args, "include_hybrid", False)
                        and source.get("controller") == HYBRID_CONTROLLER
                        and event.get("decision_reason") in PLANNER_REASONS
                    ),
                    rules,
                    counts,
                )
                if record is None:
                    continue
                record["search_selected"] = np.bool_(selected[i])
                yield dict(
                    **record,
                    **{name: values[i] for name, values in returns.items()},
                    group=np.int64(game["seed"]),
                    lock=np.int32(i + 1),
                    raw_draw=np.int32(draw),
                    bag_remainder=np.uint8(remaining_bag(raw, draw)),
                    full_board=np.asarray(root.board, np.uint16),
                    selected_afterboard=np.asarray(event["board"], np.uint16),
                    selected_effects=np.asarray(event["effect"], np.int32),
                    selected_after_hold=np.int8(event["pieces_after"][1]),
                    selected_draw_advance=np.int8(
                        1 + (event["keys"][0] == 1 and not public[1])
                    ),
                )


def reserve_seeds(path):
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return {int(seed) for seed in data}
    if "seeds" in data:
        return {int(seed) for seed in data["seeds"]}
    return {int(game["seed"]) for game in data["episodes"]}


def assign(groups, reserved, requested, seed):
    codes = np.full(len(groups), DIAGNOSTIC, np.int8)
    allowed = np.flatnonzero(~np.isin(groups, list(reserved)))
    distinct = set(map(int, groups[allowed]))
    if requested and not set(requested) <= distinct:
        raise ValueError(
            "Explicit validation seeds must be non-reserved exported groups"
        )
    if len(distinct) < 2:
        return codes
    train, valid = split_groups(
        groups[allowed], np.ones(len(allowed)), requested, np.random.default_rng(seed)
    )
    codes[allowed[train]], codes[allowed[valid]] = TRAIN, VALIDATION
    return codes


def trace_agreement(path, current, rules):
    source = parse_source(path)
    reference = {}
    for game in source["episodes"]:
        verify(game, rules)
        prior = ((0,) * 40, (-1, -1))
        draw = 0
        raw = tuple(map(NAMES.index, seed_draws(game["seed"], game["locks"] + 8)))
        for i, event in enumerate(game["trajectory"], 1):
            before = event["pieces_before"]
            key = game["seed"], i, prior, tuple(before), remaining_bag(raw, draw)
            physical = action_identity(before, event)
            reference[key] = physical
            prior = tuple(event["board"]), tuple(event["effect"][:2])
            draw += physical[-1]
    counts = Counter()
    for i in range(len(current["group"])):
        key = (
            int(current["group"][i]),
            int(current["lock"][i]),
            (
                tuple(current["full_board"][i]),
                tuple(map(int, current["state"][i, :2])),
            ),
            tuple(current["pieces"][i]),
            int(current["bag_remainder"][i]),
        )
        if key not in reference:
            continue
        counts["exact_public_roots"] += 1
        chosen = (
            tuple(current["selected_afterboard"][i]),
            tuple(current["selected_effects"][i]),
            int(current["selected_after_hold"][i]),
            int(current["selected_draw_advance"][i]),
        )
        counts["agree"] += chosen == reference[key]
        counts["disagree"] += chosen != reference[key]
    return dict(source=str(path), sha256=digest(path), matched=dict(counts))


def descriptor_agreement(path, current):
    with np.load(path, allow_pickle=False) as f:
        wanted = (*INPUTS, "winner", "loser", "ranked", "scores", "class_ids")
        reference = {key: f[key] for key in wanted if key in f}
    if not all(key in reference for key in INPUTS):
        raise ValueError("Comparator needs the public attention inputs")
    counts = Counter()
    by_obs = defaultdict(list)
    for i in range(len(reference["board"])):
        key = tuple(reference[key][i].tobytes() for key in ("board", "pieces", "state"))
        by_obs[key].append(i)
    for i in np.flatnonzero(current["policy_mask"]):
        key = tuple(current[key][i].tobytes() for key in ("board", "pieces", "state"))
        if key not in by_obs:
            continue
        counts["matched_network_observation_roots"] += 1
        a = current["selected_class"][i]
        descriptors = {
            row.tobytes()
            for row in current["placements"][i, current["class_ids"][i] == a]
        }
        for j in by_obs[key]:
            matches = [
                k
                for k in np.flatnonzero(reference["mask"][j])
                if reference["placements"][j, k].tobytes() in descriptors
            ]
            if "winner" in reference and "loser" in reference:
                agrees = int(reference["winner"][j]) in matches
                disagrees = int(reference["loser"][j]) in matches
            elif all(field in reference for field in ("class_ids", "ranked", "scores")):
                ranked = reference["ranked"][j]
                scores = reference["scores"][j]
                covered = {
                    int(reference["class_ids"][j, k])
                    for k in matches
                    if reference["class_ids"][j, k] >= 0
                    and ranked[reference["class_ids"][j, k]]
                }
                best = scores[ranked].max() if ranked.any() else None
                agrees = any(scores[c] == best for c in covered)
                disagrees = bool(covered) and not agrees
            else:
                raise ValueError(
                    "Comparator has neither pair preferences nor partial ranks"
                )
            if agrees and disagrees:
                counts["ambiguous_alias"] += 1
            elif agrees:
                counts["agrees_on_known_target"] += 1
            elif disagrees:
                counts["disagrees_on_known_target"] += 1
            else:
                counts["chosen_not_ranked"] += 1
    return dict(source=str(path), sha256=digest(path), matched=dict(counts))


def load_fit_view(path, temperature, use_visits=False):
    """Adapt distributions to the existing frozen-decoder rank fitter."""
    data, audit = read_data(path, FORMAT)
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("Positive finite temperature required")
    target, mask = (
        ("visit_target", "visit_mask")
        if use_visits
        else ("policy_target", "policy_mask")
    )
    fit = np.flatnonzero((data["split"] == TRAIN) & data[mask])
    valid = np.flatnonzero((data["split"] == VALIDATION) & data[mask])
    reserved = set(audit["reserved_seeds"]) | reserve_seeds(DEFAULT_RESERVED)
    train_seeds = set(map(int, data["group"][fit]))
    valid_seeds = set(map(int, data["group"][valid]))
    if (
        not train_seeds
        or not valid_seeds
        or (train_seeds | valid_seeds) & reserved
        or train_seeds & valid_seeds
    ):
        raise ValueError("This target has no seed-disjoint train/validation assignment")
    probabilities = data[target]
    eligible = data["admitted_classes"]
    if (
        probabilities.shape != eligible.shape
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any((probabilities > 0) & ~eligible)
        or not np.allclose(probabilities[data[mask]].sum(axis=1), 1)
    ):
        raise ValueError(
            "Each fitted row needs a normalized admitted-class distribution"
        )
    adapted = dict(data)
    log_prob = np.full(probabilities.shape, -1e9, np.float32)
    np.log(probabilities, out=log_prob, where=probabilities > 0)
    log_prob *= temperature
    adapted["scores"] = log_prob
    adapted["ranked"] = eligible
    return adapted, fit, valid, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path, action="append", default=[])
    parser.add_argument("--reserve-report", type=Path, action="append", default=[])
    parser.add_argument("--validation-seed", type=int, action="append", default=[])
    parser.add_argument("--horizons", type=int, nargs="+", default=[16, 48, 96])
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--include-hybrid",
        action="store_true",
        help="Include executed public PC planner and MCTS decisions as policy targets.",
    )
    parser.add_argument("--split-seed", type=int, default=20261130)
    parser.add_argument("--expected-episodes", type=int)
    args = parser.parse_args()
    if args.stride < 1 or min(args.horizons) < 1 or not 0 < args.gamma <= 1:
        parser.error("Positive horizons and stride and gamma in (0, 1] required")
    if args.expected_episodes is not None and args.expected_episodes < 1:
        parser.error("Expected episode count must be positive")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a fresh output")
    reserved = set().union(
        *(reserve_seeds(path) for path in [DEFAULT_RESERVED, *args.reserve_report])
    )
    roller, _ = native_modules()
    engine = roller(max_holes=50)
    rules = shapes_and_kicks()
    rows, sources = [], []
    fields = (
        "checkpoint",
        "checkpoint_sha256",
        "sims",
        "leaves",
        "device",
        "determinization",
        "enforce_deadline",
        "total_attack_credit",
        "anytime",
        "search_budget_ms",
    )
    profiles = []
    hashes = [digest(path) for path in args.source]
    if args.include_hybrid:
        fields += (
            "controller",
            "book_sha256",
            "overlay_sha256",
            "opening_table_sha256",
            "repair_library_sha256",
            "salvage_library_sha256",
            "fallback_finish",
            "prefetch_forced_exit",
            "fallback_ms",
            "planner_ms",
            "decision_ms",
            "pc_prior_bonus",
            "warm_credit_target",
            "worlds",
            "root_halving_candidates",
            "hybrid_leaf_value_sha256",
            "static_pc_leaf",
            "target_repair",
        )
    reports = [parse_source(path, args.include_hybrid) for path in args.source]
    got = sum(len(report["episodes"]) for report in reports)
    if args.expected_episodes is not None and got != args.expected_episodes:
        raise ValueError(
            f"Expected {args.expected_episodes} closed episodes, found {got}"
        )
    for path, source, fingerprint in zip(args.source, reports, hashes, strict=True):
        profile = {name: source.get(name) for name in fields}
        if profiles and profile != profiles[0]:
            raise ValueError(
                "Combine only source traces with the same native search profile"
            )
        profiles.append(profile)
        counts = Counter()
        rows.extend(rows_for(source, engine, rules, args, counts))
        if digest(path) != fingerprint:
            raise ValueError(f"Source changed while exporting {path}")
        sources.append(
            dict(
                path=str(path),
                sha256=fingerprint,
                profile=profile,
                coverage=dict(counts),
                episode_seeds=sorted({g["seed"] for g in source["episodes"]}),
            )
        )
    if not rows:
        raise ValueError("No exact public inputs exported")
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    for name in INPUTS:
        shape, dtype = SPECS[name]
        if arrays[name].shape != (len(rows), *shape) or arrays[name].dtype != dtype:
            raise ValueError(f"Invalid shared attention input {name}")
    arrays["split"] = assign(
        arrays["group"], reserved, args.validation_seed, args.split_seed
    )
    splits = {}
    for name, code in (
        ("diagnostic", DIAGNOSTIC),
        ("train", TRAIN),
        ("validation", VALIDATION),
    ):
        selected = arrays["split"] == code
        splits[name] = dict(
            seeds=np.unique(arrays["group"][selected]).tolist(),
            rows=int(selected.sum()),
            selected_policy_rows=int(arrays["policy_mask"][selected].sum()),
            visit_policy_rows=int(arrays["visit_mask"][selected].sum()),
            resolved_value_rows=arrays["value_mask"][selected].sum(axis=0).tolist(),
            resolved_search_only_value_rows=arrays["value_search_only_mask"][selected]
            .sum(axis=0)
            .tolist(),
        )
    comparisons = [
        descriptor_agreement(path, arrays)
        if path.suffix == ".npz"
        else trace_agreement(path, arrays, rules)
        for path in args.compare
    ]
    write_data(
        args.output,
        arrays,
        dict(
            format=FORMAT,
            sources=sources,
            include_hybrid=args.include_hybrid,
            reserved_seeds=sorted(reserved),
            horizons=args.horizons,
            gamma=args.gamma,
            split_codes=dict(diagnostic=DIAGNOSTIC, train=TRAIN, validation=VALIDATION),
            target="root-inclusive discounted generated attack plus per-lock net payable change; death forfeits payable",
            value_censoring="resolved at a complete horizon or actual death; incomplete cap or interruption masked",
            splits=splits,
            comparisons=comparisons,
            usage="learned prior and value. Exact gameplay gates and held-out evaluation are separate",
        ),
    )
    print(json.dumps(dict(splits=splits, comparisons=comparisons), indent=2))


if __name__ == "__main__":
    main()
