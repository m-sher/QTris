"""Find expensive chain spends that give a distressed public board immediate room."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from pressure_risk_alternatives import load_scores, packed
from pressure_risk_sample import (
    BlockTensorFlow,
    COLS,
    NEURAL,
    public_helpers,
    replay_positions,
)


def geometry(board):
    from public_pressure_verify import holes

    rows = tuple(map(int, board @ COLS))
    height = len(rows) - next((i for i, row in enumerate(rows) if row), len(rows))
    return height, holes(rows)


def eligible(position, event, budget):
    view = position.observation
    return (
        event["decision_reason"] in NEURAL
        and view.b2b >= 4
        and not view.pending
        and budget >= 32
    )


def geometry_candidate(position, slot):
    chosen = position.candidates[slot]
    assert (
        chosen.is_keep
        and not chosen.possibly_dies
        and position.coverage_complete
        and position.features.known.all()
    )
    chosen_height, chosen_holes = geometry(chosen.pre_push_board)
    lowest_keep = min(
        geometry(c.pre_push_board)[0]
        for c in position.candidates
        if c.is_keep and not c.possibly_dies
    )
    safe_spends = [
        (geometry(c.pre_push_board), c)
        for c in position.candidates
        if c.breaks and not c.possibly_dies
    ]
    candidates = [
        (shape, c)
        for shape, c in safe_spends
        if shape[0] <= lowest_keep - 2 and shape[1] <= chosen_holes
    ]
    if not candidates:
        return bool(safe_spends), None
    (h, holes), alternate = min(
        candidates, key=lambda item: (*item[0], len(item[1].keys), item[1].keys)
    )
    bank = position.observation.b2b
    assert alternate.attack_bounds[0] >= bank and max(alternate.b2b_bounds) == -1
    return True, dict(
        chosen_keys=packed(chosen.keys),
        alternate_keys=packed(alternate.keys),
        chosen_height=chosen_height,
        chosen_holes=chosen_holes,
        min_keep_height=lowest_keep,
        alternate_height=h,
        alternate_holes=holes,
        bank=bank,
        attack=alternate.attack_bounds[0],
    )


def snapshot(seed, lock, position, group, budget, candidate, h24):
    view = position.observation
    return dict(
        seed=seed,
        lock=lock,
        source_arm="selected",
        split=group,
        horizon=48 if budget >= 48 else 32,
        chosen_keys=candidate["chosen_keys"],
        alternate_keys=candidate["alternate_keys"],
        public=dict(
            board=(position.features.board @ COLS).tolist(),
            pieces=view.pieces,
            bank=view.b2b,
            combo=view.combo,
            pending=view.pending,
            packets=position.pending_packets or (),
            bag_remainders=position.bag_remainders,
        ),
        chosen_h24=h24,
        **{
            k: v
            for k, v in candidate.items()
            if k not in {"chosen_keys", "alternate_keys"}
        },
        ranking=sha256(f"qtris-paid-room-v1/{seed}/{lock}".encode()).hexdigest(),
        intervention="spend",
    )


def run(source, meta, risks, groups):
    from chain_audit import shapes_and_kicks

    sys.meta_path.insert(0, BlockTensorFlow())
    controller, _ = public_helpers()
    rules = shapes_and_kicks()
    index = {
        (r["seed"], r["lock"]): i
        for i, r in enumerate(meta["rows"])
        if r["arm"] == "selected"
    }
    cohorts = {}
    counts = Counter()
    sites = []
    for game in source["selected"]:
        seed = game["seed"]
        for lock, event, pos, slot, _ in replay_positions(game, controller, rules):
            budget = source["cap"] - lock + 1
            if not eligible(pos, event, budget):
                continue
            h24 = float(risks[index[seed, lock]])
            if h24 < 0.40:
                continue
            counts["high_h24_payable_no_queue"] += 1
            safe, candidate = geometry_candidate(pos, slot)
            counts["safe_spend"] += int(safe)
            if candidate is None:
                continue
            counts["two_rows_below_all_keeps"] += 1
            group = next(k for k, v in groups.items() if seed in v)
            row = snapshot(seed, lock, pos, group, budget, candidate, h24)
            sites.append(row)
            if seed not in cohorts or cohorts[seed]["ranking"] > row["ranking"]:
                cohorts[seed] = row
    return dict(
        counts=counts, split=groups, tails=8, roots=list(cohorts.values()), sites=sites
    )


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("source", "sample", "curves", "split", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    meta, risks = load_scores(args.sample, args.curves)
    source = json.loads(args.source.read_bytes())
    assert sha256(args.source.read_bytes()).hexdigest() == meta["source_sha256"]
    split = json.loads(args.split.read_bytes())
    assert split["source_sha256"] == meta["source_sha256"]
    report = run(source, meta, risks, split["split"])
    report.update(
        source_sha256=meta["source_sha256"],
        sample_sha256=meta["tensor_sha256"],
        curves_sha256=sha256(args.curves.read_bytes()).hexdigest(),
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
