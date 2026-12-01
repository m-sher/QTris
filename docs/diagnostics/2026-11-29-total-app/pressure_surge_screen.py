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
            view = pos.observation
            if (
                event["decision_reason"] not in NEURAL
                or view.b2b < 4
                or view.pending
                or source["cap"] - lock + 1 < 32
            ):
                continue
            h24 = float(risks[index[seed, lock]])
            if h24 < 0.40:
                continue
            counts["high_h24_payable_no_queue"] += 1
            chosen = pos.candidates[slot]
            assert (
                chosen.is_keep
                and not chosen.possibly_dies
                and pos.coverage_complete
                and pos.features.known.all()
            )
            height, holes = geometry(chosen.pre_push_board)
            keeps = [
                geometry(c.pre_push_board)[0]
                for c in pos.candidates
                if c.is_keep and not c.possibly_dies
            ]
            options = [
                (geometry(c.pre_push_board), c)
                for c in pos.candidates
                if c.breaks and not c.possibly_dies
            ]
            if not options:
                continue
            counts["safe_spend"] += 1
            candidates = [
                (shape, c)
                for shape, c in options
                if shape[0] <= min(keeps) - 2 and shape[1] <= holes
            ]
            if not candidates:
                continue
            counts["two_rows_below_all_keeps"] += 1
            (new_height, new_holes), alt = min(
                candidates, key=lambda x: (*x[0], len(x[1].keys), x[1].keys)
            )
            assert alt.attack_bounds[0] >= view.b2b and max(alt.b2b_bounds) == -1
            tag = sha256(f"qtris-paid-room-v1/{seed}/{lock}".encode()).hexdigest()
            row = dict(
                seed=seed,
                lock=lock,
                source_arm="selected",
                split=next(k for k, v in groups.items() if seed in v),
                horizon=(48 if source["cap"] - lock + 1 >= 48 else 32),
                chosen_keys=packed(chosen.keys),
                alternate_keys=packed(alt.keys),
                public=dict(
                    board=(pos.features.board @ COLS).tolist(),
                    pieces=view.pieces,
                    bank=view.b2b,
                    combo=view.combo,
                    pending=view.pending,
                    packets=pos.pending_packets or (),
                    bag_remainders=pos.bag_remainders,
                ),
                chosen_h24=h24,
                chosen_height=height,
                chosen_holes=holes,
                min_keep_height=min(keeps),
                alternate_height=new_height,
                alternate_holes=new_holes,
                bank=view.b2b,
                attack=alt.attack_bounds[0],
                ranking=tag,
                intervention="spend",
            )
            sites.append(row)
            if seed not in cohorts or cohorts[seed]["ranking"] > tag:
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
