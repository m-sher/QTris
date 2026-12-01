"""Measure held-out board-only prospects from verified public PC6 traces."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gzip
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PATTERNS = HERE / "pc_patterns"
ROOT = HERE.parents[2]
REPLAYS = ROOT / "src/qtris/demo/best_replays"
PLACEMENT_BITS = 1 << np.arange(10)
SOURCES = (
    ("public_pc_keyplay01.json", "pc_bridge", "wasm"),
    ("public_pc_keyplay_fresh01.json", "pc_bridge", "wasm"),
    ("public_pc_keyplay_reserve01.json", "pc_bridge", "wasm_reserve"),
    ("public_pc_keyplay_reserve_fresh01.json", "pc_bridge", "wasm_reserve"),
    ("published_family_sold_public01.json", "baseline", "native"),
    ("published_family_sold_public02.json", "baseline", "native"),
    ("native_surplus_six_w0_01.json", "pc_bridge", "native"),
    ("native_surplus_six_w2_01.json", "pc_bridge", "native_surplus"),
)
BASIC = ("stock", "height", "skyline", "roughness", "column_holes")
GEOMETRY = BASIC + (
    "occupied_rows",
    "hole_cover_depth",
    "columns_with_holes",
    "tallest_gap",
    "flat_adjacencies",
    "interior_valleys",
    "valley_depth",
    "widest_height_step",
    "row_transitions",
    "column_transitions",
    "roof_overhangs",
    "occupied_row_density",
    "rows_7",
    "rows_8",
    "rows_9",
    "bottom_two_deficits",
    "is_empty",
)
PUBLIC = GEOMETRY + ("combo_next", "hold_t", "active_t", "visible_t_count", "near_t")


@dataclass(frozen=True)
class Trace:
    source: str
    policy: str
    seed: int
    board: np.ndarray
    pieces: np.ndarray
    effects: np.ndarray
    committed: np.ndarray
    consumed: np.ndarray


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def bits_to_board(rows):
    return (np.asarray(rows, dtype=np.uint16)[..., None] & PLACEMENT_BITS) != 0


def load_games():
    records, sources = [], {}
    for filename, arm, policy in SOURCES:
        path = PATTERNS / filename
        source = json.loads(path.read_bytes())
        if not source["options"]["verify"] or source["options"]["sold_bag"] != "public":
            raise ValueError(
                f"Expected key-verified and public seven-bag support: {path}"
            )
        sources[filename] = digest(path)
        for game in source["arms"][arm]["games"]:
            steps = game["trajectory"]
            if (
                len(steps) != game["locks"]
                or game["locks"] != source["options"]["steps"]
            ):
                raise ValueError("Expected a complete fixed-horizon source trajectory")
            board = bits_to_board([s["board"] for s in steps])
            pieces = np.asarray([s["pieces_after"] for s in steps], dtype=np.int8)
            effects = np.asarray([s["effect"] for s in steps], dtype=np.int32)
            consumed = np.cumsum([s["draw_advance"] for s in steps], dtype=np.int32)
            if [s["pieces_before"] for s in steps[1:]] != pieces[:-1].tolist():
                raise ValueError("Broken preview continuity in source trace")
            stock = board.sum(axis=(1, 2))
            if not np.array_equal(np.diff(np.r_[0, stock]), 4 - 10 * effects[:, 2]):
                raise ValueError("Source board does not conserve occupancy")
            if (
                np.any(effects[:, 4])
                or int(effects[:, 3].sum()) != game["counts"]["attack"]
            ):
                raise ValueError(
                    "Expected full preserving source runs and exact score tuples"
                )
            if np.any(np.diff(np.r_[-1, effects[:, 0]]) < 0):
                raise ValueError("Source game broke its bank")
            committed = np.asarray(
                [s["reason"] in {"retro_book", "pc6", "family"} for s in steps]
            )
            records.append(
                Trace(
                    filename,
                    policy,
                    game["seed"],
                    board,
                    pieces,
                    effects,
                    committed,
                    consumed,
                )
            )
    return records, sources


def features(board, pieces, combo):
    stock = board.sum(axis=(1, 2))
    occupied_rows = board.any(axis=2).sum(axis=1)
    h = np.where(board.any(axis=1), board.shape[1] - board.argmax(axis=1), 0)
    steps = np.abs(np.diff(h, axis=1))
    hole_cells = np.maximum.accumulate(board, axis=1) & ~board
    deficits = 10 - board.sum(axis=2)
    valleys = np.maximum(np.minimum(h[:, :-2], h[:, 2:]) - h[:, 1:-1], 0)
    weights = np.arange(board.shape[1], 0, -1)[None, :, None]
    above = np.maximum(h[:, None, :] - weights + 1, 0)
    left_right_both = np.pad(
        board[:, :, :-2] & board[:, :, 2:], ((0, 0), (0, 0), (1, 1))
    )
    roof = np.pad(board[:, :-1], ((0, 0), (1, 0), (0, 0)))
    v = np.column_stack(
        (
            stock,
            h.max(axis=1),
            h.sum(axis=1),
            steps.sum(axis=1),
            hole_cells.sum(axis=(1, 2)),
            occupied_rows,
            (above * hole_cells).sum(axis=(1, 2)),
            hole_cells.any(axis=1).sum(axis=1),
            (h.max(axis=1) - h.min(axis=1)),
            (steps == 0).sum(axis=1),
            (valleys > 0).sum(axis=1),
            valleys.sum(axis=1),
            steps.max(axis=1),
            (board[:, :, 1:] != board[:, :, :-1]).sum(axis=(1, 2)),
            (board[:, 1:] != board[:, :-1]).sum(axis=(1, 2)),
            (~board & roof & left_right_both).sum(axis=(1, 2)),
            stock / np.maximum(1, occupied_rows),
            (deficits == 3).sum(axis=1),
            (deficits == 2).sum(axis=1),
            (deficits == 1).sum(axis=1),
            deficits[:, -2:].sum(axis=1),
            stock == 0,
            np.minimum(combo + 1, 5),
            pieces[:, 1] == 6,
            pieces[:, 0] == 6,
            (pieces == 6).sum(axis=1),
            (pieces[:, (0, 1, 2, 3)] == 6).any(axis=1),
        )
    ).astype(np.float64)
    if v.shape[1] != len(PUBLIC):
        raise ValueError("Board feature layout changed")
    return v


def rows_for(trace, horizon):
    bank, combo, lines, attack, _ = trace.effects.T
    start = np.flatnonzero(bank[:-horizon] >= 4)
    end = start + horizon
    cumulative = (attack - 2 * lines).cumsum()
    target = cumulative[end] - cumulative[start] + bank[end] - bank[start]
    return (
        start,
        features(trace.board[start], trace.pieces[start], combo[start]),
        target,
    )


def registry(traces, horizon):
    x, y, seeds, policy, committed, pairs, roots = (
        [],
        [],
        [],
        [],
        [],
        [],
        defaultdict(list),
    )
    offset = 0
    for trace in traces:
        start, attributes, outcome = rows_for(trace, horizon)
        for local, i in enumerate(start):
            if i == 0:
                continue
            before = trace.effects[i - 1]
            pre = (
                trace.seed,
                int(i),
                int(trace.consumed[i - 1]),
                trace.board[i - 1].tobytes(),
                trace.pieces[i - 1].tobytes(),
                tuple(before[:2]),
                tuple(trace.effects[i]),
                int(trace.consumed[i]),
            )
            post = trace.board[i].tobytes(), trace.pieces[i].tobytes()
            roots[pre].append((offset + local, post, trace.source))
        offset += len(start)
        x.append(attributes)
        y.append(outcome)
        seeds.append(np.full(len(outcome), trace.seed, np.int64))
        policy.extend([trace.policy] * len(outcome))
        committed.append(trace.committed[start])
    for entries in roots.values():
        distinct = {post: (i, source) for i, post, source in entries}
        pairs.extend((i, j) for (i, _), (j, _) in combinations(distinct.values(), 2))
    return (
        np.concatenate(x),
        np.concatenate(y),
        np.concatenate(seeds),
        np.asarray(policy),
        np.concatenate(committed),
        np.asarray(pairs, np.intp).reshape(-1, 2),
    )


def rank(v):
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def correlation(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def metrics(y, p):
    if not len(y):
        return None
    error = y - p
    lo, hi = np.quantile(p, (0.25, 0.75))
    return dict(
        windows=len(y),
        rmse=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(np.abs(error))),
        spearman=correlation(rank(y), rank(p)),
        pearson=correlation(y, p),
        mean_target=float(y.mean()),
        mean_prediction=float(p.mean()),
        top_vs_bottom_quartile_return=float(y[p >= hi].mean() - y[p <= lo].mean()),
    )


def fit(x, y, seed, regularization):
    _, inverse, copies = np.unique(seed, return_inverse=True, return_counts=True)
    weight = 1 / copies[inverse]
    weight /= weight.sum()
    center = weight @ x
    scale = np.sqrt(weight @ (x - center) ** 2)
    scale[scale == 0] = 1
    z = (x - center) / scale
    mean = float(weight @ y)
    covariance = z.T @ (z * weight[:, None])
    beta = np.linalg.solve(
        covariance + regularization * np.eye(x.shape[1]), z.T @ (weight * (y - mean))
    )
    precision = np.linalg.inv(covariance + np.eye(x.shape[1]) * 0.2)
    train_distance = ((z @ precision) * z).sum(axis=1)
    return (
        center,
        scale,
        beta,
        mean,
        precision,
        float(np.quantile(train_distance, 0.95)),
    )


def predict(x, parameters):
    center, scale, beta, mean, precision, cut = parameters
    z = (x - center) / scale
    distance = ((z @ precision) * z).sum(axis=1)
    return mean + z @ beta, distance > cut


def paired_metrics(y, p, pairs):
    a, b = pairs.T
    actual = y[a] - y[b]
    forecast = p[a] - p[b]
    live = actual != 0
    correct = np.sign(actual[live]) == np.sign(forecast[live])
    return dict(
        pairs=len(a),
        informative=int(live.sum()),
        direction_accuracy=float(correct.mean()) if len(correct) else None,
        tied_prediction=int(np.sum(forecast[live] == 0)),
    )


def attention_data():
    p = HERE / "sold_pc18_distill_ranks01.npz"
    m = json.loads(p.with_suffix(".json").read_bytes())
    if digest(p) != m["sha256"]:
        raise ValueError("Student occupancy artifact changed")
    with np.load(p, allow_pickle=False) as data:
        mask = np.asarray(
            [r["origin"] == "student" and r["bank"] >= 4 for r in m["roots"]]
        )
        board = data["board"][mask, :, :, 0] != 0
        stock = np.asarray(
            [r["occupied"] for r, keep in zip(m["roots"], mask, strict=True) if keep]
        )
        intact = board.sum(axis=(1, 2)) == stock
        sampled = features(
            board[intact], data["pieces"][mask][intact], data["state"][mask, 1][intact]
        )
    trace = None
    for path in REPLAYS.glob("*.json.gz"):
        with gzip.open(path, "rt") as fh:
            r = json.load(fh)
        if r["category"] != "attention" or r["seed"] != 1022328764:
            continue
        frames = r["frames"][1:]
        board = np.asarray(
            [[[char != "0" for char in row] for row in f["rows"]] for f in frames]
        )
        effects = np.asarray(
            [[f["bank"], f["combo"], f["lines"], f["last_attack"], 0] for f in frames]
        )
        if not np.array_equal(
            np.diff(np.r_[0, board.sum(axis=(1, 2))]), 4 - 10 * effects[:, 2]
        ):
            raise ValueError("Attention gallery board is truncated")
        trace = Trace(
            path.name,
            "attention",
            r["seed"],
            board,
            np.asarray([f["pieces"] for f in frames]),
            effects,
            np.zeros(len(frames), bool),
            np.zeros(len(frames), int),
        )
        break
    return sampled, trace, int((~intact).sum())


def compare(traces, horizon, sample, attention, folds, reg):
    x, y, groups, policy, committed, pairs = registry(traces, horizon)
    controls = {
        "baseline": BASIC,
        "baseline_and_public": BASIC + PUBLIC[len(GEOMETRY) :],
        "board": GEOMETRY,
        "board_and_public": PUBLIC,
    }
    scores = {}
    allowed = None
    wasm = np.char.startswith(policy, "wasm")
    native = ~wasm & ~np.isin(groups, np.unique(groups[wasm]))
    if attention is not None:
        _, xx, yy = rows_for(attention, horizon)
    for key, names in controls.items():
        columns = [PUBLIC.index(name) for name in names]
        data = x[:, columns]
        predictions = np.empty(len(y), np.float64)
        outside = np.zeros(len(y), bool)
        for held in folds:
            test = np.isin(groups, held)
            train = ~test
            model = fit(data[train], y[train], groups[train], reg)
            predictions[test], outside[test] = predict(data[test], model)
        model = fit(data, y, groups, reg)
        _, sampled_ood = predict(sample[:, columns], model)
        attention_stats = None
        if attention is not None:
            attention_value, attention_ood = predict(xx[:, columns], model)
            attention_stats = dict(
                **metrics(yy, attention_value), ood_fraction=float(attention_ood.mean())
            )
        scores[key] = dict(
            overall=metrics(y, predictions),
            per_policy={
                name: metrics(y[policy == name], predictions[policy == name])
                for name in sorted(set(policy))
            },
            nonempty=metrics(y[x[:, 0] > 0], predictions[x[:, 0] > 0]),
            outside_commit=metrics(y[~committed], predictions[~committed]),
            paired=paired_metrics(y, predictions, pairs),
            heldout_ood_fraction=float(outside.mean()),
            attention_samples_ood_fraction=float(sampled_ood.mean()),
            attention_replay=attention_stats,
            cross_engine={
                name: metrics(
                    y[test],
                    predict(data[test], fit(data[train], y[train], groups[train], reg))[
                        0
                    ],
                )
                for name, train, test in (
                    ("wasm_to_disjoint_native", wasm, native),
                    ("disjoint_native_to_wasm", native, wasm),
                )
            },
            model={
                "intercept": model[3] - float(np.sum(model[0] * model[2] / model[1])),
                "coefficients": dict(
                    zip(names, (model[2] / model[1]).tolist(), strict=True)
                ),
            },
        )
        sq = (y - predictions) ** 2
        if key == "baseline":
            allowed = sq
        improvements = {
            int(seed): float(
                np.sqrt(allowed[groups == seed].mean())
                - np.sqrt(sq[groups == seed].mean())
            )
            for seed in np.unique(groups)
        }
        scores[key]["seed_rmse_improvements"] = improvements
        by_seed = np.asarray(list(improvements.values()))
        sampled_gains = np.random.default_rng(52).choice(
            by_seed, size=(2000, len(by_seed))
        )
        scores[key]["mean_seed_rmse_delta_95pct_bootstrap"] = np.quantile(
            sampled_gains.mean(axis=1), (0.025, 0.975)
        ).tolist()
    return dict(
        models=scores,
        windows=len(y),
        by_policy=dict(Counter(policy.tolist())),
        starts_inside_commit=int(committed.sum()),
        target_validation="Generated attack plus net payable minus twice cleared rows on intact windows",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--regularization", type=float, default=0.025)
    args = parser.parse_args()
    if not 0 < args.regularization < np.inf:
        parser.error("Regularization must be positive and finite")
    traces, sources = load_games()
    groups = np.asarray(sorted({t.seed for t in traces}))
    folds = np.array_split(np.random.default_rng(6891).permutation(groups), 4)
    sample, attention, clipped = attention_data()
    report = dict(
        format="qtris-board-prospect-v1",
        trace_games=len(traces),
        seed_groups=len(groups),
        source_sha256=sources,
        folds=[f.tolist() for f in folds],
        regularization=args.regularization,
        active_attention_samples=len(sample),
        clipped_attention_samples=clipped,
        full_attention_trace=attention.source if attention is not None else None,
        horizons={
            h: compare(traces, h, sample, attention, folds, args.regularization)
            for h in (10, 20)
        },
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    for h, result in report["horizons"].items():
        print(h, {k: v["overall"]["rmse"] for k, v in result["models"].items()})


if __name__ == "__main__":
    main()
