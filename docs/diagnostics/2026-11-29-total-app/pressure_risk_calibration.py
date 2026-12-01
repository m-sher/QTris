"""Measure the frozen deployed head against executed pressure-action outcomes."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


CHECKPOINT = Path("checkpoints/survival_sold_pc18_distill_01")
HORIZONS = (6, 12, 24)
FIELDS = ("boards", "pieces", "counters", "placements", "legal")
RISK_BINS = (0, 0.01, 0.03, 0.05, 0.10, 0.20, 0.40, 0.70, 1.01)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def ledger(sample):
    meta = json.loads(sample.with_suffix(".json").read_bytes())
    if (
        fingerprint(sample) != meta["tensor_sha256"]
        or tuple(meta["horizons"]) != HORIZONS
    ):
        raise ValueError(
            "The pressure tensors or horizon labels differ from the frozen sample"
        )
    return meta


def head_batches(arrays, hashes):
    import tensorflow as tf

    from qtris.demo.loading import load_placement_checkpoint
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.training.attack_risk import resolve_checkpoint

    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("The authorized selected-head pass requires the GPU")
    prefix = resolve_checkpoint(CHECKPOINT)
    if checkpoint_hashes(prefix) != hashes:
        raise ValueError("The loaded head differs from the selected source checkpoint")
    batch = 32
    count = len(arrays[0])
    device = "/GPU:0"
    with tf.device(device):
        net, _, _ = load_placement_checkpoint(CHECKPOINT)
        for i in range(0, count, batch):
            n = min(count - i, batch)
            inputs = tuple(
                tf.convert_to_tensor(
                    np.pad(
                        array[i : i + n], [(0, batch - n)] + [(0, 0)] * (array.ndim - 1)
                    )
                )
                for array in arrays
            )
            _, _, curves = net.policy_attack_risk(inputs)
            device = curves.device
            if not device.endswith("/device:GPU:0"):
                raise RuntimeError("The risk head returned from an unexpected device")
            yield i, curves.numpy()[:n], device


def score(sample, output):
    meta = ledger(sample)
    hashes = meta["checkpoint_hashes"]["selected"]
    with np.load(sample, allow_pickle=False) as archive:
        arrays = tuple(archive[name] for name in FIELDS)
    slots = np.array([row["slot"] for row in meta["rows"]])
    count = len(slots)
    if (
        any(len(array) != count for array in arrays)
        or not arrays[-1][np.arange(count), slots].all()
    ):
        raise ValueError("A frozen executed slot lies outside its legal candidate mask")
    chosen = []
    for i, curves, device in head_batches(arrays, hashes):
        n = len(curves)
        chosen.append(curves[np.arange(n), slots[i : i + n]])
    curves = np.concatenate(chosen)
    if (
        curves.shape != (count, 24)
        or not np.isfinite(curves).all()
        or (curves < 0).any()
        or (curves > 1).any()
        or (np.diff(curves, axis=1) < -1e-7).any()
    ):
        raise ValueError("Expected finite cumulative own-death probabilities")
    with output.open("xb") as dest:
        np.savez_compressed(
            dest,
            curves=curves,
            device=device,
            tensor_sha256=meta["tensor_sha256"],
            ledger_sha256=fingerprint(sample.with_suffix(".json")),
            selected_sha256=json.dumps(hashes, sort_keys=True),
        )


def auc(y, p):
    n = int(y.sum())
    m = len(y) - n
    if n == 0 or m == 0:
        return None
    positive, negative = p[y], np.sort(p[~y])
    lower = np.searchsorted(negative, positive, side="left")
    upper = np.searchsorted(negative, positive, side="right")
    return float((lower + upper).sum() / (2 * n * m))


def metrics(y, p):
    return dict(
        observed=len(y),
        events=int(y.sum()),
        observed_rate=float(y.mean()) if len(y) else None,
        forecast=float(p.mean()) if len(y) else None,
        brier=float(np.mean((p - y) ** 2)) if len(y) else None,
    )


def performance(rows, selected, observed, labels, curve):
    height = np.array([row["height"] for row in rows])
    pending = np.array([row["pending"] for row in rows])
    seeds = np.array([row["seed"] for row in rows])
    result = {}
    for i, h in enumerate(HORIZONS):
        p = curve[:, h - 1]
        y = labels[:, i]
        known = selected & observed[:, i]

        def stats(mask):
            use = known & mask
            return metrics(y[use], p[use])

        seed_rows = {
            int(seed): stats(seeds == seed) for seed in np.unique(seeds[known])
        }
        gaps = np.array(
            [r["forecast"] - r["observed_rate"] for r in seed_rows.values()]
        )
        interval = None
        if len(gaps):
            samples = np.random.default_rng(120624).choice(gaps, (16384, len(gaps)))
            interval = np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()
        result[f"h{h}"] = dict(
            **metrics(y[known], p[known]),
            censored=int((selected & ~observed[:, i]).sum()),
            seed_gap=float(gaps.mean()) if len(gaps) else None,
            seed_interval95=interval,
            by_seed=seed_rows,
            auc={
                "head": auc(y[known], p[known]),
                "height": auc(y[known], height[known]),
                "pending": auc(y[known], pending[known]),
            },
            risk_bins={
                f"{low:g}–{min(high, 1):g}": stats((p >= low) & (p < high))
                for low, high in zip(RISK_BINS[:-1], RISK_BINS[1:], strict=True)
            },
            height_pending={
                f"{lo}–{hi}/{start}–{end}": stats(
                    (height >= lo)
                    & (height <= hi)
                    & (pending >= start)
                    & (pending <= end)
                )
                for lo, hi in ((0, 11), (12, 17), (18, 23), (24, 40))
                for start, end in ((0, 0), (1, 4), (5, int(max(5, pending.max()))))
            },
        )
    return result


def terminal_reach(rows, curve):
    leads = np.array([row["locks_to_death"] or 0 for row in rows])
    neural = np.array([row["neural"] for row in rows])
    exact = np.array([row["certain_all"] for row in rows])
    summaries = {}
    for low, high in ((1, 1), (2, 3), (4, 6), (7, 12), (13, 24)):
        group = (leads >= low) & (leads <= high)
        probs = curve[group, 23]
        ordinary = curve[group & neural & ~exact, 23]
        summaries[f"{low}–{high}"] = dict(
            actions=len(probs),
            certainly_lost=int((group & exact).sum()),
            median_h24=float(np.median(probs)) if len(probs) else None,
            ordinary_actions=len(ordinary),
            ordinary_at_least_point1=int((ordinary >= 0.1).sum()),
            ordinary_median_h24=float(np.median(ordinary)) if len(ordinary) else None,
        )
    episodes = sorted(
        {(row["arm"], row["seed"]) for row in rows if row["locks_to_death"]}
    )
    warning = []
    for arm, seed in episodes:
        eligible = [
            lead
            for i, (row, lead) in enumerate(zip(rows, leads, strict=True))
            if row["arm"] == arm
            and row["seed"] == seed
            and neural[i]
            and not exact[i]
            and 1 <= lead <= 24
            and curve[i, 23] >= 0.1
        ]
        warning.append(
            dict(
                arm=arm,
                seed=seed,
                first_warning_lead=int(max(eligible)) if eligible else None,
            )
        )
    return dict(by_distance=summaries, episodes=warning)


def summarize(sample, predictions, output):
    meta = ledger(sample)
    rows = meta["rows"]
    with np.load(predictions, allow_pickle=False) as archive:
        p = archive["curves"]
        device = str(archive["device"])
        if (
            str(archive["tensor_sha256"]) != meta["tensor_sha256"]
            or str(archive["ledger_sha256"]) != fingerprint(sample.with_suffix(".json"))
            or json.loads(str(archive["selected_sha256"]))
            != meta["checkpoint_hashes"]["selected"]
            or p.shape != (len(rows), 24)
            or not device.endswith("/device:GPU:0")
        ):
            raise ValueError(
                "The prediction archive differs from the selected-head audit"
            )
    observed = np.array([row["observed"] for row in rows], dtype=bool)
    labels = np.array([row["death"] for row in rows], dtype=bool)
    neural = np.array([row["neural"] for row in rows], dtype=bool)
    arms = np.array([row["arm"] for row in rows])
    result = dict(
        source_sha256=meta["source_sha256"],
        tensor_sha256=meta["tensor_sha256"],
        ledger_sha256=fingerprint(sample.with_suffix(".json")),
        predictions_sha256=fingerprint(predictions),
        selected_sha256=meta["checkpoint_hashes"]["selected"],
        device=device,
        represented=len(rows),
        excluded=len(meta["missing"]),
        ordinary=performance(rows, neural, observed, labels, p),
        by_arm={
            arm: performance(rows, neural & (arms == arm), observed, labels, p)
            for arm in np.unique(arms)
        },
        off_network=performance(rows, ~neural, observed, labels, p),
        terminal=terminal_reach(rows, p),
    )
    with output.open("x") as dest:
        json.dump(result, dest, indent=2)
        dest.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for command, fields in (
        ("score", ("sample", "output")),
        ("summarize", ("sample", "predictions", "output")),
    ):
        sub = commands.add_parser(command)
        for name in fields:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a fresh output path")
    if args.mode == "score":
        score(args.sample, args.output)
    else:
        summarize(args.sample, args.predictions, args.output)


if __name__ == "__main__":
    main()
