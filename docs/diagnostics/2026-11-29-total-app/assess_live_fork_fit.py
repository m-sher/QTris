"""Audit class decisions and seed-held-out credit for both fitted projections."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from distill_preview import checkpoint_fingerprint, digest
from verify_attention_fallback_fit import variables


def changes(parent, candidate):
    base, new = variables(parent), variables(candidate)
    if base.keys() != new.keys():
        raise ValueError("Model variable inventory changed")
    altered = {}
    for k, (shape, before) in base.items():
        shape1, after = new[k]
        if shape != shape1:
            raise ValueError("Model variable shape changed")
        if before != after:
            x, y = (np.frombuffer(v, dtype="<f4") for v in (before, after))
            altered[k] = dict(
                count=int(np.count_nonzero(x != y)),
                max_abs=float(np.max(np.abs(x - y))),
            )
    if set(altered) != {"model/score_top/kernel"}:
        raise ValueError("Expected a single altered policy projection")
    if digest(Path(str(parent) + ".objective.json")) != digest(
        Path(str(candidate) + ".objective.json")
    ):
        raise ValueError("Checkpoint objectives differ")
    return altered


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("vote", type=Path)
    p.add_argument("weighted", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    inputs = json.loads(a.pairs.read_bytes())
    rows = inputs["pairs"]
    valid = set(inputs["validation_seeds"])
    means = np.array([np.mean(r["tenths"]) / 10 for r in rows])
    left = np.array([r["left"] for r in rows])
    right = np.array([r["right"] for r in rows])
    report = dict(labels_sha256=digest(a.pairs), models={})
    prior = None
    for role, d in (("vote", a.vote), ("weighted", a.weighted)):
        fit = json.loads((d / "paired_fit.json").read_bytes())
        assert fit["labels_sha256"] == digest(a.pairs) and fit["credit_weighted"] == (
            role == "weighted"
        )
        if (
            not fit["balanced_training_sources"]
            or fit["train_seeds"] != inputs["train_seeds"]
            or fit["validation_seeds"] != inputs["validation_seeds"]
            or fit["source_sha256"] != checkpoint_fingerprint(a.parent)
        ):
            raise ValueError(
                "Unmatched training groups, weighting or initial checkpoint"
            )
        delta = changes(a.parent, d / "ckpt-1")
        assert delta["model/score_top/kernel"]["max_abs"] == fit["max_kernel_change"]
        if prior is None:
            prior = fit["before"]
        else:
            m0, m1 = (np.asarray(x["margins"]) for x in (prior, fit["before"]))
            np.testing.assert_array_equal(m0 > 0, m1 > 0)
            report["initial_max_margin_difference"] = float(np.max(np.abs(m0 - m1)))
            np.testing.assert_array_equal(
                fit["before"]["top_classes"], prior["top_classes"]
            )
        before, after = (np.asarray(fit[t]["margins"]) > 0 for t in ("before", "after"))
        before_top, after_top = (
            np.asarray(fit[t]["top_classes"]) for t in ("before", "after")
        )
        origins = sorted({r["origin"] for r in rows})
        subsets = {}
        for origin in origins:
            for held in (False, True):
                idx = [
                    i
                    for i, r in enumerate(rows)
                    if r["origin"] == origin and (r["seed"] in valid) == held
                ]
                if not idx:
                    continue
                b = np.array(idx)
                by_seed = defaultdict(list)
                gains = (after[b].astype(int) - before[b].astype(int)) * means[b]
                for i, g in zip(idx, gains, strict=True):
                    by_seed[rows[i]["seed"]].append(g)
                subsets[(origin + ("/held" if held else "/fit"))] = dict(
                    rows=len(b),
                    pair_decisions_changed=int(np.count_nonzero(before[b] != after[b])),
                    prior_winners_changed=int(
                        np.count_nonzero(before_top[b] != after_top[b])
                    ),
                    pair_contains_prior_winner=int(
                        np.count_nonzero(
                            (after_top[b] == left[b]) | (after_top[b] == right[b])
                        )
                    ),
                    credits_vs_parent_per_root=float(np.mean(gains)),
                    credits_vs_parent_per_seed=float(
                        np.mean([np.mean(g) for g in by_seed.values()])
                    ),
                    per_seed={str(s): float(np.mean(g)) for s, g in by_seed.items()},
                )
        report["models"][role] = dict(
            tensor_change=delta,
            fit_sha256=digest(d / "paired_fit.json"),
            subsets=subsets,
        )
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
