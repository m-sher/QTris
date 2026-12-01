"""Compare physical decisions across independent timed runs of the selected controller."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np

from pc_patterns.chain_audit import payable

D = Path(__file__).parent
CONTROLS = (
    ("paired_search_discount16", "gamma_097"),
    ("paired_search_fpu16", "fpu_04"),
    ("paired_search_puct16", "puct_15"),
)
HORIZON = 32


def load():
    panels = {}
    refs = {}
    baseline = {}
    for panel in ("dev08", "rep08"):
        name = f"public_finish_retile_closed2649_{panel}.json"
        raw = (D / name).read_bytes()
        d = json.loads(raw)
        refs[name] = sha256(raw).hexdigest()
        baseline.update({g["seed"]: g for g in d["episodes"]})
    panels["original"] = baseline
    reports = {}
    for name, arm in CONTROLS:
        raw = (D / (name + ".json")).read_bytes()
        d = json.loads(raw)
        checksum = sha256(raw).hexdigest()
        check = json.loads((D / (name + "_verified.json")).read_bytes())
        assert d["inputs"] == refs and check["source_sha256"] == checksum
        assert d["cap"] == 192 and set(d["seeds"]) == set(baseline)
        assert (
            d["checkpoint_sha256"]
            == json.loads((D / next(iter(refs))).read_bytes())["checkpoint_sha256"]
        )
        panels[arm] = {g["seed"]: g for g in d[arm]}
        reports[name] = checksum
    return panels, {**refs, **reports}


def action(event):
    return tuple(event["board"]), event["pieces_after"][1], tuple(event["effect"])


def observe(game, i):
    t = game["trajectory"]
    e = t[i]
    b, c = t[i - 1]["effect"][:2]
    return tuple(t[i - 1]["board"]), b, c, tuple(e["pieces_before"])


def outcome(game, i):
    t = game["trajectory"]
    end = min(len(t), i + HORIZON)
    part = t[i:end]
    b = t[i - 1]["effect"][0]
    after = part[-1]
    terminal = bool(after["effect"][4])
    if len(part) < HORIZON and not terminal:
        return None
    bank = 0 if terminal else payable(after["effect"][0])
    stock = sum(v.bit_count() for v in after["board"])
    return dict(
        locks=len(part),
        died=terminal,
        credit=sum(e["effect"][3] for e in part) + bank - payable(b),
        stock=stock,
        pc=sum(not any(e["board"]) for e in part),
    )


def rejoin(first, second, i):
    traces = first["trajectory"], second["trajectory"]
    earned = [0, 0]
    for j in range(i, min(map(len, traces))):
        a, b = (t[j] for t in traces)
        for h, e in enumerate((a, b)):
            earned[h] += e["effect"][3]
        if (
            a["board"] != b["board"]
            or a["pieces_after"] != b["pieces_after"]
            or a["effect"][1] != b["effect"][1]
            or a["effect"][4]
            or b["effect"][4]
        ):
            continue
        banks = [e["effect"][0] for e in (a, b)]
        if min(banks) < 4:
            continue
        return dict(locks=j - i + 1, realized=earned, bank=banks)
    return None


def public_history(game, i):
    traces = game["trajectory"]
    events = []
    for j in range(max(0, i - 23), i + 1):
        current = traces[j]["pieces_before"]
        if not j:
            events.append((-1, -1, (current[0], *current[2:])))
        else:
            previous = traces[j - 1]
            consumption = 1 + int(
                previous["keys"][0] == 1 and not previous["pieces_before"][1]
            )
            events.append((*previous["effect"][:2], tuple(current[-consumption:])))
    return events


def seed_intervals(pairs):
    by_root = defaultdict(list)
    by_seed = defaultdict(list)
    for row in pairs:
        effect = (row["delta_credit"], row["delta_adjusted"] / 10)
        by_root[row["seed"], row["lock"]].append(effect)
        by_seed[row["seed"]].append(effect)
    roots_in_seed = defaultdict(list)
    for (seed, _), effects in by_root.items():
        roots_in_seed[seed].append(np.mean(effects, axis=0))
    seeds = sorted(by_seed)
    draws = np.random.default_rng(276401).integers(
        0, len(seeds), size=(50_000, len(seeds))
    )

    def scores(components):
        samples = [np.asarray(components[seed]) for seed in seeds]
        numerators = np.stack([np.sum(values, axis=0) for values in samples])
        weights = np.asarray([len(values) for values in samples])
        means = np.sum(numerators[draws], axis=1) / weights[draws].sum(1)[:, None]
        return dict(
            mean=(numerators.sum(0) / weights.sum()).tolist(),
            interval_95=np.quantile(means, (0.025, 0.975), axis=0).T.tolist(),
        )

    equal_seed = {seed: [np.mean(roots_in_seed[seed], axis=0)] for seed in seeds}
    return dict(
        pairs=len(pairs),
        roots=len(by_root),
        seeds=len(by_seed),
        pair_weighted=scores(by_seed),
        root_weighted=scores(roots_in_seed),
        seed_weighted=scores(equal_seed),
        per_seed={
            seed: dict(
                pairs=len(by_seed[seed]),
                roots=len(roots_in_seed[seed]),
                mean=equal_seed[seed][0].tolist(),
            )
            for seed in seeds
        },
    )


def describe(records, pairs, panels):
    history = Counter()
    for row in pairs:
        i = row["lock"] - 1
        first, second = (panels[row[k]][row["seed"]] for k in ("low", "high"))
        if observe(first, i) != observe(second, i):
            raise ValueError("A compared pair does not share a public root")
        matched = [
            action(a) == action(b) and a["pieces_after"] == b["pieces_after"]
            for a, b in zip(
                first["trajectory"][:i], second["trajectory"][:i], strict=True
            )
        ]
        history["matching_full_physical_prefix"] += all(matched)
        history["matching_recent24_physical_prefix"] += all(matched[-24:])
        history["matching_history_features"] += public_history(
            first, i
        ) == public_history(second, i)

    rejoins = [row["rejoin"] for row in pairs if row["rejoin"] is not None]
    values = [row["delta_credit"] for row in pairs]
    equal_sims = sum(
        a["sims"] == b["sims"]
        for row in records
        for x, y in combinations(row["groups"], 2)
        for a in x
        for b in y
    )
    return dict(
        unequal_work=seed_intervals(pairs),
        equal_work_different_action=equal_sims,
        matching_history=history,
        higher_credit=sum(v > 0 for v in values),
        equal_credit=sum(v == 0 for v in values),
        lower_credit=sum(v < 0 for v in values),
        paired_death_difference=sum(row["death"] for row in pairs),
        rejoins=dict(
            any=len(rejoins),
            within_horizon=sum(r["locks"] <= HORIZON for r in rejoins),
            median_locks=median(r["locks"] for r in rejoins),
        ),
        repeated_both=[
            row
            for row in records
            if len(row["groups"]) == 2 and all(len(g) > 1 for g in row["groups"])
        ],
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--statistics", type=Path)
    args = p.parse_args()
    panels, sources = load()
    records = []
    role_counts = defaultdict(int)
    for seed in panels["original"]:
        for i in range(1, 192 - HORIZON + 1):
            by_obs = defaultdict(list)
            for role, games in panels.items():
                g = games[seed]
                if i >= g["locks"]:
                    continue
                obs = observe(g, i)
                e = g["trajectory"][i]
                work = g["completed_simulations_by_decision"][i]
                if (
                    e["decision_reason"] != "anytime_mcts"
                    or work == 0
                    or not any(obs[0])
                    or obs[1] < 4
                    or not obs[3][1]
                ):
                    continue
                out = outcome(g, i)
                if out is not None:
                    by_obs[obs].append((role, g, work, out))
            for group in by_obs.values():
                if len(group) < 2:
                    continue
                role_counts[len(group)] += 1
                arms = defaultdict(list)
                for role, g, work, out in group:
                    ev = g["trajectory"][i]
                    cls = action(ev)
                    arms[cls].append(dict(role=role, sims=work, keys=ev["keys"], **out))
                if len(arms) == 1 and len(group) < 3:
                    continue
                records.append(dict(seed=seed, lock=i + 1, groups=list(arms.values())))
    pairs = []
    for r in records:
        for a, b in combinations(r["groups"], 2):
            for ea in a:
                for eb in b:
                    if ea["sims"] == eb["sims"]:
                        continue
                    lo, hi = sorted([ea, eb], key=lambda t: t["sims"])
                    pairs.append(
                        dict(
                            seed=r["seed"],
                            lock=r["lock"],
                            low=lo["role"],
                            high=hi["role"],
                            delta_sims=hi["sims"] - lo["sims"],
                            delta_credit=hi["credit"] - lo["credit"],
                            delta_adjusted=(hi["credit"] - lo["credit"]) * 10
                            + 3 * (hi["stock"] - lo["stock"]),
                            death=int(hi["died"]) - int(lo["died"]),
                            rejoin=rejoin(
                                panels[lo["role"]][r["seed"]],
                                panels[hi["role"]][r["seed"]],
                                r["lock"] - 1,
                            ),
                        )
                    )
    summary = dict(
        eligible_state_multiplicity=role_counts,
        discordant=sum(len(r["groups"]) > 1 for r in records),
        discordant_seeds=len({r["seed"] for r in records if len(r["groups"]) > 1}),
        repeated_both_decisions=sum(
            len(r["groups"]) == 2 and all(len(a) > 1 for a in r["groups"])
            for r in records
        ),
        unequal_budget_pairs=len(pairs),
    )
    output = (
        json.dumps(
            dict(
                sources=sources,
                horizon=HORIZON,
                summary=summary,
                roots=records,
                pairs=pairs,
            ),
            separators=(",", ":"),
        )
        + "\n"
    )
    args.output.write_text(output)
    if args.statistics:
        result = describe(records, pairs, panels)
        result["source_sha256"] = sha256(output.encode()).hexdigest()
        args.statistics.write_text(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
