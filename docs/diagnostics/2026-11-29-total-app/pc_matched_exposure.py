"""Compare perfect clears over the same number of placed pieces on each seed."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from pc_attack_share import ledger, shapes_and_kicks


def count(events):
    result = Counter(locks=len(events), pcs=0, attack_on_pcs=0, attack=0)
    for row in events:
        lines, attack = row["effect"][2:4]
        result["attack"] += attack
        if lines and not any(row["board"]):
            result["pcs"] += 1
            result["attack_on_pcs"] += attack
    return result


def split(game, rise, end):
    turns = game["trajectory"][:end]
    return {
        "through_first_pressure_rise": count(turns[:rise]),
        "after_first_pressure_rise": count(turns[rise:]),
        "all_played": count(turns),
    }


def compare(zero, pressure):
    if (
        zero.get("pressure")
        or pressure["pressure"]["law"] != "chance-0.15-uniform1to4-v1"
    ):
        raise ValueError("Expected zero garbage and the uniform 15% packet law")
    if zero["cap"] != pressure["cap"] or set(zero["seeds"]) != set(pressure["seeds"]):
        raise ValueError("The panels need matched seeds and horizons")
    zeros = {g["seed"]: g for g in zero["episodes"]}
    rules = shapes_and_kicks()
    totals, seeds = {}, {}
    for game in pressure["episodes"]:
        reference = zeros[game["seed"]]
        trace = game["trajectory"]
        if reference["locks"] < len(trace):
            raise ValueError("Zero-garbage trace ended before its pressure match")
        for item in (reference, game):
            verified = ledger(item, rules)
            raw = count(item["trajectory"])
            if (raw["pcs"], raw["attack_on_pcs"]) != (
                verified.get("pcs", 0),
                verified.get("on_pc", 0),
            ):
                raise ValueError("Scored key replay disagrees with the PC counts")
        rise = next(
            (i for i, r in enumerate(trace, 1) if r["pressure"]["pushed"]), None
        )
        cut = rise if rise is not None else len(trace)
        stages = {
            "pressure": split(game, cut, len(trace)),
            "matched_zero": split(reference, cut, len(trace)),
        }
        for law, counts in stages.items():
            for stage, values in counts.items():
                totals.setdefault(law, {}).setdefault(stage, Counter()).update(values)
        seeds[game["seed"]] = dict(first_pressure_rise=rise, stages=stages)
    return dict(totals=totals, seeds=seeds)


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("zero", "pressure", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    raw = [p.read_bytes() for p in (args.zero, args.pressure)]
    result = compare(*(json.loads(data) for data in raw))
    result["sources"] = {
        path.name: sha256(data).hexdigest()
        for path, data in zip((args.zero, args.pressure), raw, strict=True)
    }
    with args.output.open("x") as target:
        json.dump(result, target, indent=2)
        target.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
