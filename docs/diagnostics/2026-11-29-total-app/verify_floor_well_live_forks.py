"""Independently verify the matched floor-well interventions from reset keys."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

from floor_well_live_forks import CAP, D, P, digest, game, make_plan, read

sys.path.insert(0, str(P))
from chain_audit import payable, shapes_and_kicks
from full_leaf_live_verify import verify_keys
from known_book_keycheck import core


def prefix_fiscal_events(prefix):
    prior = -1
    breaks = 0
    for lock in prefix:
        after = lock["effect"][0]
        breaks += prior >= 0 > after
        prior = after
    return prior, breaks


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("plan", "results", "verification"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.verification.exists():
        p.error("Choose a fresh output")
    plan, raw = read(args.plan), read(args.results)
    assert plan == make_plan()
    rules, env = shapes_and_kicks(), core()
    out = dict(
        plan=digest(args.plan), trace=digest(args.results), verified_locks=0, rows=[]
    )
    conditions = Counter()
    for root, recorded in zip(plan["rows"], raw["rows"], strict=True):
        assert all(root[k] == recorded[k] for k in ("seed", "lock", "kind"))
        source = game(D / root["source"], root)
        prefix = source["trajectory"][: root["lock"] - 1]
        bank, prior_breaks = prefix_fiscal_events(prefix)
        assert bank == root["start_bank"] >= 4
        row = dict(seed=root["seed"], lock=root["lock"], kind=root["kind"], results={})
        for label in root["order"]:
            receipt = recorded["arms"][label]
            suffix = receipt["trajectory"]
            before = prefix[-1]["pieces_after"]
            assert suffix[0]["pieces_before"] == before
            keys = suffix[0]["keys"][: suffix[0]["keys"].index(10) + 1]
            assert keys == root["keys"][label]
            assert receipt["starting_bank"] == bank
            assert (
                len(suffix) == receipt["locks"] == receipt["keys_ready_within_deadline"]
            )
            assert len(prefix) + len(suffix) == receipt["absolute_lock"]
            assert len(suffix) == len(receipt["timings"]) and all(
                t <= 100 for t in receipt["timings"]
            )
            assert not receipt["censored"] and not receipt["misses"]
            actual = dict(
                **receipt,
                seed=source["seed"],
            )
            actual.update(
                trajectory=prefix + suffix,
                locks=len(prefix) + len(suffix),
                breaks=prior_breaks + receipt["breaks"],
                realized_attack=sum(e["effect"][3] for e in prefix)
                + receipt["realized_attack"],
            )
            assert verify_keys(actual, env, rules) == actual["locks"]
            out["verified_locks"] += actual["locks"]
            complete, died = actual["locks"] == CAP, bool(receipt["own_death"])
            assert died != complete and receipt["stop_reason"] == (
                "death" if died else "cap"
            )
            end = suffix[-1]["effect"][0]
            assert receipt["cashable_terminal_surge_potential"] == (
                0 if died else payable(end)
            )
            spent_first = suffix[0]["effect"][0] == -1
            assert spent_first == (root["kind"] == "spend" and label == "alternative")
            if spent_first:
                assert complete and receipt["breaks"] == 1 and payable(end) >= 4
            conditions[root["kind"], label, receipt["stop_reason"]] += 1
            row["results"][label] = dict(
                absolute_lock=actual["locks"],
                first_spend=spent_first,
                broke=receipt["breaks"],
                generated=receipt["realized_attack"],
                terminal_bank=end,
                payable=receipt["cashable_terminal_surge_potential"],
                max_ms=max(receipt["timings"]),
            )
        out["rows"].append(row)
    out["outcomes"] = {"/".join(k): n for k, n in conditions.items()}
    assert "tensorflow" not in sys.modules
    with args.verification.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(out["verified_locks"], out["outcomes"])


if __name__ == "__main__":
    main()
