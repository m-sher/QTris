"""Replay the public finish and full-tape witnesses from their original reset seeds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import payable, shapes_and_kicks
from visible_survival_audit import core, real_replay


def verify(g, i, keys, t_index, expect, rules, env):
    events = real_replay(g, i, keys, rules, env)
    assert [e["effect"][2] for e in events] == [
        2 if j in (t_index, len(keys) - 1) else 0 for j in range(len(keys))
    ]
    assert not any(events[-1]["board"]) and any(events[t_index]["board"])
    assert not any(e["break_bank"] or e["effect"][4] for e in events)
    previous = g["trajectory"][i - 1]["effect"]
    attack = sum(e["effect"][3] for e in events)
    bank, combo = events[-1]["effect"][:2]
    assert (attack, bank, combo, events[-1]["hold"]) == expect and bank == previous[
        0
    ] + 2
    return attack + payable(bank) - payable(previous[0])


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("tapes", "finish", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    directory = Path(__file__).resolve().parent.parent
    rules, env = shapes_and_kicks(), core()
    t = json.loads(args.tapes.read_bytes())
    f = json.loads(args.finish.read_bytes())
    assert t["atlas_sha256"] == f["atlas_sha256"]
    result = dict(
        tape_sha256=sha256(args.tapes.read_bytes()).hexdigest(),
        finish_sha256=sha256(args.finish.read_bytes()).hexdigest(),
        sources={},
    )
    for name, panel in f["sources"].items():
        raw = (directory / name).read_bytes()
        assert sha256(raw).hexdigest() == panel["sha256"]
        src = json.loads(raw)
        info = result["sources"][name] = {}
        for arm, games in panel["arms"].items():
            stats = Counter()
            endpoints = defaultdict(list)
            for record, g in zip(games, src[arm], strict=True):
                assert record["seed"] == g["seed"]
                for r in record["offers"]:
                    a = r["factual"]
                    bank = r["origin_bank"]
                    candidates = []
                    for path in r["paths"]:
                        keys = path["keys"]
                        credit = verify(
                            g,
                            r["lock"] - 1,
                            keys,
                            len(keys) - 2 - path["after_t_builds"],
                            (
                                path["generated"],
                                path["bank"],
                                path["combo"],
                                path["hold"],
                            ),
                            rules,
                            env,
                        )
                        stats.update(
                            public_witnesses=1,
                            public_keys=len(keys),
                            public_prefix_keys=r["lock"] - 1,
                        )
                        if (
                            not a["cells"]
                            and path["hold"] == a["hold"]
                            and path["bank"] >= a["bank"]
                            and path["combo"] >= a["combo"]
                            and path["generated"] >= a["generated"]
                        ):
                            candidates.append(
                                credit
                                - (a["generated"] + payable(a["bank"]) - payable(bank))
                            )
                    if candidates and max(candidates) > 0:
                        endpoints[g["seed"], r["lock"] + r["n"] - 1].append(
                            max(candidates)
                        )
                    stats.update(
                        offers=1,
                        ordinary=r["reason"].startswith("anytime_"),
                        factual_nonempty=bool(a["cells"]),
                    )
            stats["positive_matching_endpoints"] = len(endpoints)
            stats["local_credits_ending_once"] = sum(max(v) for v in endpoints.values())
            if panel["sha256"] == t["source_sha256"]:
                for rec, g in zip(t["arms"][arm], src[arm], strict=True):
                    assert g["seed"] == rec["seed"]
                    for r in rec["entries"]:
                        stats["empty_starts"] += 1
                        stats["any_hindsight_route"] += bool(r["options"])
                        for position, w in r["options"].items():
                            i = r["lock"] - 1
                            bank = g["trajectory"][i - 1]["effect"][0]
                            j = int(position) - 1
                            assert (
                                verify(
                                    g,
                                    i,
                                    w["keys"],
                                    j,
                                    (11, bank + 2, int(j == 8), w["end_hold"]),
                                    rules,
                                    env,
                                )
                                == 13
                            )
                            stats.update(
                                tape_witnesses=1, tape_keys=10, tape_prefix_keys=i
                            )
            info[arm] = stats
        print(name, info, flush=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
