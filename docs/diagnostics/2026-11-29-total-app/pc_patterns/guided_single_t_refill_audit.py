"""Check all occupied-hold refill contexts that support the guided covers."""

import argparse
from collections import Counter
from pathlib import Path

from combo_refill_play import joint_fill
from guided_single_t_miner import (
    ALL,
    REFILL,
    UNIT,
    ExitGuide,
    bag_inventory,
    digest,
    exits_from,
    indices,
    load_rollout,
    output,
    read,
    unpack,
)


def contexts(guide, destinations):
    """Keep each source exit, reserve, bag phase and destination word once."""
    for row in destinations:
        target, word = row["bits"], tuple(row["word"])
        starts = set()
        for source, inventory, ends in guide.support(target, word):
            ending = [unpack(index) for index in indices(ends)]
            for index in indices(guide.exits[source]):
                hold, phase = unpack(index)
                if any(
                    stock + UNIT[hold] - UNIT[reserve] == inventory
                    and (remainder or ALL) == following
                    for stock, remainder in bag_inventory(phase, REFILL)
                    for reserve, following in ending
                ):
                    starts.add((source, hold, phase))
        for source, hold, phase in sorted(starts):
            yield source, hold, phase, target, word


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transformed", type=Path)
    parser.add_argument("guided", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--node-cap", type=int, default=20_000)
    args = parser.parse_args()
    source, target = read(args.transformed), read(args.guided)
    source_hash, target_hash = digest(args.transformed), digest(args.guided)
    assert target["transform_sha256"] == source_hash
    assert source["goal"] == target["goal"]
    guide = ExitGuide(exits_from(source["motifs"]), target["one_unit_variance"])
    engine = load_rollout()
    results = []
    counts = Counter()
    for start, hold, phase, finish, word in contexts(guide, target["motifs"]):
        witness, status, nodes = joint_fill(
            engine, start, finish, hold, 10, 5, phase, (word,), args.node_cap
        )
        counts[status] += 1
        result = dict(
            source=start,
            hold=hold,
            phase=phase,
            target=finish,
            word=word,
            status=status,
            nodes=nodes,
        )
        if witness:
            route, raw = witness
            result.update(keys=[step["keys"] for step in route], raw=raw)
        results.append(result)
    output(
        args.out,
        dict(
            transformed_sha256=source_hash,
            guided_sha256=target_hash,
            node_cap=args.node_cap,
            counts=counts,
            results=results,
        ),
    )
    print(dict(counts), "max nodes", max((r["nodes"] for r in results), default=0))


if __name__ == "__main__":
    main()
