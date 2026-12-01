"""Compare the broader burst graph with closed2649 in the production anytime planner."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

from live_tsd_union import D, NINTH, P, PaidOverlay, allocate, cpu_metadata, digest
from qtris.survival import live_pc10

from burst_depth4_public import empty_contexts, graph_edges, host_prefix
from burst_public_value import overlay as burst_edges
from chain_audit import payable, shapes_and_kicks
from terminal_tsd_pc2_public import atlas_book, board_key, rows
from visible_survival_audit import core, real_replay

BURST = P / "burst_discovery_overlay01.json.gz"
CATALOG = P / "burst_depth4_catalog197_01.json.gz"
SOURCE = D / "live_fork_survival_confirm512_16.json"
ARMS = ("closed", "expanded")


def asset(path):
    return json.loads(decompress(path.read_bytes()))


class BurstDepth4Overlay(PaidOverlay):
    def __init__(self):
        self.ninth, self.burst, self.catalog = map(asset, (NINTH, BURST, CATALOG))
        self.seeds = set(self.burst["seeds"]) | set(self.catalog["seeds"])
        self.prefix = None

    def old_additions(self):
        yield from atlas_book(self.ninth)
        yield from burst_edges(self.burst)

    def apply(self, book):
        depth4 = {b for d, b in book.nodes if d == 4}
        for source, target, *_ in self.old_additions():
            depth4.update(b for d, b in (source, target) if d == 4)
        self.missing = sorted(
            mask
            for mask in self.catalog["discovery"]["anchors"]
            if board_key(rows(mask)) not in depth4
        )
        self.prefix = host_prefix(self.catalog["prefix_records"], self.missing)
        super().apply(book)

    def records(self):
        yield from (("ninth", event) for event in atlas_book(self.ninth))
        yield from (("burst", event) for event in burst_edges(self.burst))
        yield from (("depth4_prefix", event) for event in graph_edges(self.prefix))
        yield from (
            ("depth4_suffix", e) for e in graph_edges(self.catalog["suffix_records"])
        )


def cases(source):
    for game in source["selected"]:
        contexts = list(empty_contexts(game))
        if contexts:
            yield game, *contexts[0], "first"
        late = next((state for state in contexts if state[0] >= 256), None)
        if late is not None:
            yield game, *late, "midgame"


def prime(player, game, i, context):
    event = next((p for p in game["book"]["prefetches"] if p["lock"] == i), None)
    if not event or event["budget_ms"] <= 0:
        return None
    preview, mask, held, bank, combo = context
    _, observed = player._book_query(
        player.packed.book.roots,
        preview,
        mask,
        held,
        bank,
        combo,
        12,
        entry=True,
        deadline=perf_counter() + event["budget_ms"] / 1000,
    )
    return observed


def plan_path(
    factory, packed, native, openings, game, i, raw, context, rules, env_type
):
    from verify_finish_polish import prepared, serialize

    bot, env = prepared(game, i, game["locks"], rules)
    args = SimpleNamespace(
        steps=game["locks"],
        nodes=750_000,
        cache_bits=19,
        decision_ms=94,
        planner_ms=82,
        prefetch_forced_exit=True,
        fallback_finish=True,
        warm_credit_target=12,
        anytime_book=True,
    )
    player = factory(bot.fork(), packed, native, args, openings)
    player.reset()
    player.fallback = bot
    path, observed = [], []
    try:
        prefetched = prime(player, game, i, context)
        for depth in range(10):
            opened = perf_counter()
            position = bot.collect(env.public(), deadline=opened + 0.088)
            assert tuple(position.observation.pieces[::]) == (
                raw[depth],
                position.observation.pieces[1],
                *raw[depth + 1 : depth + 6],
            )
            if not depth:
                assert position.bag_remainders == (context[1],)
            lock = i + depth + 1
            chosen = player._plan(position, lock, opened + 0.082)
            if chosen is not None:
                candidate, reason, action, effect = chosen
                bot.commit(position, candidate)
                if reason in ("pc_book_cold", "pc_book_warm"):
                    player._prefetch(
                        position, action, effect, lock, opened, opened + 0.088
                    )
                keys = serialize(candidate.keys)
            ms = (perf_counter() - opened) * 1000
            if chosen is None or ms > 100:
                observed.append(dict(ms=ms, admitted=False))
                break
            assert env.play(keys).died is False
            path.append(keys.tolist())
            observed.append(dict(ms=ms, admitted=True, reason=reason, effect=effect))
        checks = real_replay(game, i, path, rules, env_type) if path else []
        assert len(path) == len(checks)
        for expected, played in zip(observed, checks):
            assert expected["effect"] == played["effect"] and not played["break_bank"]
        credit = sum(r["effect"][3] for r in checks)
        if checks:
            credit += payable(checks[-1]["effect"][0]) - payable(context[3])
        completed = len(path) == 10 and not any(checks[-1]["board"])
        return dict(
            first=player.queries[0] if player.queries else None,
            prefetched=prefetched,
            moves=observed,
            keys=path,
            completed=completed,
            credit=credit,
            reached_12=completed and credit >= 12,
            reached_13=completed and credit >= 13,
            reached_14=completed and credit >= 14,
            abstentions=dict(player.counts),
        )
    finally:
        player.close()


def pilot(output):
    source = json.loads(SOURCE.read_bytes())
    graph = BurstDepth4Overlay()
    assert not (graph.seeds & set(source["seeds"]))
    with cpu_metadata():
        old = live_pc10._load_planner(D, "closed2649")
        expanded = allocate(graph, verify_cpu=True)
    assert len(expanded[1].book.nodes) == 218965 and len(graph.missing) == 25
    rules, env_type = shapes_and_kicks(), core()
    options = {"closed": old, "expanded": expanded}
    result = dict(
        inputs={
            p.name: digest(p) for p in (Path(__file__), NINTH, BURST, CATALOG, SOURCE)
        },
        nodes={a: len(cfg[1].book.nodes) for a, cfg in options.items()},
        new_edges=graph.novel,
        missing=graph.missing,
        samples=[],
    )
    for k, (game, i, raw, context, scope) in enumerate(cases(source)):
        arms = ARMS[k % 2 :] + ARMS[: k % 2]
        sample = dict(seed=game["seed"], lock=i + 1, scope=scope, order=arms, arms={})
        for arm in arms:
            sample["arms"][arm] = plan_path(
                *options[arm], game, i, raw, context, rules, env_type
            )
        result["samples"].append(sample)
        tmp = output.with_suffix(".partial")
        tmp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        tmp.replace(output)
        print(
            game["seed"],
            i + 1,
            scope,
            [
                (
                    arm,
                    r["moves"][0]["admitted"],
                    round(r["moves"][0]["ms"], 2),
                    r["credit"],
                    r["completed"],
                )
                for arm, r in sample["arms"].items()
            ],
            flush=True,
        )
    assert "tensorflow" not in sys.modules


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    pilot(args.output)


if __name__ == "__main__":
    main()
