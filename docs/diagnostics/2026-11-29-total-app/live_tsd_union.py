"""Prepare and measure the experimental paid-finish graph in the live PC10 controller."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import copy
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from live_finish_polish import CHECKPOINT, D, ROOT, digest, excluded, weights
from qtris.survival import live_pc10

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
import retro_transforms
from chain_audit import payable, score, shapes_and_kicks
from public_pressure_verify import move_board
from retro_book import score_lock
from retro_merge import board_key, checked_edge
from terminal_tsd_pc2 import rows
from terminal_tsd_pc2_public import atlas_book, closed2649, variants

P = D / "pc_patterns"
NINTH = P / "terminal_tsd_pc2_prefix_atlas01.json.gz"
EARLIER = P / "tsd_discovery_overlay01.json.gz"
DOMAIN = "qtris-live-tsd-union-heldout-v1"
ARMS = ("closed", "union")
COUNT = 8
CAP = 512
PROFILE = dict(
    planner="closed2649",
    sims=256,
    leaves=16,
    c_puct=1.5,
    warm_target=12,
    fallback_ms=88,
    planner_ms=82,
    overall_ms=100,
    incoming=0,
)


class PaidOverlay:
    def __init__(self):
        a, b = (json.loads(decompress(p.read_bytes())) for p in (NINTH, EARLIER))
        self.seeds = set(b["seeds"])
        self.groups = (("ninth", a), ("earlier", b))

    def records(self):
        yield from (("ninth", event) for event in atlas_book(self.groups[0][1]))
        for depth, before, after, piece, lines, base, keys in self.groups[1][1][
            "records"
        ]:
            source = depth, board_key(rows(before))
            target = depth + 1, board_key(rows(after))
            for event in variants(source, target, piece, lines, base, keys):
                yield "earlier", event

    def apply(self, book):
        before = len(book.nodes)
        extra = {
            tuple(node) for _, (src, dst, *_) in self.records() for node in (src, dst)
        }
        retro_transforms.expand_nodes(book, extra)
        indices = {node: i for i, node in enumerate(book.nodes)}
        additions = defaultdict(dict)
        self.novel = Counter()
        for family, (src, dst, piece, lines, base, keys) in self.records():
            keys = tuple(keys)
            swap = keys[0] == 1
            target = indices[dst]
            _, _, _, _, keys = checked_edge(
                (target, piece, swap, lines, base, keys),
                src,
                dst,
            )
            e = target, lines, base
            branch = additions[indices[src], piece, swap]
            old = branch.get(e)
            if old is None or (len(keys), keys) < (len(old[0]), old[0]):
                branch[e] = keys, family
        for branch, graph in additions.items():
            original = dict(book.edges.get(branch, ()))
            for effect, (keys, family) in graph.items():
                if effect not in original:
                    original[effect] = keys
                    self.novel[family] += 1
            book.edges[branch] = tuple(sorted(original.items()))
        book.choices.cache_clear()
        book._scenario_cache.clear()
        self.added_nodes = len(book.nodes) - before

    @contextmanager
    def inject_after_transforms(self):
        original = retro_transforms.load_transforms

        def transformed(book, *args):
            result = original(book, *args)
            self.apply(book)
            return result

        with patch.object(retro_transforms, "load_transforms", transformed):
            yield


@contextmanager
def cpu_metadata():
    spec = SimpleNamespace(ArraySpec=SimpleNamespace, BoundedArraySpec=SimpleNamespace)
    with patch.dict(
        sys.modules,
        {
            "tensorflow": SimpleNamespace(cast=np.asarray, int64=np.int64),
            "tf_agents.environments": SimpleNamespace(
                py_environment=SimpleNamespace(PyEnvironment=object)
            ),
            "tf_agents.specs": SimpleNamespace(array_spec=spec),
            "tf_agents.trajectories": SimpleNamespace(
                time_step=SimpleNamespace(TimeStep=object)
            ),
        },
    ):
        yield


def score_boundary():
    result = {}
    for initial in (-1, 0, 1, 2, 3, 4, 24):
        bank, combo, attack = score_lock(initial, -1, 2, 5)
        final, _, more = score_lock(bank, combo, 2, 6)
        (b, c, x), _, _ = score(2, 2, False, initial, -1)
        (end, _, y), _, _ = score(2, 0, True, b, c)
        assert (bank, combo, attack, final, more) == (b, c, x, end, y)
        result[initial] = dict(
            attack=attack + more,
            bank_gain=final - initial,
            credit=attack + more + payable(final) - payable(initial),
        )
    assert result[4]["credit"] == result[24]["credit"] == 13
    return result


def exact_openings(base, union, old_book, new_book):
    assert base.entries.keys() == union.entries.keys()
    count = 0
    for visible in base.entries:
        original, forecast = base.query(visible)
        updated, other = union.query(visible)
        assert forecast == other
        if original is not None:
            assert updated is not None
            assert (
                old_book.nodes[original.states[0]] == new_book.nodes[updated.states[0]]
            )
            assert (
                original.keys,
                original.board,
                original.held,
                original.consumed,
            ) == (updated.keys, updated.board, updated.held, updated.consumed)
            count += 1
        else:
            assert updated is None
    return len(base.entries), count


def allocate(overlay, verify_cpu=False):
    with overlay.inject_after_transforms():
        factory, packed, library, openings = live_pc10._load_planner(D, "closed2649")
    assert factory.keywords["salvage_factory"].args[1] is packed
    if verify_cpu:
        depth, bounds, arcs = packed.arrays[0], packed.arrays[2], packed.arrays[3]
        assert len(bounds) == len(depth) * 14 + 1
        assert int(bounds[-1]) == len(arcs) == len(packed.actions)
        assert np.all(
            depth[arcs[:, 0]]
            == np.repeat(
                depth,
                np.diff(bounds).reshape(-1, 14).sum(axis=1),
            )
            + 1
        )
        observed_dest = np.fromiter((x[0] for x in packed.actions), dtype=np.int32)
        assert np.array_equal(observed_dest, arcs[:, 0])
    return factory, packed, library, openings


def passports():
    paths = [
        Path(__file__).resolve(),
        NINTH,
        EARLIER,
        ROOT / "src/qtris/survival/live_pc10.py",
        D / "public_mcts_closed_book.py",
        P / "retro_retile_closed2649_01.json.gz",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def seeds():
    return [
        int.from_bytes(sha256(f"{DOMAIN}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(COUNT)
    ]


def prepare(plan_path):
    overlay = PaidOverlay()
    with cpu_metadata():
        _, incumbent, _, original = live_pc10._load_planner(D, "closed2649")
        _, payload, _, updated = allocate(overlay, verify_cpu=True)
        opening_checks = exact_openings(original, updated, incumbent.book, payload.book)
        old = {
            (origin, p, swap): dict(arcs)
            for (origin, p, swap), arcs in payload.book.edges.items()
        }
        ids = {node: i for i, node in enumerate(payload.book.nodes)}
        mapped = [ids[n] for n in incumbent.book.nodes]
        edges = 0
        for (src, piece, swap), arcs in incumbent.book.edges.items():
            group = old[mapped[src], piece, swap]
            for (end, lines, base_value), keys in arcs:
                assert group[mapped[end], lines, base_value] == keys
                edges += 1
        del old
    assert "tensorflow" not in sys.modules
    denied, inventory = excluded()
    polish = D / "live_finish_polish512_08_plan.json"
    denied[polish.name] = digest(polish)
    inventory.update(json.loads(polish.read_bytes())["seeds"])
    inventory.update(overlay.seeds)
    choices = seeds()
    assert len(set(choices)) == COUNT and not set(choices) & inventory
    assert weights(CHECKPOINT) == weights(ROOT / "checkpoints/latest")
    report = dict(
        domain=DOMAIN,
        cap=CAP,
        seeds=choices,
        order=[ARMS[i % 2 :] + ARMS[: i % 2] for i in range(COUNT)],
        profile=PROFILE,
        weights=weights(CHECKPOINT),
        inputs=passports(),
        excluded_sha256=denied,
        excluded_unique_seeds=len(inventory),
        opening_checks=opening_checks,
        regular_nodes=len(incumbent.book.nodes),
        union_nodes=len(payload.book.nodes),
        preserved_edges=edges,
        added_edges=dict(overlay.novel),
        score_boundary=score_boundary(),
    )
    with plan_path.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        {
            k: report[k]
            for k in (
                "seeds",
                "opening_checks",
                "preserved_edges",
                "added_edges",
                "regular_nodes",
                "union_nodes",
                "score_boundary",
            )
        }
    )


def validate(plan):
    assert plan["inputs"] == passports() and plan["profile"] == PROFILE
    assert plan["seeds"] == seeds() and plan["cap"] == CAP
    for name, expected in plan["excluded_sha256"].items():
        assert digest(D / name) == expected
    assert plan["weights"] == weights(CHECKPOINT)


def pilot(path):
    from verify_finish_polish import prepared, serialize
    from revealed_survival_audit import masks
    from visible_survival_audit import core, real_replay

    frozen_file = D / "live_fork_survival_confirm512_16.json"
    roots_file = P / "tsd_timed_entries01.json"
    frozen = json.loads(frozen_file.read_bytes())
    roots = json.loads(roots_file.read_bytes())
    assert roots["hashes"] == dict(
        prefix=digest(NINTH), overlay=digest(EARLIER), source=digest(frozen_file)
    )
    overlay = PaidOverlay()
    with cpu_metadata():
        ordinary = live_pc10._load_planner(D, "closed2649")
        expansion = allocate(overlay)
    rules, environment = shapes_and_kicks(), core()
    graphs = dict(closed=ordinary, expanded=expansion)
    games = {g["seed"]: g for g in frozen["selected"]}
    samples = []
    for receipt in roots["rows"]:
        game = games[receipt["seed"]]
        index = receipt["lock"] - 1
        history = game["trajectory"]
        mask = list(masks(history))
        args = SimpleNamespace(
            steps=CAP,
            nodes=750_000,
            cache_bits=19,
            decision_ms=94,
            planner_ms=82,
            prefetch_forced_exit=True,
            fallback_finish=True,
            warm_credit_target=12,
            anytime_book=True,
        )
        sample = dict(seed=game["seed"], lock=index + 1, choices={})
        for label in receipt["order"]:
            constructor, packed, lib, opening = graphs[label]
            bot, env = prepared(game, index, CAP, rules)
            player = constructor(bot.fork(), packed, lib, args, opening)
            player.reset()
            player.fallback = bot
            prefetched = None
            try:
                prior = next(
                    (p for p in game["book"]["prefetches"] if p["lock"] == index), None
                )
                if prior and prior["budget_ms"] > 0:
                    assert mask[index - 1].bit_count() == 1
                    shown = history[index]["pieces_before"]
                    assert shown[-1] == mask[index - 1].bit_length()
                    bank, combo = history[index - 1]["effect"][:2]
                    _, prefetched = player._book_query(
                        player.packed.book.roots,
                        (shown[0], *shown[2:]),
                        mask[index],
                        shown[1],
                        bank,
                        combo,
                        12,
                        entry=True,
                        deadline=perf_counter() + prior["budget_ms"] / 1000,
                    )
                opened = perf_counter()
                position = bot.collect(env.public(), deadline=opened + 0.088)
                player.reasons.extend(["archived"] * index)
                selected = player._plan(position, index + 1, opened + 0.082)
                keys = serialize(selected[0].keys) if selected else None
                elapsed = (perf_counter() - opened) * 1000
                if keys is not None:
                    assert elapsed <= 100
                    replay = real_replay(
                        game, index, [keys.tolist()], rules, environment
                    )[0]
                    assert (
                        replay["hold"] == selected[2].held
                        and replay["effect"] == selected[3]
                    )
                sample["choices"][label] = dict(
                    ms=elapsed,
                    replayed=keys is not None,
                    keys=None if keys is None else keys.tolist(),
                    root=player.queries[-1] if player.queries else None,
                    abstentions=dict(player.counts),
                    prefetched=prefetched,
                    canonical_opening_applies=index == 0,
                    hint_planner=player.hint_planner is not None,
                )
            finally:
                player.close()
        samples.append(sample)
        print(
            sample["seed"],
            sample["lock"],
            [(k, v["replayed"], v["ms"]) for k, v in sample["choices"].items()],
            flush=True,
        )
    assert "tensorflow" not in sys.modules
    with path.open("x") as f:
        json.dump(
            dict(
                source_sha256=digest(frozen_file),
                roots_sha256=digest(roots_file),
                inputs=passports(),
                samples=samples,
            ),
            f,
            indent=2,
        )
        f.write("\n")


def live(plan, plan_sha, out):
    validate(plan)
    assert plan["weights"] == weights(ROOT / "checkpoints/latest")
    from public_mcts import run_episode
    from qtris.survival.game import MatchedEnv, PressureLaw

    overlay = PaidOverlay()
    factory, pack, lib, openings = allocate(overlay)
    assert len(pack.book.nodes) == plan["union_nodes"]
    assert dict(overlay.novel) == plan["added_edges"]
    result = dict(
        plan_sha256=plan_sha,
        seeds=plan["seeds"],
        cap=CAP,
        arms=ARMS,
        order=plan["order"],
        fingerprints=plan["weights"],
        closed=[],
        union=[],
    )
    pending = out.with_suffix(".partial")
    with live_pc10.open_live_pc10(
        CHECKPOINT,
        cap=CAP,
        planner="closed2649",
        known_zero_garbage=True,
    ) as control:
        assert control.args.warm_credit_target == 12 and control.args.planner_ms == 82
        treatment = factory(control.fallback, pack, lib, copy(control.args), openings)
        controllers = dict(closed=control, union=treatment)
        try:
            for seed, order in zip(plan["seeds"], plan["order"], strict=True):
                for arm in order:
                    player = controllers[arm]
                    trajectory = []
                    report = run_episode(
                        player,
                        MatchedEnv(seed, PressureLaw(), CAP),
                        CAP,
                        True,
                        trajectory,
                    )
                    report.update(
                        seed=seed, trajectory=trajectory, book=player.report(trajectory)
                    )
                    player.close()
                    result[arm].append(report)
                    pending.write_text(json.dumps(result, separators=(",", ":")) + "\n")
                    pending.replace(out)
                    print(
                        arm,
                        seed,
                        report["locks"],
                        report["stop_reason"],
                        report["realized_attack"],
                        report["cashable_terminal_surge_potential"],
                        flush=True,
                    )
        finally:
            treatment.close()


def physical_effect(trace, i, depth, rules):
    before = trace[i - 1]["board"] if i else [0] * 40
    event = trace[i]
    active, held, preview, *_ = event["pieces_before"]
    keys = tuple(k for k in event["keys"] if k != 11)
    swap = keys[0] == 1
    piece = (held or preview) if swap else active
    after, lines, spin, _ = move_board(before, piece, piece, keys, rules)
    assert after == event["board"]
    _, base, _ = score(lines, spin, bool(lines and not any(after)), 4, -1)
    return (
        (depth, board_key(before)),
        (depth + 1, board_key(after)),
        piece,
        swap,
        lines,
        base,
    )


def verify(plan, plan_sha, path, out):
    validate(plan)
    from visible_survival_audit import core, real_replay
    from verify_live_fork_survival_panel import summarize_pairs, survival_status
    from verify_search_discount import summarize

    raw = path.read_bytes()
    data = json.loads(raw)
    assert data["plan_sha256"] == plan_sha
    assert data["seeds"] == plan["seeds"] and data["order"] == plan["order"]
    assert data["fingerprints"] == plan["weights"] and data["cap"] == CAP
    rules, env = shapes_and_kicks(), core()
    incumbent, _ = closed2649()
    old_ids = {node: i for i, node in enumerate(incumbent.nodes)}
    result = dict(source_sha256=sha256(raw).hexdigest(), plan_sha256=plan_sha, games={})
    for arm in ARMS:
        assert [g["seed"] for g in data[arm]] == plan["seeds"]
        rows_out = []
        for game in data[arm]:
            trace, n = game["trajectory"], game["locks"]
            assert len(trace) == n
            real_replay(game, n, [], rules, env, legal=False)
            assert game["keys_ready_within_deadline"] == n
            assert all(x <= 100 for x in game["timings"][:n])
            assert sum(x > 100 for x in game["timings"]) == game["misses"]
            assert game["realized_attack"] == sum(e["effect"][3] for e in trace)
            bank = trace[-1]["effect"][0] if n else -1
            assert bank == game["terminal_bank"]
            status = survival_status(game, CAP)
            assert game["cashable_terminal_surge_potential"] == (
                None
                if status == "censored"
                else 0
                if status == "death"
                else payable(bank)
            )
            novel = []
            routes = Counter()
            counts = Counter()
            attack = Counter()
            for event in trace:
                reason = event["decision_reason"]
                counts[reason] += 1
                attack[reason] += event["effect"][3]
            for attempt in game["book"]["attempts"]:
                n0 = attempt["start_lock"] - 1
                before_count = len(novel)
                for depth, i in enumerate(range(n0, n0 + attempt["locks"])):
                    if trace[i]["decision_reason"] not in (
                        "pc_book_cold",
                        "pc_book_warm",
                        "pc_book_salvage",
                    ):
                        continue
                    before, after, piece, swap, lines, base = physical_effect(
                        trace, i, depth, rules
                    )
                    if (old_ids.get(after), lines, base) not in dict(
                        incumbent.edges.get((old_ids.get(before), piece, swap), ())
                    ):
                        novel.append(
                            dict(
                                lock=i + 1,
                                depth=depth,
                                before=before,
                                after=after,
                                piece=piece,
                                swap=swap,
                                lines=lines,
                                base=base,
                                keys=trace[i]["keys"],
                                effect=trace[i]["effect"],
                            )
                        )
                if attempt["completed"]:
                    routes[
                        "expanded" if len(novel) != before_count else "original"
                    ] += 1
            assert arm == "union" or not novel
            warm = [x for x in game["book"]["queries"] if x["entering"] and x["mature"]]
            caps = Counter(
                "partial_" + str(q["stopped"])
                if q.get("partial")
                else str(q["stopped"])
                for q in warm
            )
            rows_out.append(
                dict(
                    seed=game["seed"],
                    outcome=status,
                    counts=counts,
                    attack_by_reason=attack,
                    novel=novel,
                    completed_routes=routes,
                    warm_root_caps=caps,
                )
            )
        result["games"][arm] = rows_out
        result[arm] = summarize(data[arm])
    pairs = []
    novel_by_seed = {
        entry["seed"]: entry["novel"] for entry in result["games"]["union"]
    }
    for left, right in zip(*(data[k] for k in ARMS), strict=True):
        outcomes = [survival_status(g, CAP) for g in (left, right)]
        net = (
            None
            if "censored" in outcomes
            else (
                right["realized_attack"]
                + right["cashable_terminal_surge_potential"]
                - left["realized_attack"]
                - left["cashable_terminal_surge_potential"]
            )
        )
        distinct = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(left["trajectory"], right["trajectory"]), 1
                )
                if any(a[k] != b[k] for k in ("board", "pieces_after", "effect"))
            ),
            None,
        )
        early = novel_by_seed[right["seed"]]
        first_novel = early[0]["lock"] if early else None
        pairs.append(
            dict(
                seed=left["seed"],
                outcomes=outcomes,
                gain=net,
                first_difference=distinct,
                first_novel=first_novel,
            )
        )
    result["paired"] = summarize_pairs(pairs, CAP)
    result["pairs"] = pairs
    assert "tensorflow" not in sys.modules
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--prepare", action="store_true")
    choice.add_argument("--pilot", action="store_true")
    choice.add_argument("--live", type=Path)
    choice.add_argument("--verify", nargs=2, type=Path)
    args = p.parse_args()
    if args.prepare:
        return prepare(args.plan)
    if args.pilot:
        return pilot(args.plan)
    blob = args.plan.read_bytes()
    plan = json.loads(blob)
    if args.live:
        if args.live.exists():
            p.error("Choose a fresh output")
        return live(plan, sha256(blob).hexdigest(), args.live)
    return verify(plan, sha256(blob).hexdigest(), *args.verify)


if __name__ == "__main__":
    main()
