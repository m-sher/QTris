"""Build bounded public PC10 books and play them with an exact Sold fallback."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from hashlib import file_digest
from importlib import import_module
from itertools import islice, permutations
import json
from math import isfinite
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from chain_frontier import offline
from retile import search
from sfinder_teacher import DEFAULT_JAR, finder, geometric_layout, parse
from tsd_pc2 import PIECES

LOCKS = 10
VISIBLE = 6
WORLD_LEN = 11


@dataclass(frozen=True)
class Certificate:
    required_draws: str
    events: tuple
    cold: int
    warm: int


def names(draws):
    return "".join(PIECES[int(i) - 1] for i in draws)


def worlds_for(prefix):
    """Enumerate the legal second-bag prefixes that can affect a ten-lock route."""
    if (
        len(prefix) != VISIBLE
        or len(set(prefix)) != VISIBLE
        or set(prefix) - set(PIECES)
    ):
        raise ValueError("Each prefix must have six distinct pieces from IJLOSTZ")
    first_bag = prefix + next(p for p in PIECES if p not in prefix)
    return tuple(first_bag + "".join(tail) for tail in permutations(PIECES, 4))


def stream_for(world):
    """Pad the certificate search queue with draws outside the played horizon."""
    tail = world[7:]
    padded = world + "".join(p for p in PIECES if p not in tail) + PIECES
    return np.array([PIECES.index(p) + 1 for p in padded], dtype=np.int64)


def next_draw(event):
    return event["raw_offset"] + 1 + int(event["move"][0] and not event["hold"])


def find_certificates(path, world, engine, args):
    """Keep distinct native action sequences from a bounded external CSV scan."""
    started = perf_counter()
    layouts = {}
    scanned = 0
    with path.open() as rows:
        for line in islice(rows, args.scan_lines):
            if perf_counter() - started >= args.native_seconds * 0.4:
                break
            scanned += 1
            try:
                operations = parse(line)
                if len(operations) != LOCKS:
                    continue
                layout, rank = geometric_layout(operations)
            except (ValueError, KeyError, IndexError):
                continue
            key = tuple(sorted((tile.kind, tile.occupied) for tile in layout.tiles))
            if key not in layouts or rank < layouts[key][0]:
                layouts[key] = rank, layout
    raw = stream_for(world)
    accepted = {}
    tested = nodes = 0
    for _, layout in sorted(layouts.values(), key=lambda item: item[0])[
        : args.candidates
    ]:
        tested += 1
        for ordered in (True, False) if args.retile_width else (True,):
            remaining = args.native_seconds - (perf_counter() - started)
            if remaining <= 0:
                return list(accepted.values()), dict(
                    scanned=scanned, tested=tested, nodes=nodes
                )
            settings = SimpleNamespace(
                width=4 if ordered else args.retile_width,
                batch=8,
                nodes=args.layout_nodes,
                seconds=min(remaining, args.layout_ms / 1000),
            )
            cold = search(
                engine, layout, raw, -1, settings, difficult_only=True, ordered=ordered
            )
            nodes += cold["nodes"]
            events = cold["events"]
            if not cold["complete"] or not events[-1]["perfect"]:
                continue
            prior = sum(event["effects"][2] > 0 for event in events[:-1])
            tspin = any(
                event["effects"][2] and event["move"][4] == 2 for event in events
            )
            if prior < args.prior_clears or (args.require_tspin and not tspin):
                continue
            keys = tuple(tuple(event["keys"]) for event in events)
            if keys in accepted:
                continue
            # Warm income changes the first clear's bonus and earns one bank per clear.
            warm = cold["realized_attack"] + 1 + prior + 1
            required = next_draw(events[-1])
            accepted[keys] = Certificate(
                world[:required], tuple(events), cold["credited_attack"], warm
            )
            if len(accepted) >= args.routes:
                return list(accepted.values()), dict(
                    scanned=scanned, tested=tested, nodes=nodes
                )
    return list(accepted.values()), dict(scanned=scanned, tested=tested, nodes=nodes)


def public_plan(worlds, certificates):
    """Choose one action per public history, with uncovered outcomes valued at zero."""
    compatible = tuple(
        frozenset(
            i for i, world in enumerate(worlds) if world.startswith(cert.required_draws)
        )
        for cert in certificates
    )

    @cache
    def choose(depth, belief, candidates):
        by_action = defaultdict(list)
        for index in candidates:
            by_action[tuple(certificates[index].events[depth]["keys"])].append(index)
        best_score = (0, 0, 0)
        best_node = None
        for key, plans in sorted(by_action.items()):
            event = certificates[plans[0]].events[depth]
            draw = next_draw(event)
            if any(
                next_draw(certificates[j].events[depth]) != draw
                or certificates[j].events[depth]["effects"] != event["effects"]
                or certificates[j].events[depth]["board"] != event["board"]
                for j in plans
            ):
                raise RuntimeError(
                    "A key has inconsistent outcomes at one public state"
                )
            children = {}
            if depth == LOCKS - 1:
                returns = [
                    max(
                        (
                            (certificates[j].cold, certificates[j].warm)
                            for j in plans
                            if i in compatible[j]
                        ),
                        default=None,
                    )
                    for i in belief
                ]
                score = (
                    sum(value is not None for value in returns),
                    sum(value[0] for value in returns if value is not None),
                    sum(value[1] for value in returns if value is not None),
                )
            else:
                reveals = defaultdict(list)
                for i in belief:
                    reveals[worlds[i][: min(WORLD_LEN, draw + VISIBLE)]].append(i)
                subtotals = [0, 0, 0]
                for reveal, members in reveals.items():
                    allowed = tuple(
                        j for j in plans if not compatible[j].isdisjoint(members)
                    )
                    if not allowed:
                        continue
                    result, child = choose(depth + 1, tuple(members), allowed)
                    if child is not None:
                        children[reveal] = child
                        for i, value in enumerate(result):
                            subtotals[i] += value
                score = tuple(subtotals)
            if score > best_score:
                best_score = score
                best_node = dict(
                    keys=list(key),
                    move=list(event["move"]),
                    effect=event["effects"],
                    board=event["board"],
                    covered=score[0],
                    worlds=len(belief),
                    children=children,
                )
        return best_score, best_node

    return choose(0, tuple(range(len(worlds))), tuple(range(len(certificates))))


def settings_json(args):
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def save(path, payload):
    with path.open("x") as output:
        json.dump(payload, output, allow_nan=False, separators=(",", ":"))
        output.write("\n")


def build(args):
    native, _ = offline().native_modules()
    engine = native(max_holes=50)
    book = {}
    for prefix in dict.fromkeys(args.prefix):
        worlds = worlds_for(prefix)
        selected = Random(f"{args.sample_seed}:{prefix}").sample(worlds, args.samples)
        certificates, reports = [], []
        for world in selected:
            with TemporaryDirectory(prefix="qtris-pc10-book-", dir="/tmp") as temp:
                csv, solver = finder(
                    args.java,
                    args.jar.resolve(),
                    Path(temp),
                    stream_for(world),
                    LOCKS,
                    args.drop,
                    args,
                )
                accepted, counters = (
                    find_certificates(csv, world, engine, args) if csv else ([], {})
                )
            certificates.extend(accepted)
            reports.append(
                dict(world=world, routes=len(accepted), solver=solver, **counters)
            )
        score, root = public_plan(worlds, certificates)
        clairvoyant = sum(
            any(world.startswith(c.required_draws) for c in certificates)
            for world in worlds
        )
        book[prefix] = dict(
            root=root,
            certified_worlds=score[0],
            population=len(worlds),
            cold_credit_sum=score[1],
            warm_credit_sum=score[2],
            existential_worlds=clairvoyant,
            reports=reports,
        )
        print(
            prefix,
            "routes",
            len(certificates),
            "certified worlds",
            score[0],
            "/",
            len(worlds),
            flush=True,
        )
    with args.jar.open("rb") as jar:
        digest = file_digest(jar, "sha256").hexdigest()
    save(
        args.output,
        dict(schema=1, settings=settings_json(args), jar_sha256=digest, prefixes=book),
    )


def public_engine():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        return import_module("external_teacher")
    finally:
        sys.path.pop(0)


def match_step(batch, bank, step):
    for index in np.flatnonzero((batch.keys == step["keys"]).all(axis=1)):
        effect = batch.effects[index]
        if (
            effect[0] >= bank
            and not effect[-1]
            and np.array_equal(effect, step["effect"])
            and np.array_equal(batch.moves[index], step["move"])
            and np.array_equal(batch.boards[index], step["board"])
        ):
            return int(index)
    return None


def play_game(base, args, book, seed, rollout, rng, propose):
    raw = base.piece_stream(rng, seed, args.steps + 8)
    board = np.zeros(40, dtype=np.uint16)
    seen = list(raw[:VISIBLE])
    prefix = names(seen)
    step = book.get(prefix, {}).get("root")
    bank = combo = -1
    draw = hold = 0
    remainder = base.observe(0, seen)
    died = False
    counts, timings, trajectory = Counter(), [], []
    prefix_result = "off_book" if step is None else "entered"
    for lock in range(args.steps):
        started = perf_counter()
        pieces = np.array([seen[draw], hold, *seen[draw + 1 : draw + VISIBLE]])
        batch = rollout.enumerate([board], [pieces], [bank], [combo])
        if not len(batch.moves):
            died = True
            break
        index = match_step(batch, bank, step) if step is not None else None
        if index is None:
            if step is not None:
                prefix_result, step = "exact_mismatch", None
            reply = propose(
                dict(
                    board=board[::-1].tolist(),
                    active=base.PIECES[pieces[0]],
                    hold=base.PIECES[hold] if hold else None,
                    preview=[base.PIECES[p] for p in pieces[2:]],
                    bank=bank,
                    combo=combo,
                    lock=lock,
                    remaining=[
                        base.PIECES[p]
                        for p in range(1, 8)
                        if remainder & (1 << (p - 1))
                    ],
                )
            )
            index, reason, _, _, skipped = base.select(
                batch, pieces, bank, reply["moves"], args.pose_only
            )
            counts.update(skipped)
        else:
            reason = "book"
        timings.append((perf_counter() - started) * 1000)
        counts[reason] += 1
        move, keys = batch.moves[index], batch.keys[index]
        next_bank, next_combo, rows, attack, died = map(int, batch.effects[index])
        after = batch.boards[index]
        label, uplift, difficult = base.classify_productive(
            rows, int(move[4]), bank, next_bank, attack, int(base.BITS[after].sum())
        )
        counts[label] += 1
        counts["attack"] += attack
        counts["productive"] += attack if difficult else 0
        counts["combo_uplift"] += uplift if difficult else 0
        counts["breaks"] += bank >= 0 > next_bank
        swapped = bool(move[0])
        advance = 1 + int(swapped and not hold)
        counts["empty_holds"] += advance == 2
        reveals = raw[len(seen) : len(seen) + advance]
        seen.extend(reveals)
        remainder = base.observe(remainder, reveals)
        draw += advance
        if swapped:
            hold = int(pieces[0])
        after_pieces = np.array([seen[draw], hold, *seen[draw + 1 : draw + VISIBLE]])
        native_pieces = batch.next_pieces[index]
        known = native_pieces != -1
        if not np.array_equal(native_pieces[known], after_pieces[known]):
            raise RuntimeError("Native lock disagrees with the public piece advance")
        if step is not None:
            if lock == LOCKS - 1:
                if not rows or any(after):
                    raise RuntimeError("Certified PC10 action did not empty the board")
                prefix_result, step = "pc10", None
                counts["book_attack"] = counts["attack"]
                counts["book_bank"] = next_bank
            else:
                step = step["children"].get(names(seen[:WORLD_LEN]))
                if step is None:
                    prefix_result = "uncovered_reveal"
        if args.trajectory or args.verify:
            trajectory.append(
                dict(
                    move=move.tolist(),
                    keys=keys.tolist(),
                    effect=batch.effects[index].tolist(),
                    board=after.tolist(),
                    pieces_before=pieces.tolist(),
                    pieces_after=after_pieces.tolist(),
                    draw_advance=advance,
                    reason=reason,
                )
            )
        board, bank, combo = after, next_bank, next_combo
        if died:
            break
    if args.verify:
        base.verify_game(seed, trajectory)
    payable = 0 if died else base.payable(bank)
    locks = len(timings)
    result = dict(
        seed=seed,
        prefix=prefix,
        prefix_result=prefix_result,
        locks=locks,
        died=bool(died),
        terminal_bank=bank,
        payable=payable,
        counts=dict(counts),
        total_app=(counts["attack"] + payable) / locks if locks else None,
        decision_ms=dict(
            zip(("median", "p95", "max"), np.percentile(timings, [50, 95, 100]))
        )
        if timings
        else {},
        over_100_ms=sum(timing > 100 for timing in timings),
    )
    if args.trajectory:
        result["trajectory"] = trajectory
    return result


def play(args):
    base = public_engine()
    report = json.loads(args.book.read_text())
    if report["schema"] != 1:
        raise ValueError("Unsupported PC10 book schema")
    native, rng = base.native_modules()
    rollout = native(max_holes=50)
    arms = {"book_then_sold": report["prefixes"]}
    if args.compare_base:
        arms["sold"] = {}
    results = {}
    for arm, book in arms.items():
        with base.engine_process(args) as (propose, profile):
            games = []
            for seed in range(args.seed, args.seed + args.count):
                result = play_game(base, args, book, seed, rollout, rng, propose)
                games.append(result)
                print(
                    arm, seed, result["prefix_result"], result["total_app"], flush=True
                )
        results[arm] = dict(profile=profile, games=games)
    save(args.output, dict(settings=settings_json(args), arms=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("build")
    make.add_argument("output", type=Path)
    make.add_argument("--prefix", action="append", required=True)
    make.add_argument("--samples", type=int, default=4)
    make.add_argument("--sample-seed", type=int, default=1)
    make.add_argument("--jar", type=Path, default=DEFAULT_JAR)
    make.add_argument("--java", default="java")
    make.add_argument("--kicks", type=Path)
    make.add_argument(
        "--drop", choices=("soft", "180", "tsm", "tss", "harddrop"), default="soft"
    )
    make.add_argument("--solver-seconds", type=float, default=3)
    make.add_argument("--native-seconds", type=float, default=2)
    make.add_argument("--heap-mib", type=int, default=512)
    make.add_argument("--scan-lines", type=int, default=1024)
    make.add_argument("--candidates", type=int, default=48)
    make.add_argument("--retile-width", type=int, default=8)
    make.add_argument("--layout-nodes", type=int, default=3000)
    make.add_argument("--layout-ms", type=float, default=45)
    make.add_argument("--routes", type=int, default=8)
    make.add_argument("--prior-clears", type=int, default=1)
    make.add_argument("--require-tspin", action="store_true")
    demo = modes.add_parser("play")
    demo.set_defaults(engine="sold", threads=1)
    demo.add_argument("output", type=Path)
    demo.add_argument("--book", type=Path, required=True)
    demo.add_argument("--lab", type=Path, required=True)
    demo.add_argument("--wasm", type=Path, required=True)
    demo.add_argument("--node", default="node")
    demo.add_argument("--sold-bag", choices=("public", "gui"), default="public")
    demo.add_argument("--selections", type=int, default=256)
    demo.add_argument("--ms", type=int)
    demo.add_argument("--seed", type=int, default=32000)
    demo.add_argument("--count", type=int, default=1)
    demo.add_argument("--steps", type=int, default=192)
    demo.add_argument("--pose-only", action="store_true")
    demo.add_argument("--trajectory", action="store_true")
    demo.add_argument("--verify", action="store_true")
    demo.add_argument("--compare-base", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    if args.mode == "build":
        try:
            for prefix in args.prefix:
                worlds_for(prefix)
        except ValueError as error:
            parser.error(str(error))
        bounds = [
            args.solver_seconds,
            args.native_seconds,
            args.layout_ms,
            args.heap_mib,
            args.scan_lines,
            args.candidates,
            args.layout_nodes,
            args.routes,
        ]
        if not (
            all(isfinite(x) and x > 0 for x in bounds)
            and 1 <= args.samples <= 840
            and args.retile_width >= 0
            and 0 <= args.prior_clears <= 3
        ):
            parser.error("Use valid positive search bounds and 1–840 samples")
        if not args.jar.is_file() or (args.drop == "180" and not args.kicks):
            parser.error("A local SFinder jar is required; 180 drop also needs --kicks")
        build(args)
    else:
        if not (
            0 <= args.seed <= args.seed + args.count - 1 < 2**31 - 1
            and args.steps >= LOCKS
            and 1 <= args.selections <= 1_000_000
            and (args.ms is None or 10 <= args.ms <= 10_000)
        ):
            parser.error(
                "Use a valid seed range, at least ten locks and a valid Sold budget"
            )
        play(args)


if __name__ == "__main__":
    main()
