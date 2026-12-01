"""Compile and replay public PC10s built around an observed scoring sequence."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from anchor_tilings import TileSet, anchors_and_stages, maximum_warm_credit, variants
from chain_audit import landing, payable, shapes_and_kicks
from empirical_cycle_certificate import core, inputs, load_rollout, route, transitions
from pc10_early_pc5 import draw_positions, public, replay
from retile import Layout
from retro_bellman_anytime import NativeAnytime
from retro_book import FORMAT, compile_layout, revealed, score_lock
from retro_boundary_retile import graft, mirror_tile
from retro_close import load_overlay
from retro_merge import MergedBook
from retro_transforms import load_transforms
from retro_warm import PackedBook, load_library


P = Path(__file__).resolve().parent
D = P.parent
BASE = P / "retro_capture192_book.json"
CLOSURE = P / "retro_closure_full01.json.gz"
OVERLAY = P / "retro_retile_closed2649_01.json.gz"
FRESH = D / "fork_projection_fresh512_08.json"
CERT = P / "empirical_pc_frequency01.json.gz"
TARGETS = (12, 16)
MIN_CREDIT = 16


@dataclass(frozen=True)
class Root:
    source: str
    seed: int
    lock: int
    raw: tuple
    remainder: int
    hold: int
    bank: int
    combo: int
    factual_credit: int | None

    @property
    def public(self):
        return self.raw[:6], self.remainder, self.hold, self.bank, self.combo


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compressed(path, obj):
    with path.open("xb") as target:
        target.write(
            gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), mtime=0)
        )


def original(engine, environment, rules):
    evidence = json.loads(gzip.decompress(CERT.read_bytes()))
    rows, cohorts = transitions(inputs(), environment, rules, include_empty=True)
    assert evidence["cohorts"] == cohorts
    indices = evidence["models"]["geometry_combo_hold"]["certificate"]["cycle"]
    cut = next(j + 1 for j, edge in enumerate(indices) if rows[edge].perfect_clear)
    moves = route(
        rows,
        indices[cut:] + indices[:cut],
        engine,
        environment,
        rules,
        match_state=True,
    )["moves"]
    events = []
    for move in moves:
        keys = move["keys"]
        swap = keys[0] == 1
        kind = move["pieces_before"][swap]
        pose, _ = landing(move["board_before"], kind, keys[swap:], rules)
        events.append(
            dict(
                piece=kind,
                move=(int(swap), *pose),
                clears=move["rows"],
                board_rows=move["board_after"][::-1],
            )
        )
    assert sum(m["credit"] for m in moves) == MIN_CREDIT
    return moves, Layout({"locks": events})


def layouts(engine, layout, moves):
    source = tuple(sorted((tile.kind, tile.occupied) for tile in layout.tiles))
    anchors, stages = anchors_and_stages(
        layout, [{"effects": [0, 0, m["rows"]]} for m in moves]
    )
    variants_, visits, supplies = variants(
        anchors, stages, Random(72614), 2500, 1_000_000
    )
    native, stats = [], Counter()
    signatures = set()
    for shape in dict.fromkeys([source, *variants_]):
        for candidate in (shape, tuple(sorted(map(mirror_tile, shape)))):
            if candidate in signatures:
                continue
            signatures.add(candidate)
            graph = compile_layout(engine, TileSet(candidate))
            if 0 not in graph["edges"]:
                stats[0] += 1
                continue
            credit = maximum_warm_credit(graph)
            stats[credit] += 1
            if credit >= MIN_CREDIT:
                native.append(dict(tiles=candidate, maximum_credit=credit, **graph))
    return native, dict(
        anchors=anchors,
        stages=stages,
        proposals=len(signatures),
        visits=visits,
        inventories=supplies,
        warm_credit_counts=stats,
    )


def panel(source, arm, rules, discovery, *, include_discovery=False):
    cases = []
    for game in json.loads(source.read_bytes())[arm]:
        if (game["seed"] in discovery) != include_discovery:
            continue
        roots, raw, starts = draw_positions(game, rules)
        for i, root in enumerate(roots[:-9]):
            _, board, _, _, _, _ = root
            visible, remaining, hold, bank, combo = public(root)
            if any(board) or not hold or bank < 4:
                continue
            actual = game["trajectory"][i : i + 10]
            credit = None
            if not any(actual[-1]["board"]):
                credit = sum(e["effect"][3] for e in actual)
                credit += payable(actual[-1]["effect"][0]) - payable(bank)
            tape = raw[starts[i] : starts[i] + 16]
            assert tape[:6] == visible and len(tape) == 16
            cases.append(
                Root(
                    source.name,
                    game["seed"],
                    i + 1,
                    tape,
                    remaining,
                    hold,
                    bank,
                    combo,
                    credit,
                )
            )
    return cases


def synthetic(moves):
    raw = tuple(m["pieces_before"][0] for m in moves)
    remaining = revealed(0, raw[:6])
    rest = revealed(remaining, raw[6:])
    for _ in range(6):
        next_piece = ((rest or 127) & -(rest or 127)).bit_length()
        raw = (*raw, next_piece)
        rest = revealed(rest, (next_piece,))
    first = moves[0]
    return Root(
        "single_legal_stitched_tape",
        first["seed"],
        first["lock"],
        raw,
        remaining,
        first["pieces_before"][1],
        4,
        first["combo"],
        None,
    )


def same_tape_witness(case, moves, environment, rules):
    bank = case.bank
    steps = []
    for move in moves:
        bank += move["net_bank"]
        steps.append(
            dict(
                board=move["board_after"],
                keys=move["keys"],
                effect=[bank, move["next_combo"], move["rows"], move["realized"], 0],
                hold=move["pieces_after"][1],
            )
        )
    assert not any(steps[-1]["board"])
    assert (
        replay(environment, case.seed, case.public, case.raw, steps, [0] * 40, rules)
        == 10
    )


def open_base():
    book = MergedBook(json.loads(BASE.read_bytes()))
    load_overlay(book, CLOSURE, digest(BASE))
    load_transforms(book, OVERLAY, digest(BASE), digest(CLOSURE))
    return book


def solve(solver, states, visible, remaining, hold, bank, combo, target, seconds):
    move, receipt = solver.decide(
        states,
        visible,
        remaining,
        hold,
        bank,
        combo,
        target,
        deadline=perf_counter() + seconds,
        nodes=40_000_000,
    )
    return move, receipt


def forecast(solver, book, case, target, seconds):
    _, receipt = solve(solver, book.roots, *case.public, target, seconds)
    fields = (
        "keys",
        "milliseconds",
        "stopped",
        "partial",
        "total_future_suffixes",
        "completed_suffixes",
        "target_suffixes",
        "attempted_credit",
        "successful_credit",
    )
    return {key: receipt.get(key) for key in fields}


def causal(solver, book, case, target, seconds, environment, rules):
    """Expose only the rolling visible six and verify every selected lock."""
    move = None
    states, remaining = book.roots, case.remainder
    bank, combo, hold = case.bank, case.combo, case.hold
    log = []
    times = []
    partials = 0
    initial = payable(bank)
    earned = 0
    for i in range(10):
        move, receipt = solve(
            solver,
            states,
            case.raw[i : i + 6],
            remaining,
            hold,
            bank,
            combo,
            target - (earned + payable(bank) - initial),
            seconds,
        )
        times.append(receipt["milliseconds"])
        partials += int(receipt.get("partial", False))
        if not move:
            break
        assert move.consumed == 1
        bank, combo, attack = score_lock(bank, combo, move.lines, move.base)
        earned += attack
        remaining = revealed(remaining, (case.raw[i + 6],))
        hold, states = move.held, move.states
        log.append(
            dict(
                board=[0] * (40 - len(move.board)) + list(move.board),
                keys=move.keys,
                effect=[bank, combo, move.lines, attack, 0],
                hold=hold,
            )
        )
    count = (
        replay(
            environment,
            case.seed,
            case.public,
            case.raw,
            log,
            [0] * 40,
            rules,
        )
        if log
        else 0
    )
    assert count == len(log)
    return dict(
        steps=log,
        locks=count,
        completed=book.done(states),
        generated=earned,
        bank_credit=payable(bank) - initial,
        stopped=receipt.get("stopped"),
        partials=partials,
        max_query_ms=max(times),
    )


def legal_continuations(remaining, count):
    if count == 0:
        yield (), remaining
        return
    supply = remaining or 127
    for piece in range(1, 8):
        if supply & (1 << (piece - 1)):
            for tail, after in legal_continuations(
                revealed(remaining, (piece,)), count - 1
            ):
                yield (piece, *tail), after


def new_supported_world(solver, book, case, environment, rules):
    for tail, after in legal_continuations(case.remainder, 4):
        padding, _ = next(legal_continuations(after, 6))
        other = replace(case, raw=(*case.raw[:6], *tail, *padding), factual_credit=None)
        path = causal(solver, book, other, MIN_CREDIT, 3, environment, rules)
        assert not path["stopped"] and not path["partials"]
        if path["completed"] and path["generated"] + path["bank_credit"] >= MIN_CREDIT:
            return dict(tape=other.raw, path=path)
    raise ValueError("New exact forecast support had no matching replay")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--reuse-atlas", action="store_true")
    parser.add_argument("--play-ms", type=float, default=82.0)
    args = parser.parse_args()
    play_seconds = args.play_ms / 1000
    engine, environment, rules = load_rollout(), core(), shapes_and_kicks()
    moves, layout = original(engine, environment, rules)
    discovery = {m["seed"] for m in moves}
    print("discovery", sorted(discovery), flush=True)
    if args.reuse_atlas:
        atlas = json.loads(gzip.decompress(args.atlas.read_bytes()))
        assert atlas["source"] == digest(CERT) and atlas["discovery_seeds"] == sorted(
            discovery
        )
    else:
        native, counts = layouts(engine, layout, moves)
        print("atlas", counts, len(native), flush=True)
        atlas = json.loads(
            json.dumps(
                dict(
                    format=FORMAT,
                    discovery_seeds=sorted(discovery),
                    source=digest(CERT),
                    census=counts,
                    layouts=native,
                )
            )
        )
        compressed(args.atlas, atlas)
    source = D / "public_finish_retile_closed2649_long512_08.json"
    raw_source = json.loads(source.read_bytes())
    assert raw_source["library_sha256"] == digest(args.library)
    source_roots = (
        (moves[0]["seed"], moves[0]["lock"]),
        (1992980595, 421),
        (1608695232, 191),
    )
    known = {
        (c.seed, c.lock): c
        for c in panel(source, "episodes", rules, discovery, include_discovery=True)
    }
    panels = [*((p, "episodes") for p, _, _ in inputs()), (FRESH, "selected")]
    natural = [
        case for path, arm in panels for case in panel(path, arm, rules, discovery)
    ]
    book = MergedBook(atlas)
    legal_tape = synthetic(moves)
    same_tape_witness(legal_tape, moves, environment, rules)
    examples = [*(known[key] for key in source_roots), legal_tape]
    cases = [*examples, *natural]
    screened = []
    with NativeAnytime(load_library(args.library), PackedBook(book)) as solver:
        for i, case in enumerate(cases):
            result = forecast(solver, book, case, MIN_CREDIT, 3)
            if result["stopped"]:
                raise ValueError("Atlas screening exceeded the offline budget")
            if i < len(examples) or result["target_suffixes"]:
                screened.append(
                    dict(
                        root=case.__dict__,
                        atlas_forecast=result,
                        atlas_path=causal(
                            solver,
                            book,
                            case,
                            MIN_CREDIT,
                            play_seconds,
                            environment,
                            rules,
                        ),
                    )
                )
    print(
        "screened", len(cases), "positive16", len(screened) - len(examples), flush=True
    )
    for mode in ("base", "augmented"):
        book = open_base()
        if mode == "augmented":
            graft_receipt = graft(book, atlas["layouts"])
        with NativeAnytime(load_library(args.library), PackedBook(book)) as solver:
            for row in screened:
                case = Root(**row["root"])
                values = {}
                for target in TARGETS:
                    values[str(target)] = forecast(solver, book, case, target, 3)
                    if values[str(target)]["stopped"]:
                        raise ValueError(
                            "Full atlas comparison exceeded the offline budget"
                        )
                    row[f"{mode}_actual{target}"] = causal(
                        solver, book, case, target, play_seconds, environment, rules
                    )
                row[mode] = values
                if (
                    mode == "augmented"
                    and values[str(MIN_CREDIT)]["target_suffixes"]
                    and not row["base"][str(MIN_CREDIT)]["target_suffixes"]
                ):
                    row["new_supported_world"] = new_supported_world(
                        solver, book, case, environment, rules
                    )
        print(mode, len(screened), flush=True)
    compressed(
        args.receipt,
        dict(
            library_sha256=digest(args.library),
            atlas_sha256=digest(args.atlas),
            frozen_book=[digest(p) for p in (BASE, CLOSURE, OVERLAY)],
            evaluation_sources={path.name: digest(path) for path, _ in panels},
            play_ms=args.play_ms,
            discovery_seeds=sorted(discovery),
            natural_cases=len(natural),
            atlas_positive_cases=len(screened) - len(examples),
            examples=len(examples),
            graft=graft_receipt,
            source_route=moves,
            outcomes=screened,
        ),
    )


if __name__ == "__main__":
    main()
