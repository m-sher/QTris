"""Check recurring single-gap wells on complete and fatal zero-garbage traces."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from chain_audit import FULL, PIECES, landing, shapes_and_kicks
from public_pressure_verify import holes
from terminal_index_benchmark import digest
from visible_survival_audit import (
    Native,
    core,
    place,
    real_replay,
    root,
    scalar_locks,
    scalar_proof,
)


D = Path(__file__).resolve().parents[1]
PANEL_GROUPS = {
    "prior_matched": (
        "paired_search_puct16.json",
        "public_finish_retile_closed2649_surplus_dev08.json",
        "live_fork_weighted_fresh512_08.json",
    ),
    "prior_completed": (
        "public_finish_retile_closed2649_dev08.json",
        "public_finish_retile_closed2649_rep08.json",
        "public_finish_retile_closed2649_long512_08.json",
        "live_fork_survival_confirm512_16.json",
        "live_terminal_finisher512_08.json.gz",
        "live_burst_wildcard197_512_08.json.gz",
        "live_tsd_union512_08.json.gz",
        "live_finish_polish512_08.json.gz",
    ),
    "challenged_repeats": (
        "high_stack_profile_pilot02_01.json",
        "live_fork_survival_1975973_selected_first01.json",
        "live_fork_survival_1975973_weighted_first01.json",
        "live_fork_survival_626294333_original01.json",
        "live_fork_survival_626294333_reverse01.json",
    ),
    "early_search": (
        "distilled_gpu_prior08.json",
        "distilled_mcts_row2_gpu08.json",
        "distilled_public_mcts_anytime_gpu08.json",
    ),
}
REVERSE = tuple(int(f"{n:010b}"[::-1], 2) for n in range(FULL + 1))
CASE = 426611062


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)


def pockets(board):
    """Find a cavity base and at least three consecutive rows sharing its gap."""
    found = {}
    for y in range(3, 40):
        base = board[y]
        if not base or base.bit_count() > 8:
            continue
        cap = board[y - 1]
        gap = FULL ^ cap
        if gap.bit_count() != 1 or base & gap or board[y - 3 : y] != [cap] * 3:
            continue
        k = y - 3
        while k and board[k - 1] == cap:
            k -= 1
        found[39 - y, gap.bit_length() - 1] = (
            y - k,
            base,
            sum(bool(b & gap) for b in board[:k]),
        )
    return found


def height(board):
    return 40 - next((y for y, row in enumerate(board) if row), 40)


def trace_geometry(game):
    open_spans, spans = {}, []
    stock = 0
    locks = game["trajectory"]
    for i, event in enumerate(locks, 1):
        board = event["board"]
        assert len(board) == 40 and all(0 <= n <= FULL for n in board)
        bank, _, lines, _, died = event["effect"]
        now = sum(row.bit_count() for row in board)
        assert now == stock + 4 - 10 * lines and not (died and i < len(locks))
        stock = now
        shapes = pockets(board)
        assert pockets([REVERSE[n] for n in board]) == {
            (below, 9 - x): (depth, REVERSE[base], above)
            for (below, x), (depth, base, above) in shapes.items()
        }
        spans.extend(open_spans.pop(k) for k in open_spans.keys() - shapes.keys())
        for (below, x), (depth, base, blockers) in shapes.items():
            if (below, x) not in open_spans:
                if bank < 4:
                    continue
                open_spans[below, x] = dict(
                    start=i,
                    base_above_floor=below,
                    column=x,
                    start_base=base,
                    start_depth=depth,
                    start_height=height(board),
                    start_blockers=blockers,
                    depth=depth,
                    end=i,
                )
            span = open_spans[below, x]
            span["end"] = i
            span["depth"] = max(span["depth"], depth)
    spans.extend(open_spans.values())
    spans.sort(key=lambda s: (s["start"], s["base_above_floor"], s["column"]))
    assert bool(locks[-1]["effect"][-1]) == game["own_death"]
    status = "death" if game["own_death"] else "censored" if game["censored"] else "cap"
    return dict(seed=game["seed"], locks=len(locks), outcome=status, pockets=spans)


def all_arms(data):
    return {
        arm: games
        for arm, games in data.items()
        if isinstance(games, list)
        and games
        and isinstance(games[0], dict)
        and "trajectory" in games[0]
    }


def frozen_exclusions(plan):
    seeds = set()
    for name, expected in plan["excluded"].items():
        path = D / name
        assert digest(path) == expected
        data = load(path)
        for field in ("seeds", "train_seeds", "validation_seeds"):
            seeds.update(data.get(field, ()))
        seeds.update(r["seed"] for r in data.get("roots", ()) if "seed" in r)
    for name in (
        "burst_discovery_overlay01.json.gz",
        "burst_depth4_catalog197_01.json.gz",
    ):
        seeds.update(load(D / "pc_patterns" / name)["seeds"])
    assert len(seeds) == plan["excluded_seeds"]
    return seeds


def recount(rows):
    total = Counter()
    for row in rows:
        outcome = row["outcome"]
        spans = row["pockets"]
        floor = [s for s in spans if not s["base_above_floor"]]
        total[outcome] += 1
        for name, subset in (("floor", floor), ("any", spans)):
            for n in (1, 16, 32, 48):
                total[f"{outcome}/{name}/{n}"] += any(
                    s["end"] - s["start"] + 1 >= n for s in subset
                )
            total[f"{outcome}/{name}/terminal"] += any(
                s["end"] == row["locks"] for s in subset
            )
    return dict(total)


def died_on(board):
    return dict(
        spawn=[board[17] & 56, board[18] & 120],
        height=height(board),
        holes=holes(board),
    )


def check_game(game, rules, env):
    keys = [e["keys"] for e in game["trajectory"]]
    valid = real_replay(game, len(keys), (), rules, env, legal=False)
    assert not valid
    return len(keys)


def matched(case, known, rules, env, library):
    native = Native(library)
    game = case["physical"]
    trace = game["trajectory"]
    assert game["seed"] == CASE and game["own_death"] and len(trace) == 228
    start = next(
        i
        for i, e in enumerate(trace)
        if e["decision_reason"] == "visible_survival_rescue"
    )
    assert start == 221
    replayed = real_replay(
        game, start, [e["keys"] for e in trace[start:]], rules, env, legal=False
    )
    assert sum(e["effect"][3] for e in trace) == game["realized_attack"]
    assert game["terminal_bank"] == trace[-1]["effect"][0]
    assert game["cashable_terminal_surge_potential"] == 0
    assert all(
        s["effect"] == e["effect"] and s["hold"] == e["pieces_after"][1]
        for s, e in zip(replayed, trace[start:], strict=True)
    )
    assert [e["decision_reason"] for e in trace[start:]] == [
        "visible_survival_rescue"
    ] * 6 + ["forced_loss"]
    assert [s["break_bank"] for s in replayed] == [True] + [False] * 6
    last = died_on(replayed[-1]["board"])
    assert any(last["spawn"]) and last["height"] < 35 and last["holes"] <= 50
    saved_queries = {r["lock"]: r for r in game["book"]["visible_survival_queries"]}
    rerun = {
        i: native.run(*root(game, i - 1), ms=450, cap=3_000_000)
        for i in (220, 221, 222)
    }
    assert [rerun[i]["status"] for i in rerun] == [0, 0, 2]
    assert rerun[222]["nodes"] == saved_queries[222]["nodes"]
    boards, effects, keys, holds = rerun[222].pop("route")
    route = [s["keys"] for s in trace[start:-1]]
    assert (boards, effects, keys, holds) == (
        [s["board"] for s in replayed[:-1]],
        [s["effect"] for s in replayed[:-1]],
        route,
        [s["hold"] for s in replayed[:-1]],
    )
    proof = scalar_proof(native, *root(game, start), rules)
    assert proof["keep_first"] is None and proof["one_immediate_break"] is not None
    assert [tuple(s[: s.index(10) + 1]) for s in route] == list(
        proof["one_immediate_break"]
    )

    board, raw, hold, bank, combo = root(game, len(trace) - 1)
    final_classes = []
    for swap, piece in ((False, raw[0]), (True, hold)):
        moves = scalar_locks(board, piece, swap, rules)
        assert set(moves) == native.locks(board, piece, swap, rules)
        for (cells, spin), key in moves.items():
            after, effect = place(board, cells, spin, bank, combo)
            result = died_on(after)
            assert any(result["spawn"]) and result["holes"] <= 50
            final_classes.append(
                dict(
                    keys=key, piece=PIECES[piece], spin=spin, lines=effect[2], **result
                )
            )

    bottom, closing_clears = [], {}
    for i, e in enumerate(trace, 1):
        before = trace[i - 2]["board"] if i > 1 else [0] * 40
        active, hand, preview = e["pieces_before"][:3]
        swap = e["keys"][0] == 1
        piece = (hand or preview) if swap else active
        keys = e["keys"][: e["keys"].index(10) + 1]
        _, cells = landing(before, piece, keys[int(swap) :], rules)
        filled = before.copy()
        for y, x in cells:
            filled[y] |= 1 << x
        cleared = [y for y, row in enumerate(filled) if row == FULL]
        assert len(cleared) == e["effect"][2]
        if 39 in cleared:
            bottom.append(i)
        if i > start:
            closing_clears[i] = cleared
    assert max(bottom) < known["first_persistent_after"]
    comparisons = {}
    for arm in ("archived", "guarded"):
        g = case[arm]
        assert g["seed"] == CASE and not g["own_death"] and not g["censored"]
        first = next(
            i
            for i, (a, b) in enumerate(zip(trace, g["trajectory"]), 1)
            if any(a[k] != b[k] for k in ("board", "pieces_after", "effect"))
        )
        comparisons[arm] = dict(
            first_difference=first,
            first_reasons=[
                trace[first - 1]["decision_reason"],
                g["trajectory"][first - 1]["decision_reason"],
            ],
            core_keys=check_game(g, rules, env),
            generated=g["realized_attack"],
            bank=g["terminal_bank"],
            locked=g["locks"],
        )
    return dict(
        seed=CASE,
        realized=game["realized_attack"],
        productive=game["productive_attack"],
        surge=game["surge_bonus"],
        terminal_bank=game["terminal_bank"],
        paid_terminal_bank=game["cashable_terminal_surge_potential"],
        last=last,
        last_floor_clear=max(bottom),
        last_empty=max(i for i, e in enumerate(trace, 1) if not any(e["board"])),
        rescue=[
            dict(
                lock=i,
                keys=e["keys"],
                active=e["pieces_before"][0],
                hand=e["pieces_before"][1],
                after_hand=r["hold"],
                effect=r["effect"],
                cleared_rows=closing_clears[i],
                height=r["height"],
                holes=r["holes"],
            )
            for i, e, r in zip(
                range(start + 1, len(trace) + 1), trace[start:], replayed, strict=True
            )
        ],
        final_classes=final_classes,
        proof=proof,
        reruns=rerun,
        live_queries={i: saved_queries[i] for i in rerun},
        comparisons=comparisons,
    )


def main():
    p = ArgumentParser(description=__doc__)
    for option in ("confirmation", "plan", "library", "output"):
        p.add_argument(option, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    frozen, confirmed = load(args.plan), load(args.confirmation)
    assert confirmed["plan_sha256"] == digest(args.plan) and len(frozen["seeds"]) == 16
    assert frozen["seeds"] == [
        int.from_bytes(sha256(f"{frozen['domain']}/{i}".encode()).digest()[:8], "big")
        % 2147483646
        + 1
        for i in range(16)
    ]
    excluded = frozen_exclusions(frozen)
    assert set(frozen["seeds"]).isdisjoint(excluded)
    assert (
        confirmed["seeds"] == frozen["seeds"] and confirmed["order"] == frozen["order"]
    )
    assert confirmed["arms"] == frozen["arms"]
    for arm in confirmed["arms"]:
        assert [g["seed"] for g in confirmed[arm]] == frozen["seeds"]

    rules, env = shapes_and_kicks(), core()
    report = dict(
        sources={},
        groups={},
        confirmation_plan=digest(args.plan),
        excluded_seeds=len(excluded),
        library=digest(args.library),
    )
    prior_seeds = set()
    seen_deaths = {}
    for group, sources in {
        **PANEL_GROUPS,
        "confirmation": (args.confirmation,),
    }.items():
        rows = []
        for path in map(lambda n: D / n if isinstance(n, str) else n, sources):
            data = load(path)
            assert data.get("pressure_chance", 0) == 0
            arms = all_arms(data)
            assert arms and len({len(games) for games in arms.values()}) == 1
            section = {}
            for arm, games in arms.items():
                assert len(games) == len({g["seed"] for g in games})
                section[arm] = []
                for game in games:
                    assert game["locks"] == len(game["trajectory"])
                    row = trace_geometry(game)
                    if row["outcome"] == "death":
                        trace = game["trajectory"]
                        identity = sha256(
                            json.dumps(
                                [row["seed"], [e["keys"] for e in trace]]
                            ).encode()
                        ).hexdigest()
                        if identity not in seen_deaths:
                            seen_deaths[identity] = check_game(game, rules, env)
                        row["core_keys"] = seen_deaths[identity]
                        row["terminal"] = died_on(trace[-1]["board"])
                        row["death_trace"] = identity
                    section[arm].append(row)
                    rows.append(row)
            report["sources"][path.name] = dict(sha256=digest(path), arms=section)
        seeds = {r["seed"] for r in rows}
        if group == "confirmation":
            assert seeds.isdisjoint(prior_seeds)
        else:
            prior_seeds.update(seeds)
        report["groups"][group] = dict(
            totals=recount(rows),
            seeds=sorted(seeds),
            death_seeds=sorted({r["seed"] for r in rows if r["outcome"] == "death"}),
        )
        print(group, len(seeds), report["groups"][group]["totals"], flush=True)

    deaths = [
        x
        for gs in report["sources"][args.confirmation.name]["arms"].values()
        for x in gs
        if x["outcome"] == "death"
    ]
    row = next(x for x in deaths if x["seed"] == CASE)
    earliest = min(
        s["start"]
        for s in row["pockets"]
        if not s["base_above_floor"] and s["end"] == row["locks"]
    )
    case = {
        arm: next(g for g in confirmed[arm] if g["seed"] == CASE)
        for arm in confirmed["arms"]
    }
    report["case"] = matched(
        case, dict(first_persistent_after=earliest), rules, env, args.library
    )
    report["distinct_death_keys"] = sum(seen_deaths.values())
    with args.output.open("xb") as dest:
        dest.write(
            gzip.compress(
                json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0
            )
        )


if __name__ == "__main__":
    main()
