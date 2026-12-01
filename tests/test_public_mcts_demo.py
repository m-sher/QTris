from contextlib import contextmanager
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from qtris.cli.demo import main


def test_public_mcts_cli_routes_to_observation_only_demo(monkeypatch):
    opened = []
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    for name in (
        "OPENBLAS_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(
        sys.modules, "qtris.demo.survival_first", SimpleNamespace(main=opened.append)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo",
            "--controller",
            "public-mcts",
            "--checkpoint",
            "pretrained",
            "--num-simulations",
            "128",
            "--leaves-per-round",
            "8",
        ],
    )
    main()
    (args,) = opened
    assert args.controller == "public-mcts"
    assert args.checkpoint == Path("pretrained")
    assert (args.mode, args.garbage_chance) == ("single", 0.0)
    assert (args.num_simulations, args.leaves_per_round) == (128, 8)
    assert os.environ["OMP_NUM_THREADS"] == "3"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["TF_NUM_INTRAOP_THREADS"] == "2"
    assert os.environ["TF_NUM_INTEROP_THREADS"] == "1"


@pytest.mark.parametrize(
    "extra",
    [
        ["--garbage-traces", "traces"],
        ["--mode", "1v1"],
        ["--four-wide"],
    ],
)
def test_public_mcts_cli_rejects_unsupported_play(monkeypatch, capsys, extra):
    monkeypatch.setattr(
        sys,
        "argv",
        ["demo", "--controller", "public-mcts", "--checkpoint", "model", *extra],
    )
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "requires standard solo play" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra,cap",
    [
        ([], 512),
        (["--pc10-planner"], None),
        (["--pc10-planner", "closed2649"], None),
        (["--pc10-planner", "wildcard197-guarded"], None),
    ],
)
def test_public_demo_accepts_simulated_garbage(monkeypatch, extra, cap):
    from qtris.survival import live_pc10, live_wildcard197

    opened = []
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.delenv("TF_NUM_INTRAOP_THREADS", raising=False)
    monkeypatch.setattr(live_pc10, "require_checkout", lambda: Path("required"))
    monkeypatch.setattr(
        live_wildcard197, "require_wildcard_checkout", lambda: Path("required")
    )
    monkeypatch.setitem(
        sys.modules, "qtris.demo.survival_first", SimpleNamespace(main=opened.append)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo",
            "--controller",
            "public-mcts",
            "--checkpoint",
            "model",
            "--garbage-chance",
            "0.15",
            *extra,
        ],
    )
    main()
    assert (opened[0].garbage_chance, opened[0].max_game_steps) == (0.15, cap)
    threads = "1" if "wildcard197-guarded" in extra else "2"
    assert os.environ["TF_NUM_INTRAOP_THREADS"] == threads


def test_default_demo_cli_keeps_original_garbage(monkeypatch):
    opened = []
    monkeypatch.setitem(
        sys.modules, "qtris.demo.placement", SimpleNamespace(main=opened.append)
    )
    monkeypatch.setattr(sys, "argv", ["demo"])
    main()
    (args,) = opened
    assert (args.controller, args.garbage_chance) == ("mcts", 0.15)
    assert args.max_game_steps == 512 and not args.pc10_planner


@pytest.mark.parametrize("cap", [None, 20])
def test_pc10_cli_routes_to_public_solo_with_a_genuine_cap(monkeypatch, cap):
    from qtris.survival import live_pc10

    opened = []
    monkeypatch.setattr(live_pc10, "require_checkout", lambda: Path("required"))
    monkeypatch.setitem(
        sys.modules, "qtris.demo.survival_first", SimpleNamespace(main=opened.append)
    )
    argv = [
        "demo",
        "--controller",
        "public-mcts",
        "--pc10-planner",
        "--checkpoint",
        "model",
    ]
    if cap is not None:
        argv.extend(("--max-game-steps", str(cap)))
    monkeypatch.setattr(sys, "argv", argv)
    main()
    (args,) = opened
    assert args.pc10_planner and args.max_game_steps == cap
    assert (args.mode, args.garbage_chance) == ("single", 0.0)


def test_pc10_cli_reports_missing_checkout_assets(monkeypatch, capsys):
    from qtris.survival import live_pc10

    def missing():
        raise FileNotFoundError("PC10 planner assets missing: exact graph")

    monkeypatch.setattr(live_pc10, "require_checkout", missing)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo",
            "--controller",
            "public-mcts",
            "--checkpoint",
            "model",
            "--pc10-planner",
        ],
    )
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "PC10 planner assets missing: exact graph" in capsys.readouterr().err


def test_pc10_cli_rejects_other_controllers(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["demo", "--pc10-planner"])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "requires --controller public-mcts" in capsys.readouterr().err


def test_pc10_native_cache_rebuilds_for_new_source(monkeypatch, tmp_path):
    from qtris.survival import live_pc10

    calls = []

    def compile_once(argv, **kwargs):
        assert argv[:5] == ["g++", "-std=c++17", "-O3", "-shared", "-fPIC"]
        assert kwargs["check"] and not kwargs.get("shell")
        candidate = Path(argv[-1])
        assert candidate.is_relative_to(tmp_path)
        candidate.write_bytes(b"compiled fixture")
        calls.append(argv)

    monkeypatch.setattr(live_pc10.subprocess, "run", compile_once)
    source = tmp_path / "bellman.cpp"
    source.write_text("first source")
    first = live_pc10.native_library(source, tmp_path / "cache")
    assert live_pc10.native_library(source, tmp_path / "cache") == first
    source.write_text("changed source")
    second = live_pc10.native_library(source, tmp_path / "cache")
    assert first != second and second.is_file()
    assert len(calls) == 2

    header = tmp_path / "planner.h"
    header.write_text("v1")
    with_header = live_pc10.native_library(
        source, tmp_path / "cache", headers=(header,)
    )
    header.write_text("v2")
    assert with_header != live_pc10.native_library(
        source, tmp_path / "cache", headers=(header,)
    )


def test_wildcard_native_cache_publishes_once_per_source(monkeypatch, tmp_path):
    from qtris.survival import live_wildcard197 as profile

    source = tmp_path / "source"
    source.write_text("first")
    monkeypatch.setattr(profile, "_native_sources", lambda _: (source,))
    builds = []

    def build(diagnostics, temporary, output):
        assert diagnostics == tmp_path
        assert output.parent == temporary
        builds.append(source.read_text())
        for name in profile._NATIVE_FILES:
            (output / name).write_text(builds[-1])

    monkeypatch.setattr(profile, "_build_native", build)
    cache = tmp_path / "cache"
    with ThreadPoolExecutor(2) as workers:
        args = [(tmp_path, cache)] * 2
        a, b = workers.map(lambda pair: profile._native_cache(*pair), args)
    assert a == b and builds == ["first"]
    assert {p.name for p in a.iterdir()} == set(profile._NATIVE_FILES)
    (a / "compact3").unlink()
    assert profile._native_cache(tmp_path, cache) == a
    assert (a / "compact3").read_text() == "first"
    source.write_text("second")
    newer = profile._native_cache(tmp_path, cache)
    assert newer != a and builds == ["first", "first", "second"]
    assert (a / "indexed.so").read_text() == "first"
    assert (newer / "indexed.so").read_text() == "second"


@pytest.mark.parametrize("packet_limit,zero", [(None, True), (4, False)])
def test_wildcard_profile_reuses_live_fallback_and_injects_guard(
    monkeypatch, packet_limit, zero
):
    from qtris.survival import live_wildcard197 as profile

    calls = []
    checked, book, library, openings, finisher, fallback = (object() for _ in range(6))
    player = SimpleNamespace(
        reset=lambda: calls.append("reset"),
        close=lambda: calls.append("close"),
    )
    options = object()

    @contextmanager
    def host(checkpoint, **actual):
        assert checkpoint == Path("checkpoints/latest")
        assert actual == dict(
            planner="closed2649",
            cpuct=1.5,
            known_zero_garbage=zero,
            single_packet_limit=packet_limit,
            cap=12,
        )
        calls.append("host")
        yield SimpleNamespace(fallback=fallback, args=options)
        calls.append("host_close")

    def open_book(actual_fallback, graph, native, args, table, *, finish_solver):
        assert (actual_fallback, graph, native, args, table, finish_solver) == (
            fallback,
            book,
            library,
            options,
            openings,
            finisher,
        )
        return player

    monkeypatch.setattr(profile, "require_wildcard_checkout", lambda: checked)
    monkeypatch.setattr(profile, "_native_cache", lambda *_: Path("fixture"))
    monkeypatch.setattr(
        profile,
        "_load_profile",
        lambda *_: (open_book, book, library, openings, finisher),
    )
    monkeypatch.setattr(profile.live_pc10, "open_live_pc10", host)
    with profile.open_live_wildcard197(
        Path("checkpoints/latest"),
        cap=12,
        known_zero_garbage=zero,
        single_packet_limit=packet_limit,
    ) as actual:
        assert actual is player
    assert calls == ["host", "reset", "close", "host_close"]


@pytest.mark.parametrize(
    "planner,packet_limit,search_pending,known_zero,visible_rescue",
    [
        ("reference", None, False, True, False),
        ("closed2649", 4, True, False, False),
        ("closed2649", None, False, False, False),
        ("closed2649", None, False, True, True),
    ],
)
def test_live_pc10_open_preserves_measured_profile_and_resets(
    monkeypatch, planner, packet_limit, search_pending, known_zero, visible_rescue
):
    from qtris import survival
    from qtris.survival import live_pc10

    calls = []
    builds = []
    book, native, table = object(), object(), object()
    cfg = SimpleNamespace(total_attack_credit=False)
    fixed = SimpleNamespace(searcher=SimpleNamespace(cfg=cfg))
    fallback = SimpleNamespace(close=lambda: calls.append("fallback_close"))
    player = SimpleNamespace(
        reset=lambda: calls.append("reset"), close=lambda: calls.append("player_close")
    )

    def hybrid(actual_fallback, graph, library, options, openings):
        assert (actual_fallback, graph, library, openings) == (
            fallback,
            book,
            native,
            table,
        )
        assert options.fallback_finish and options.prefetch_forced_exit
        assert options.warm_credit_target == 12
        assert options.visible_survival_library == (
            Path("visible_survival.so") if visible_rescue else None
        )
        calls.append((options.steps, options.decision_ms, options.planner_ms))
        return player

    def make_fixed(path, sims, leaves, device, cpuct):
        calls.append((path, sims, leaves, device, cpuct))
        return fixed

    def make_fallback(
        actual,
        search_budget_ms,
        *,
        single_packet_limit,
        search_pending_packets,
        emergency_surge,
    ):
        assert (
            single_packet_limit == packet_limit
            and search_pending_packets == search_pending
        )
        assert not emergency_surge
        assert actual is fixed and cfg.total_attack_credit and cfg.pc_prior_bonus == 0
        calls.append(search_budget_ms)
        return fallback

    @contextmanager
    def freeze():
        calls.append("freeze")
        yield

    api = SimpleNamespace(
        tf=SimpleNamespace(config=SimpleNamespace(list_physical_devices=lambda _: [1])),
        PublicMCTSController=make_fixed,
        anytime_from_fixed=make_fallback,
        freeze_warm_heap=freeze,
    )
    monkeypatch.setattr(survival, "public_mcts", api, raising=False)
    monkeypatch.setattr(live_pc10, "require_checkout", lambda: Path("fixtures"))
    monkeypatch.setattr(
        live_pc10, "_load_planner", lambda _, selected: (hybrid, book, native, table)
    )

    def build(source, cache, *, units, headers):
        builds.append(source.name)
        assert units[0].name == "pathfinder.c"
        assert "b2b_search.c" in [header.name for header in headers]
        return Path("visible_survival.so")

    monkeypatch.setattr(live_pc10, "native_library", build)
    with live_pc10.open_live_pc10(
        "model",
        planner=planner,
        single_packet_limit=packet_limit,
        known_zero_garbage=known_zero,
    ) as actual:
        assert actual is player
    assert builds == (["visible_survival.c"] if visible_rescue else [])
    assert calls == [
        ("model", 256, 16, "/GPU:0", None),
        88,
        (None, 94, 82),
        "reset",
        "freeze",
        "player_close",
        "fallback_close",
    ]


def test_live_pc10_rejects_conflicting_zero_garbage_profile():
    from qtris.survival import live_pc10

    with pytest.raises(ValueError, match="zero-garbage"):
        with live_pc10.open_live_pc10(
            "model",
            planner="closed2649",
            single_packet_limit=4,
            known_zero_garbage=True,
        ):
            pytest.fail("Incompatible pressure and rescue profiles started")


@pytest.mark.parametrize("max_holes,expected", [(37, 37), (None, 400)])
def test_visible_survival_requires_known_zero_pressure_root(
    monkeypatch, max_holes, expected
):
    from time import perf_counter

    import numpy as np

    from qtris.survival import visible_rescue

    calls = []

    def query(*args):
        calls.append(args[5])
        return 0

    monkeypatch.setattr(
        visible_rescue.ctypes,
        "CDLL",
        lambda _: SimpleNamespace(visible_survival_c=query),
    )
    guard = visible_rescue.VisibleSurvival(
        Path("visible_survival.so"), max_holes, cap=6
    )
    board = np.zeros((40, 10), dtype=bool)
    board[21, 0] = 1
    observation = SimpleNamespace(
        pending=1, pieces=(1, 2, 3, 4, 5, 6, 7), b2b=4, combo=-1
    )
    features = SimpleNamespace(board=board, known=np.ones_like(board))
    position = SimpleNamespace(
        observation=observation, features=features, coverage_complete=True
    )

    deadline = perf_counter() + 1
    guard.plan.append(object())
    assert guard.decide(position, 1, deadline) is None
    assert not guard.plan
    observation.pending = 0
    features.known[0, 0] = False
    assert guard.decide(position, 1, deadline) is None
    features.known[0, 0] = True
    assert guard.decide(position, 1, perf_counter()) is None
    assert guard.decide(position, 2, deadline) is None
    assert not calls
    assert guard.decide(position, 1, deadline) is None
    assert calls == [expected] and guard.events[0]["status"] == 0


def _pc10_diagnostic(monkeypatch):
    from qtris.survival import live_pc10

    try:
        diagnostics = live_pc10.require_checkout()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    monkeypatch.syspath_prepend(str(diagnostics))
    monkeypatch.setitem(
        sys.modules,
        "qtris.survival.controller",
        SimpleNamespace(Decision=object, _BUDGET=0.100, _OUTPUT_RESERVE=0.003),
    )
    return runpy.run_path(str(diagnostics / "public_mcts_closed_book.py"))


@pytest.mark.parametrize("guided", [False, True])
def test_pc10_guided_solver_only_replaces_the_short_finish(monkeypatch, guided):
    implementation = _pc10_diagnostic(monkeypatch)
    repair, alternate = object(), object()
    player = implementation["ClosedBookMCTS"](
        SimpleNamespace(reset=lambda: None),
        None,
        None,
        SimpleNamespace(fallback_finish=True),
        repair=repair,
        finish_solver=alternate if guided else None,
    )
    player.reset()
    assert player.repair is repair
    assert player.finish.solver is (alternate if guided else repair)


@pytest.mark.parametrize("target", [0, 12])
def test_pc10_prefetch_uses_only_the_forced_public_successor(monkeypatch, target):
    implementation = _pc10_diagnostic(monkeypatch)
    controller = implementation["ClosedBookMCTS"]
    calls = []
    packed = SimpleNamespace(
        book=SimpleNamespace(roots=(0,), done=lambda states: states == (1,))
    )
    args = SimpleNamespace(
        steps=None, nodes=100, prefetch_forced_exit=True, warm_credit_target=target
    )
    player = controller(None, packed, None, args)

    def observe(*state, **budget):
        calls.append((state, budget))
        return object(), {"stopped": "deadline"}

    player.prefetches = []
    player.planner = SimpleNamespace(decide=observe)
    observation = SimpleNamespace(pieces=(1, 3, 2, 3, 4, 5, 6), pending=0)
    position = SimpleNamespace(
        observation=observation,
        features=SimpleNamespace(known=SimpleNamespace(all=lambda: True)),
        bag_remainders=(1 << 6,),
    )
    action = SimpleNamespace(states=(1,), board=(), consumed=1, held=3)
    now = iter([4.010, 4.050])
    monkeypatch.setitem(
        controller._prefetch.__globals__, "perf_counter", lambda: next(now)
    )
    player._prefetch(position, action, [8, 0, 2, 6, 0], 70, 4.0, 4.088)
    assert calls == [
        (
            ((0,), (2, 3, 4, 5, 6, 7), 0, 3, 8, 0, target),
            {"deadline": 4.07, "nodes": 100},
        )
    ]
    assert player.prefetches[0]["budget_ms"] == pytest.approx(60)
    assert player.prefetches[0]["spent_ms"] == pytest.approx(40)
    assert player.prefetches[0]["stopped"] == "deadline"
    position.bag_remainders = (3,)
    player._prefetch(position, action, [8, 0, 2, 6, 0], 70, 4.0, 4.088)
    assert len(calls) == 1

    observation.b2b, observation.combo = 8, 0
    position.coverage_complete = True
    position.features.board = ()
    player.attempt, player.attempts, player.queries = None, [], []
    candidate = SimpleNamespace(keys=(10,))
    first = SimpleNamespace(states=(2,), board=(15,), consumed=1, held=3)

    def warm_root(*state, **budget):
        assert state[-1] == target
        return first, {"completed_suffixes": 10, "target_suffixes": 1}

    player.planner = SimpleNamespace(decide=warm_root)
    code = controller._plan.__globals__
    monkeypatch.setitem(code, "board_word", lambda board: board)
    monkeypatch.setitem(code, "exact_action", lambda *_: (candidate, [8, -1, 0, 0, 0]))
    monkeypatch.setitem(code, "perf_counter", lambda: 4.02)
    chosen = player._plan(position, 71, 4.08)
    assert chosen[:2] == (candidate, "pc_book_warm")
    assert player.attempt.mature and player.attempt.target == target
    assert player.queries[0]["mature"] and player.queries[0]["target"] == target


@pytest.mark.parametrize("stopped", [None, "deadline"])
def test_pc10_repair_requires_proved_no_completion_and_rechecks_state(
    monkeypatch, stopped
):
    implementation = _pc10_diagnostic(monkeypatch)
    controller, attempt_type = (
        implementation["ClosedBookMCTS"],
        implementation["Attempt"],
    )
    board = (15, 15, 15, 15)
    packed = SimpleNamespace(book=SimpleNamespace(nodes=((0, ()), (4, board))))
    args = SimpleNamespace(steps=20, nodes=100)
    calls = []
    full = [(0,) * (35 - i) + (15,) * (5 + i) for i in range(5)]
    steps = [
        SimpleNamespace(
            keys=(10,), board=rows, hold=7, bank=4, combo=-1, lines=0, attack=0
        )
        for rows in full
    ]
    steps.append(
        SimpleNamespace(
            keys=(10,), board=(0,) * 40, hold=7, bank=5, combo=0, lines=4, attack=6
        )
    )

    def solve(board_arg, visible, hold, bank, combo, **budget):
        calls.append((board_arg, visible, hold, bank, combo, budget))
        return SimpleNamespace(
            plan=SimpleNamespace(steps=steps, credit=7),
            status="certified",
            milliseconds=1,
            nodes=100,
            best_credit=7,
        )

    player = controller(None, packed, None, args, repair=SimpleNamespace(solve=solve))
    player.attempt = attempt_type(
        1, 1, 4, 12, True, {}, (1,), board=board, hold=7, bank=4, proposals=[None] * 4
    )
    player.queries, player.repairs, player.counts = [], [], Counter()
    player.planner = SimpleNamespace(
        decide=lambda *a, **k: (None, dict(stopped=stopped, completed_suffixes=0))
    )
    position = SimpleNamespace(
        observation=SimpleNamespace(
            pieces=(1, 7, 2, 3, 4, 5, 6), b2b=4, combo=-1, pending=0
        ),
        coverage_complete=True,
        bag_remainders=(64,),
        features=SimpleNamespace(board=board, known=SimpleNamespace(all=lambda: True)),
    )
    code = controller._plan.__globals__
    monkeypatch.setitem(code, "board_word", lambda board: board)
    monkeypatch.setitem(
        code, "exact_action", lambda _position, action, effect: (action, effect)
    )
    monkeypatch.setitem(code, "perf_counter", lambda: 4.02)
    chosen = player._plan(position, 5, 4.082)
    if stopped:
        assert chosen is None and not calls and player.attempt is None
        return
    assert chosen[1] == "pc_repair"
    assert calls == [
        (
            board,
            (1, 2, 3, 4, 5, 6),
            7,
            4,
            -1,
            dict(locks=6, deadline=4.082, min_credit=0, max_nodes=1_000_000),
        )
    ]
    assert player.repairs[0]["admitted"] and player.repairs[0]["sunk_locks"] == 4
    assert player._plan(position, 6, 4.082) is None
    assert player.attempt is None and player.counts["off_book_observation"] == 1


@pytest.mark.parametrize("stopped", [None, "deadline"])
def test_pc10_salvage_preserves_graph_until_handoff(monkeypatch, stopped):
    implementation = _pc10_diagnostic(monkeypatch)
    controller, attempt_type, action_type = (
        implementation[key] for key in ("ClosedBookMCTS", "Attempt", "Action")
    )
    before, after = (15, 15, 15, 15), (15, 15, 15)
    graph = SimpleNamespace(
        nodes=((0, ()), (4, before), (5, after)), done=lambda _: False
    )
    player = controller(
        None,
        SimpleNamespace(book=graph),
        None,
        SimpleNamespace(steps=20, nodes=101),
        repair=object(),
    )
    attempt = attempt_type(
        1, 1, 5, 12, True, {}, (1,), board=before, hold=7, bank=5, proposals=[None] * 4
    )
    player.attempt, player.attempts = attempt, [attempt]
    player.queries, player.salvages, player.counts = [], [], Counter()
    player.planner = SimpleNamespace(
        decide=lambda *a, **k: (None, dict(stopped=stopped, completed_suffixes=0))
    )
    calls = []
    action = action_type((2,), after, (10,), 7, 1, 1, 1)

    def choose(states, visible, remainder, hold, bank, combo, **budget):
        calls.append((states, visible, remainder, hold, bank, combo, budget))
        if states == (1,):
            return action, dict(stopped=None, completed_suffixes=0, expected_utility=2)
        return None, dict(stopped=None, completed_suffixes=0, expected_utility=0)

    player.salvage = SimpleNamespace(decide=choose)
    position = SimpleNamespace(
        observation=SimpleNamespace(
            pieces=(1, 7, 2, 3, 4, 5, 6), b2b=5, combo=-1, pending=0
        ),
        coverage_complete=True,
        bag_remainders=(64,),
        features=SimpleNamespace(board=before, known=SimpleNamespace(all=lambda: True)),
    )
    code = controller._plan.__globals__
    monkeypatch.setitem(code, "board_word", lambda board: board)
    monkeypatch.setitem(
        code, "exact_action", lambda _position, action: (action, [6, 0, 1, 3, 0])
    )
    monkeypatch.setitem(code, "perf_counter", lambda: 4.02)
    monkeypatch.setattr(
        player, "_try_repair", lambda *_: calls.append("repair_no_plan")
    )
    chosen = player._plan(position, 5, 4.082)
    if stopped:
        assert not calls and chosen is None
        return
    assert calls[0] == "repair_no_plan"
    assert calls[1] == (
        (1,),
        (1, 2, 3, 4, 5, 6),
        64,
        7,
        5,
        -1,
        dict(deadline=4.082, nodes=101),
    )
    assert chosen[1] == "pc_book_salvage"
    assert player.attempt.states == (2,) and player.attempt.salvage_start == 5
    position.features.board = after
    position.observation.pieces = (2, 7, 3, 4, 5, 6, 7)
    position.observation.b2b, position.observation.combo = 6, 0
    position.bag_remainders = (0,)
    assert player._plan(position, 6, 4.082) is None
    assert calls[2][0:6] == ((2,), (2, 3, 4, 5, 6, 7), 0, 7, 6, 0)
    assert player.attempt is None and attempt.status == "salvage_handoff"
    assert len(attempt.proposals) == 5


@pytest.mark.parametrize(
    "gpu, settings, ms, bonus",
    [
        (False, {}, 72.0, 0.0),
        (True, {"search_budget_ms": 88.0, "pc_prior_bonus": 2.0}, 88.0, 2.0),
    ],
)
def test_public_mcts_open_uses_live_profile(monkeypatch, gpu, settings, ms, bonus):
    from qtris.survival import public_mcts

    calls = []
    config = SimpleNamespace(total_attack_credit=False)
    fixed = SimpleNamespace(searcher=SimpleNamespace(cfg=config))
    player = SimpleNamespace(close=lambda: calls.append("close"))

    def init(path, sims, leaves, device, *, cpuct):
        calls.append((path, sims, leaves, device, cpuct))
        return fixed

    def anytime(controller, search_budget_ms, *, single_packet_limit):
        assert single_packet_limit is None
        assert controller is fixed
        assert controller.searcher.cfg.total_attack_credit
        assert controller.searcher.cfg.pc_prior_bonus == bonus
        calls.append(search_budget_ms)
        return player

    @contextmanager
    def freeze():
        calls.append("freeze")
        yield
        calls.append("unfreeze")

    monkeypatch.setattr(
        public_mcts.tf.config,
        "list_physical_devices",
        lambda kind: [object()] if gpu else [],
    )
    monkeypatch.setattr(public_mcts, "PublicMCTSController", init)
    monkeypatch.setattr(public_mcts, "anytime_from_fixed", anytime)
    monkeypatch.setattr(public_mcts, "freeze_warm_heap", freeze)
    with public_mcts.open_public_mcts("checkpoint", **settings) as actual:
        assert actual is player
    device = "/GPU:0" if gpu else "/CPU:0"
    assert calls == [
        ("checkpoint", 128, 8, device, None),
        ms,
        "freeze",
        "unfreeze",
        "close",
    ]


def test_public_mcts_position_uses_a_compatible_hypothetical_bag():
    import numpy as np

    from qtris.survival.public_mcts import public_root

    board = np.zeros((40, 10), dtype=bool)
    public = SimpleNamespace(pieces=(1, 0, 2, 3, 4, 5, 6), b2b=4, combo=-1, pending=0)
    position = SimpleNamespace(
        features=SimpleNamespace(board=board, known=np.ones_like(board)),
        observation=public,
        bag_remainders=(1 << 6,),
        history=(np.array(public.pieces),),
    )
    left = public_root(position, 50)
    right = public_root(position, 50)
    assert left._board is board and [value.value for value in left._queue] == [
        2,
        3,
        4,
        5,
        6,
    ]
    assert [value.value for value in left._next_bag] == [7]
    assert left._tetrio_rng._t == right._tetrio_rng._t
    assert not left._garbage_queue
    public.pending = 1
    with pytest.raises(ValueError, match="zero-pending"):
        public_root(position, 50)


def test_public_root_prior_centers_only_executable_keeps_and_maps_native_slots():
    import numpy as np

    from qtris.survival.public_mcts import map_root_prior, public_prior_offsets

    position = SimpleNamespace(
        observation=SimpleNamespace(pieces=(1, 2, 3, 4, 5, 6, 7)),
        candidates=tuple(
            SimpleNamespace(
                is_hold=False,
                is_keep=column != 2,
                possibly_dies=column == 3,
                placement=(0, column, 38, 0),
            )
            for column in range(4)
        ),
    )
    offsets = public_prior_offsets(position, lambda _: [3, 1, 60, 90], 0.5)
    np.testing.assert_array_equal(offsets, [0.5, -0.5, 0, 0])
    assert public_prior_offsets(position, lambda _: None, 1) is None
    assert public_prior_offsets(position, None, 1) is None

    descriptors = np.asarray([[[0, 0, column, 38, 0] for column in [1, 0, 2, 3, 4]]])
    native = np.asarray([[11, 12, 13, 14, 15]], np.float32)
    adjust = map_root_prior(position, {(1, 0): (0, ((0, 0),))}, offsets)
    adjusted = adjust(native, np.array([[True, True, True, True, False]]), descriptors)
    np.testing.assert_array_equal(adjusted, [[10.5, 12.5, 13, 14, 15]])
    np.testing.assert_array_equal(native, [[11, 12, 13, 14, 15]])
