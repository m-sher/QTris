"""Open the checkout's verified public PC10 hybrid for the solo demo."""

from contextlib import contextmanager
from functools import partial
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


_ROOT = Path(__file__).resolve().parents[3]
_DIAGNOSTICS = "docs/diagnostics/2026-11-29-total-app"
_HYBRID = "public_mcts_closed_book.py"
_BOOK = "retro_capture192_book.json"
_CLOSURE = "retro_closure_full01.json.gz"
_OPENINGS = "retro_public_reset5040_01.json.gz"
_SOURCE = "retro_bellman_native_v2.cpp"
_REPAIR = "column_pc_repair.c"
_SALVAGE = "retro_utility_native.cpp"
_CLOSED_OVERLAY = "retro_retile_closed2649_01.json.gz"


def require_checkout():
    """Locate the original inputs before opening any model or compiler."""
    if sys.platform != "linux":
        raise RuntimeError("The PC10 demo planner requires the Linux QTris checkout.")
    diagnostics = _ROOT / _DIAGNOSTICS
    patterns = diagnostics / "pc_patterns"
    expected = [
        diagnostics / _HYBRID,
        *(
            patterns / name
            for name in (_BOOK, _CLOSURE, _OPENINGS, _SOURCE, _REPAIR, _SALVAGE)
        ),
    ]
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "PC10 planner assets missing from the QTris checkout: " + ", ".join(missing)
        )
    return diagnostics


def native_library(source, cache, *, units=(), headers=()):
    """Compile a native planner once per architecture, configuration and input contents."""
    if source.suffix == ".c":
        compiler = "gcc"
        flags = ("-std=c99", "-O3", "-shared", "-fPIC", "-fopenmp")
        libraries = ("-lm",)
    else:
        compiler = "g++"
        flags = ("-std=c++17", "-O3", "-shared", "-fPIC")
        libraries = ()
    digest = sha256(" ".join((compiler, *flags, *libraries)).encode())
    for path in (source, *units, *headers):
        digest.update(path.name.encode())
        digest.update(sha256(path.read_bytes()).digest())
    directory = cache / f"{platform.machine()}-{digest.hexdigest()}"
    library = directory / (source.stem + ".so")
    if library.is_file():
        return library
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="compile-", dir=directory) as build:
        candidate = Path(build) / library.name
        try:
            subprocess.run(
                [
                    compiler,
                    *flags,
                    str(source),
                    *map(str, units),
                    *libraries,
                    "-o",
                    str(candidate),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"The PC10 planner needs {compiler} for its first launch."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"PC10 planner native build failed:\n{exc.stderr.strip()}"
            ) from exc
        candidate.replace(library)
    return library


def archived_repair(cache, digest):
    """Restore the verified x86-64 pressure-profile solver to the Linux build cache."""
    source = (
        _ROOT / "src/qtris/demo/pc10_native/column_pc_repair.x86_64-linux-gnu.so.gz"
    )
    raw = decompress(source.read_bytes())
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Archived PC10 repair differs from the evaluated solver")
    directory = cache / digest
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / "column_pc_repair.so"
    if not result.exists() or sha256(result.read_bytes()).hexdigest() != digest:
        with TemporaryDirectory(prefix="repair-", dir=directory) as stage:
            copy = Path(stage) / result.name
            copy.write_bytes(raw)
            copy.replace(result)
    return result


def _load_planner(diagnostics, planner="reference"):
    patterns = diagnostics / "pc_patterns"
    old_path = sys.path[:]
    try:
        sys.path[:0] = [str(diagnostics), str(patterns)]
        from column_pc_repair import ColumnPC
        from public_mcts_closed_book import ClosedBookMCTS, OpeningTable
        from retro_utility import NativeUtility, load_utility
        from retro_close import load_overlay
        from retro_merge import MergedBook
        from retro_warm import PackedBook, load_library

        if planner == "closed2649":
            from retro_transforms import load_transforms
    finally:
        sys.path[:] = old_path
    source = (patterns / _BOOK).read_bytes()
    book_sha = sha256(source).hexdigest()
    overlay = patterns / _CLOSURE
    book = MergedBook(json.loads(source))
    load_overlay(book, overlay, book_sha)
    closure_sha = sha256(overlay.read_bytes()).hexdigest()
    openings = OpeningTable(patterns / _OPENINGS, book, book_sha, closure_sha)
    cache = _ROOT / "build" / "pc10"
    engine = _ROOT / "tetrisenv" / "TetrisEnv"
    repair_build = dict(
        units=(engine / "pathfinder.c",),
        headers=tuple(
            engine / name for name in ("b2b_search.c", "lock_paths.h", "residuals.h")
        ),
    )
    if planner == "closed2649":
        receipt = json.loads(
            (diagnostics / "public_finish_retile_closed2649_dev08.json").read_bytes()
        )
        transforms = patterns / _CLOSED_OVERLAY
        original = tuple(book.nodes)
        if (
            sha256(transforms.read_bytes()).hexdigest()
            != receipt["boundary_overlay_sha256"]
        ):
            raise ValueError(
                "Closed2649 layout overlay differs from the evaluated graph"
            )
        load_transforms(book, transforms, book_sha, closure_sha)
        ids = {node: i for i, node in enumerate(book.nodes)}
        openings.remap([ids[node] for node in original])
        search_path = native_library(
            patterns / "retro_bellman_anytime.cpp", cache, headers=(patterns / _SOURCE,)
        )
        repair_path = (
            archived_repair(cache, receipt["repair_library_sha256"])
            if platform.machine() == "x86_64"
            else native_library(
                patterns / "column_pc_repair_strict.c", cache, **repair_build
            )
        )
    elif planner == "reference":
        search_path = native_library(patterns / _SOURCE, cache)
        repair_path = native_library(patterns / _REPAIR, cache, **repair_build)
    else:
        raise ValueError(f"Unknown PC10 planner {planner}")
    packed = PackedBook(book)
    library = load_library(search_path)
    repair = ColumnPC(repair_path)
    salvage = partial(
        NativeUtility,
        load_utility(native_library(patterns / _SALVAGE, cache)),
        packed,
        rate=1,
        bonus=0,
        cache_bits=19,
    )
    return (
        partial(ClosedBookMCTS, repair=repair, salvage_factory=salvage),
        packed,
        library,
        openings,
    )


@contextmanager
def open_live_pc10(
    checkpoint,
    *,
    cap=None,
    sims=None,
    leaves=None,
    cpuct=None,
    search_budget_ms=None,
    pc_prior_bonus=None,
    single_packet_limit=None,
    planner="reference",
    known_zero_garbage=False,
    protect_high_stack=False,
    polish_finish=False,
    emergency_surge=False,
):
    """Use the measured hybrid profile with an optional real episode cap."""
    if known_zero_garbage and single_packet_limit is not None:
        raise ValueError("A zero-garbage game cannot have incoming packets")
    if emergency_surge and (planner != "closed2649" or single_packet_limit != 4):
        raise ValueError(
            "Emergency surge requires closed2649 and uniform 1–4-row pressure"
        )
    if protect_high_stack and (not known_zero_garbage or planner != "closed2649"):
        raise ValueError(
            "High-stack protection requires known zero garbage and closed2649"
        )
    diagnostics = require_checkout()
    hybrid, packed, library, openings = _load_planner(diagnostics, planner)
    visible_survival = None
    if known_zero_garbage and planner == "closed2649":
        engine = _ROOT / "tetrisenv" / "TetrisEnv"
        visible_survival = native_library(
            diagnostics / "pc_patterns" / "visible_survival.c",
            _ROOT / "build" / "pc10",
            units=(engine / "pathfinder.c",),
            headers=tuple(
                engine / name
                for name in ("b2b_search.c", "lock_paths.h", "residuals.h")
            ),
        )
    from . import public_mcts

    device = (
        "/GPU:0" if public_mcts.tf.config.list_physical_devices("GPU") else "/CPU:0"
    )
    fixed = public_mcts.PublicMCTSController(
        checkpoint,
        256 if sims is None else sims,
        16 if leaves is None else leaves,
        device,
        cpuct=cpuct,
    )
    fixed.searcher.cfg.total_attack_credit = True
    fixed.searcher.cfg.pc_prior_bonus = (
        0.0 if pc_prior_bonus is None else pc_prior_bonus
    )
    fallback = public_mcts.anytime_from_fixed(
        fixed,
        search_budget_ms=88.0 if search_budget_ms is None else search_budget_ms,
        single_packet_limit=single_packet_limit,
        search_pending_packets=planner == "closed2649" and single_packet_limit == 4,
        emergency_surge=emergency_surge,
    )
    options = SimpleNamespace(
        steps=cap,
        nodes=750_000,
        cache_bits=19,
        decision_ms=94,
        planner_ms=82,
        prefetch_forced_exit=True,
        fallback_finish=True,
        polish_finish=polish_finish,
        warm_credit_target=12,
        anytime_book=planner == "closed2649",
        visible_survival_library=visible_survival,
        protect_high_stack=protect_high_stack,
    )
    player = hybrid(fallback, packed, library, options, openings)
    try:
        player.reset()
        with public_mcts.freeze_warm_heap():
            yield player
    finally:
        player.close()
        fallback.close()
