"""Open the guarded wildcard197 profile for the checkout's live demo."""

from contextlib import contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from threading import RLock

from . import live_pc10


PROFILE_NAME = "wildcard197-guarded"
_ROOT = Path(__file__).resolve().parents[3]
_BOOK_INPUTS = (
    "retro_retile_closed2649_01.json.gz",
    "terminal_tsd_pc2_prefix_atlas01.json.gz",
    "burst_discovery_overlay01.json.gz",
    "burst_depth4_catalog197_01.json.gz",
)
_PATTERN_INPUTS = (
    "build_terminal_index.py",
    "reverse_pc.cpp",
    "reverse_terminal_geometry.patch",
    "column_pc_repair_strict.c",
    "column_terminal_index.h",
    "column_terminal_index.patch",
    "column_terminal_folded.h",
    "column_terminal_prefix.h",
    "column_terminal_prefix.patch",
    "terminal_index_physical.c",
    "terminal_index_stream.cpp",
    "retro_bellman_anytime.cpp",
    "retro_bellman_native_v2.cpp",
    "retro_indexed_inventory.patch",
)
_BUILD_SCRIPTS = ("verify_burst_depth4_indexed.py", "burst_depth4_anytime_pilot.py")
_ENGINE_INPUTS = ("b2b_search.c", "pathfinder.c", "lock_paths.h", "residuals.h")
_INDEX_FILES = ("guarded.so", "compact2", "compact3", "compactwords2", "compactwords3")
_NATIVE_FILES = ("indexed.so", *_INDEX_FILES)
_LOAD_LOCK = RLock()
_FINISHERS = {}


def _native_sources(diagnostics):
    patterns = diagnostics / "pc_patterns"
    engine = _ROOT / "tetrisenv" / "TetrisEnv"
    return (
        *(patterns / name for name in _PATTERN_INPUTS),
        *(diagnostics / name for name in _BUILD_SCRIPTS),
        *(engine / name for name in _ENGINE_INPUTS),
    )


def require_wildcard_checkout():
    """Check the profile's canonical inputs before building or loading a model."""
    diagnostics = live_pc10.require_checkout()
    patterns = diagnostics / "pc_patterns"
    inputs = (
        *_native_sources(diagnostics),
        *(patterns / name for name in (*_BOOK_INPUTS, "terminal_index_benchmark.py")),
        diagnostics / "live_tsd_union.py",
    )
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{PROFILE_NAME} assets missing: " + ", ".join(missing))
    return diagnostics


@contextmanager
def _diagnostic_modules(diagnostics):
    with _LOAD_LOCK:
        original = sys.path[:]
        try:
            sys.path[:0] = [str(diagnostics), str(diagnostics / "pc_patterns")]
            yield
        finally:
            sys.path[:] = original


def _build_native(diagnostics, work, output):
    with _diagnostic_modules(diagnostics):
        from build_terminal_index import build
        from verify_burst_depth4_indexed import compile_indexed

        indexed, _ = compile_indexed(work / "bellman")
        terminal = work / "terminal"
        build(terminal, reference=True, physical_three=False)
    indexed.replace(output / "indexed.so")
    for name in _INDEX_FILES:
        (terminal / name).replace(output / name)


def _native_cache(diagnostics, cache):
    from fcntl import LOCK_EX, flock

    address = sha256(f"{PROFILE_NAME}/{platform.machine()}".encode())
    for path in (Path(__file__), *_native_sources(diagnostics)):
        address.update(path.name.encode())
        with path.open("rb") as stream:
            address.update(file_digest(stream, "sha256").digest())
    key = address.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    folder = cache / key
    with (cache / f"{key}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if all((folder / name).is_file() for name in _NATIVE_FILES):
            return folder
        with TemporaryDirectory(prefix=f"{PROFILE_NAME}-", dir=cache) as scratch:
            work = Path(scratch)
            output = work / "ready"
            output.mkdir()
            _build_native(diagnostics, work, output)
            if not all((output / name).is_file() for name in _NATIVE_FILES):
                raise RuntimeError(f"{PROFILE_NAME} native build did not complete")
            previous = work / "previous"
            if folder.exists():
                folder.replace(previous)
            try:
                output.replace(folder)
            except OSError:
                if previous.exists():
                    previous.replace(folder)
                raise
    return folder


def _load_profile(diagnostics, native):
    with _diagnostic_modules(diagnostics):
        from burst_depth4_anytime_pilot import BurstDepth4Overlay, allocate
        from column_pc_repair import ColumnPC
        from retro_warm import load_library
        from terminal_index_benchmark import install

        factory, packed, _, openings = allocate(BurstDepth4Overlay(), verify_cpu=True)
        if len(packed.book.nodes) != 218_965:
            raise ValueError(f"{PROFILE_NAME} book differs from the evaluated graph")
        if native not in _FINISHERS:
            guarded = native / "guarded.so"
            tables = install(guarded, native)
            _FINISHERS[native] = ColumnPC(guarded), tables
        finish, _ = _FINISHERS[native]
        indexed = load_library(native / "indexed.so")
    return factory, packed, indexed, openings, finish


@contextmanager
def open_live_wildcard197(checkpoint, *, cpuct=None, **options):
    """Open the indexed book with the guarded ordinary finisher."""
    diagnostics = require_wildcard_checkout()
    native = _native_cache(diagnostics, _ROOT / "build" / "pc10" / PROFILE_NAME)
    factory, packed, library, openings, finish = _load_profile(diagnostics, native)
    with live_pc10.open_live_pc10(
        checkpoint,
        planner="closed2649",
        cpuct=1.5 if cpuct is None else cpuct,
        **options,
    ) as host:
        player = factory(
            host.fallback, packed, library, host.args, openings, finish_solver=finish
        )
        try:
            player.reset()
            yield player
        finally:
            player.close()
