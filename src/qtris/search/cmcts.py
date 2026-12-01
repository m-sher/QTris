"""ctypes protocol for batched C MCTS, committed statistics, and death-risk curves."""

import ctypes
import glob
import math
import os
from operator import index

import numpy as np

from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY

CANDIDATE_CAPACITY = MCTS_CANDIDATE_CAPACITY
FEATURE_DIM = 18
RISK_HORIZON = 24
_NET_ROWS = 24  # model-visible slice the C engine emits (bottom 24 of the 40-row board)
_COL_BITS = (np.uint16(1) << np.arange(10, dtype=np.uint16)).astype(np.uint16)
MAX_GARB_ENTRIES = 32  # Capacity of the fixed native root queue.

_F32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
_I32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_I64 = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
_U16 = np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS")
_U8 = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")


def _load_lib():
    import TetrisEnv

    pkg = os.path.dirname(os.path.abspath(TetrisEnv.__file__))
    cands = glob.glob(os.path.join(pkg, "b2b_search*.so"))
    if not cands:
        raise RuntimeError(f"b2b_search .so not found in {pkg}")
    lib = ctypes.CDLL(cands[0])
    lib.mcts_create.argtypes = (
        [ctypes.c_int] * 7
        + [ctypes.c_float] * 5
        + [ctypes.c_int] * 2
        + [ctypes.c_int, ctypes.c_float]  # leaves_per_round, vloss
        + [ctypes.c_float]  # w_b2b
        + [ctypes.c_int]  # q_norm
        + [ctypes.c_float] * 2  # w_height, w_bumpiness
        + [ctypes.c_float]  # fpu
        + [ctypes.c_float] * 2  # w_holes, w_plain
        + [ctypes.c_int]  # four_wide
        + [ctypes.c_float]  # w_residual
    )
    lib.mcts_create.restype = ctypes.c_void_p
    lib.mcts_candidate_capacity.argtypes = []
    lib.mcts_candidate_capacity.restype = ctypes.c_int
    lib.mcts_four_wide_wall_height.argtypes = []
    lib.mcts_four_wide_wall_height.restype = ctypes.c_int
    lib.mcts_residual_match.argtypes = [_U16, ctypes.c_int]
    lib.mcts_residual_match.restype = ctypes.c_int
    # Arity handshake: the .so's mcts_create must take exactly the args passed below.
    try:
        lib.mcts_create_arity.argtypes = []
        lib.mcts_create_arity.restype = ctypes.c_int
    except AttributeError:
        raise RuntimeError(
            "stale b2b_search .so (no mcts_create_arity); rebuild tetrisenv"
        ) from None
    arity = int(lib.mcts_create_arity())
    if arity != len(lib.mcts_create.argtypes):
        raise RuntimeError(
            f"mcts_create arity mismatch: .so has {arity}, wrapper passes "
            f"{len(lib.mcts_create.argtypes)}. Rebuild tetrisenv."
        )
    try:
        lib.mcts_result_arity.argtypes = []
        lib.mcts_result_arity.restype = ctypes.c_int
    except AttributeError:
        raise RuntimeError(
            "stale b2b_search .so (no mcts_result_arity); rebuild tetrisenv"
        ) from None
    if int(lib.mcts_result_arity()) != 6:
        raise RuntimeError(
            f"mcts_result arity mismatch: .so has {int(lib.mcts_result_arity())}, "
            "wrapper passes 6. Rebuild tetrisenv."
        )
    lib.mcts_set_root.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        _U16,
        ctypes.c_int,
        ctypes.c_int,
        _I32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        _I32,
        ctypes.c_int,
        _I32,
        _I32,
        _I32,
        ctypes.c_int,
    ]
    lib.mcts_set_root.restype = None
    for name in ("mcts_collect_roots", "mcts_collect_leaves"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_void_p, _F32, _I64, _F32, _F32, _U8, _I32]
        fn.restype = ctypes.c_int
    lib.mcts_apply_roots.argtypes = [ctypes.c_void_p, _F32, _F32, _F32, ctypes.c_float]
    lib.mcts_apply_roots.restype = None
    lib.mcts_apply_leaves.argtypes = [ctypes.c_void_p, _F32, _F32]
    lib.mcts_apply_leaves.restype = None
    lib.mcts_result.argtypes = [ctypes.c_void_p, _F32, _F32, _I32, _I32, _F32]
    lib.mcts_result.restype = None
    try:
        lib.mcts_set_total_attack_credit.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.mcts_set_total_attack_credit.restype = None
        lib.mcts_set_row_cost.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.mcts_set_row_cost.restype = ctypes.c_int
        lib.mcts_set_pc_prior_bonus.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.mcts_set_pc_prior_bonus.restype = ctypes.c_int
        lib.mcts_protocol_version.restype = ctypes.c_int
        lib.mcts_risk_horizon.restype = ctypes.c_int
        if lib.mcts_protocol_version() != 7 or lib.mcts_risk_horizon() != RISK_HORIZON:
            raise RuntimeError("MCTS protocol mismatch; rebuild tetrisenv")
    except AttributeError:
        raise RuntimeError("stale MCTS protocol; rebuild tetrisenv") from None
    lib.mcts_configure.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.mcts_configure.restype = ctypes.c_int
    lib.mcts_apply_risks.argtypes = [ctypes.c_void_p, _F32, ctypes.c_int]
    lib.mcts_apply_risks.restype = None
    lib.mcts_progress.argtypes = [ctypes.c_void_p, _F32]
    lib.mcts_progress.restype = None
    lib.mcts_root_risks.argtypes = [ctypes.c_void_p, _F32, _U8, _U8]
    lib.mcts_root_risks.restype = None
    lib.mcts_destroy.argtypes = [ctypes.c_void_p]
    lib.mcts_destroy.restype = None
    return lib


_LIB = None


def four_wide_wall_height():
    """The wall height the C search levels to; must equal `FOUR_WIDE_WALL_HEIGHT`."""
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return int(_LIB.mcts_four_wide_wall_height())


def residual_match(board):
    """1 if the top of the board's middle stack matches a 4-wide residual template.

    `board` is (board_height,) uint16 bitmask rows, or a (board_height, 10) occupancy
    grid, which is packed the way `set_root` packs the env board."""
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    arr = np.asarray(board)
    if arr.ndim == 2:
        arr = ((arr != 0).astype(np.uint16) * _COL_BITS).sum(axis=1, dtype=np.uint16)
    rows = np.ascontiguousarray(arr.astype(np.uint16))
    return int(_LIB.mcts_residual_match(rows, rows.shape[0]))


class CMCTS:
    def __init__(
        self,
        num_trees,
        *,
        board_height=40,
        queue_size=5,
        max_holes=50,
        garbage_push_delay=0,
        auto_push_garbage=1,
        auto_fill_queue=1,
        c_puct=1.5,
        gamma=0.99,
        w_attack=1.0,
        w_death=0.0,
        return_scale=1.0,
        max_len=15,
        num_simulations=64,
        leaves_per_round=4,
        vloss=1.0,
        w_b2b=0.0,
        q_norm=True,
        w_height=0.0,
        w_bumpiness=0.0,
        fpu=-1.0,
        w_holes=0.0,
        w_plain=0.0,
        four_wide=False,
        w_residual=0.0,
        risk_gate=False,
        risk_threshold=0.10,
        total_attack_credit=False,
        row_cost=0.0,
        pc_prior_bonus=0.0,
        root_halving_candidates=0,
        complete_root_t_spins=False,
    ):
        root_halving_candidates = index(root_halving_candidates)
        if root_halving_candidates and (
            num_simulations < 2
            or not 2 <= root_halving_candidates <= CANDIDATE_CAPACITY
        ):
            raise ValueError(
                "Root halving requires at least two candidates and simulations"
            )
        row_cost = float(row_cost)
        if row_cost < 0 or not math.isfinite(ctypes.c_float(row_cost).value):
            raise ValueError("row cost must be finite and nonnegative")
        if row_cost and not total_attack_credit:
            raise ValueError("row cost requires total attack credit")
        pc_prior_bonus = float(pc_prior_bonus)
        if pc_prior_bonus < 0 or not math.isfinite(
            ctypes.c_float(pc_prior_bonus).value
        ):
            raise ValueError("PC prior bonus must be finite and nonnegative")
        if pc_prior_bonus and not risk_gate:
            raise ValueError("PC prior bonus requires risk-gated search")
        global _LIB
        if _LIB is None:
            _LIB = _load_lib()
        self.lib = _LIB
        c_cap = int(self.lib.mcts_candidate_capacity())
        if c_cap != CANDIDATE_CAPACITY:
            raise RuntimeError(
                f"MCTS capacity handshake failed: C MCAP={c_cap} != "
                f"MCTS_CANDIDATE_CAPACITY={CANDIDATE_CAPACITY}. Rebuild tetrisenv "
                f"(pathfinder + b2b_search) after changing capacity."
            )
        self.n = num_trees
        self.bh = board_height
        self.qsize = queue_size
        self.pw = 2 + queue_size
        self.cap = CANDIDATE_CAPACITY
        self.lpr = min(16, max(1, int(leaves_per_round)))
        self.risk_gate = bool(risk_gate)
        if num_trees < 1 or num_simulations < 0:
            raise ValueError("MCTS needs positive tree count and nonnegative budget")
        if not 0 <= risk_threshold <= 1:
            raise ValueError("risk threshold must be a probability")
        if total_attack_credit and not risk_gate:
            raise ValueError("Total attack credit requires risk-gated search")
        if risk_gate and any(
            (w_death, w_b2b, w_height, w_bumpiness, w_holes, w_plain, w_residual)
        ):
            raise ValueError(
                "attack/risk search requires zero shaping and death weights"
            )
        self.h = self.lib.mcts_create(
            num_trees,
            board_height,
            queue_size,
            max_holes if max_holes is not None else -1,
            garbage_push_delay,
            auto_push_garbage,
            auto_fill_queue,
            c_puct,
            gamma,
            w_attack,
            w_death,
            return_scale,
            max_len,
            num_simulations
            + self.lpr
            + 1,  # arena: root + ~one node per simulation (+L headroom)
            self.lpr,
            vloss,
            w_b2b,
            int(bool(q_norm)),
            w_height,
            w_bumpiness,
            fpu,
            w_holes,
            w_plain,
            int(bool(four_wide)),
            float(w_residual),
        )
        if not self.lib.mcts_configure(
            self.h, num_simulations, int(risk_gate), risk_threshold
        ):
            self.destroy()
            raise MemoryError("cannot allocate MCTS risk arena")
        if total_attack_credit:
            self.lib.mcts_set_total_attack_credit(self.h, 1)
        if row_cost and not self.lib.mcts_set_row_cost(self.h, row_cost):
            self.destroy()
            raise ValueError("invalid native row cost")
        if pc_prior_bonus and not self.lib.mcts_set_pc_prior_bonus(
            self.h, pc_prior_bonus
        ):
            self.destroy()
            raise ValueError("invalid native PC prior bonus")
        if complete_root_t_spins:
            try:
                configure_spins = self.lib.mcts_set_complete_root_t_spins
            except AttributeError:
                self.destroy()
                raise RuntimeError(
                    "Root T-spin completion needs a rebuilt tetrisenv"
                ) from None
            configure_spins.argtypes = [ctypes.c_void_p]
            configure_spins.restype = ctypes.c_int
            if not configure_spins(self.h):
                self.destroy()
                raise ValueError(
                    "Root T-spin completion needs standard risk-gated search"
                )
        if root_halving_candidates:
            try:
                configure = self.lib.mcts_set_root_halving
                configure.argtypes = [ctypes.c_void_p, ctypes.c_int]
                configure.restype = ctypes.c_int
                self._root_admission = self.lib.mcts_set_root_admission
                self._root_admission.argtypes = [ctypes.c_void_p, ctypes.c_int, _U8]
                self._root_admission.restype = None
            except AttributeError:
                self.destroy()
                raise RuntimeError(
                    "Root halving requires rebuilding tetrisenv"
                ) from None
            if not configure(self.h, root_halving_candidates):
                self.destroy()
                raise ValueError("invalid native root halving configuration")
        # request buffers: a round emits up to num_trees * lpr leaves; sliced to nv per round
        rows = num_trees * self.lpr
        self._boards = np.zeros(rows * _NET_ROWS * 10, np.float32)
        self._pieces = np.zeros(rows * self.pw, np.int64)
        self._bcg = np.zeros(rows * 3, np.float32)
        self._pls = np.zeros(rows * self.cap * FEATURE_DIM, np.float32)
        self._masks = np.zeros(rows * self.cap, np.uint8)
        self._tree_ids = np.zeros(rows, np.int32)
        # result buffers
        self._pi = np.zeros(num_trees * self.cap, np.float32)
        self._counts = np.zeros(num_trees * self.cap, np.float32)
        self._desc = np.zeros(num_trees * self.cap * 5, np.int32)
        self._dead = np.zeros(num_trees, np.int32)
        self._root_value = np.zeros(num_trees, np.float32)

    def set_root(self, tree, env):
        occ = (env._board != 0).astype(np.uint16)
        board = np.ascontiguousarray((occ * _COL_BITS).sum(axis=1, dtype=np.uint16))
        queue = np.array([p.value for p in env._queue], np.int32)
        pending = np.array([p.value for p in env._next_bag], np.int32)
        # Clamp to the C root's fixed capacity; the front entries are the imminent ones a
        # search can reach (surge segmentation can lengthen the queue past the cap).
        gq = env._garbage_queue[:MAX_GARB_ENTRIES]
        gr = np.array([g[0] for g in gq], np.int32) if gq else np.zeros(0, np.int32)
        gc = np.array([g[1] for g in gq], np.int32) if gq else np.zeros(0, np.int32)
        gt = np.array([g[2] for g in gq], np.int32) if gq else np.zeros(0, np.int32)
        # ndpointer rejects size-0 arrays; pad to length 1 (gcnt=0 means C ignores them)
        ensure = lambda a: a if a.size else np.zeros(1, np.int32)  # noqa: E731
        self.lib.mcts_set_root(
            self.h,
            tree,
            board,
            env._active_piece.piece_type.value,
            env._hold_piece.value,
            ensure(queue),
            len(queue),
            env._scorer._b2b,
            env._scorer._combo,
            int(env._tetrio_rng._t),
            ensure(pending),
            len(pending),
            ensure(gr),
            ensure(gc),
            ensure(gt),
            len(gq),
        )

    def _collect(self, fn):
        nv = fn(
            self.h,
            self._boards,
            self._pieces,
            self._bcg,
            self._pls,
            self._masks,
            self._tree_ids,
        )
        if nv == 0:
            return 0, None
        boards = self._boards[: nv * _NET_ROWS * 10].reshape(nv, _NET_ROWS, 10, 1)
        pieces = self._pieces[: nv * self.pw].reshape(nv, self.pw)
        bcg = self._bcg[: nv * 3].reshape(nv, 3)
        pls = self._pls[: nv * self.cap * FEATURE_DIM].reshape(
            nv, self.cap, FEATURE_DIM
        )
        masks = self._masks[: nv * self.cap].reshape(nv, self.cap).astype(bool)
        tree_ids = self._tree_ids[:nv].copy()
        return nv, (boards, pieces, bcg, pls, masks, tree_ids)

    def collect_roots(self):
        return self._collect(self.lib.mcts_collect_roots)

    def set_root_admission(self, tree_ids, admitted):
        """Restrict focused search to admitted native root slots."""
        admitted = np.asarray(admitted, dtype=np.uint8)
        if admitted.shape != (len(tree_ids), self.cap):
            raise ValueError("Expected one native-slot admission mask per live root")
        for tree, mask in zip(tree_ids, admitted, strict=True):
            self._root_admission(self.h, int(tree), np.ascontiguousarray(mask))

    def collect_leaves(self):
        return self._collect(self.lib.mcts_collect_leaves)

    def _apply_risks(self, risks, rows, roots):
        if not self.risk_gate:
            return
        risks = np.asarray(risks, np.float32)
        if risks.shape != (rows, self.cap, RISK_HORIZON):
            raise ValueError("MCTS requires one 24-placement risk curve per candidate")
        if not np.isfinite(risks).all() or np.any((risks < 0) | (risks > 1)):
            raise ValueError("nonfinite or out-of-range death risk")
        if np.any(np.diff(risks, axis=-1) < -1e-6):
            raise ValueError("death-risk curves must be monotonic")
        self.lib.mcts_apply_risks(self.h, np.ascontiguousarray(risks).ravel(), roots)

    def apply_roots(self, logits, values, dir_noise, dir_eps, risks=None):
        self._apply_risks(risks, np.asarray(values).size, 1)
        self.lib.mcts_apply_roots(
            self.h,
            np.ascontiguousarray(logits, np.float32).ravel(),
            np.ascontiguousarray(values, np.float32).ravel(),
            np.ascontiguousarray(dir_noise, np.float32).ravel(),
            float(dir_eps),
        )

    def apply_leaves(self, logits, values, risks=None):
        self._apply_risks(risks, np.asarray(values).size, 0)
        self.lib.mcts_apply_leaves(
            self.h,
            np.ascontiguousarray(logits, np.float32).ravel(),
            np.ascontiguousarray(values, np.float32).ravel(),
        )

    def result(self):
        self.lib.mcts_result(
            self.h, self._pi, self._counts, self._desc, self._dead, self._root_value
        )
        pi = self._pi.reshape(self.n, self.cap).copy()
        counts = self._counts.reshape(self.n, self.cap).copy()
        desc = self._desc.reshape(self.n, self.cap, 5).copy()
        dead = self._dead.astype(bool).copy()
        root_value = self._root_value.copy()
        return pi, counts, desc, dead, root_value

    def progress(self):
        stats = np.zeros((self.n, 6), np.float32)
        self.lib.mcts_progress(self.h, stats.ravel())
        if np.any(stats[:, 2]):
            raise RuntimeError(f"MCTS arena/path exhausted: {stats[:, 2].tolist()}")
        return stats

    def root_risks(self):
        curves = np.zeros((self.n, self.cap, RISK_HORIZON), np.float32)
        eligible = np.zeros((self.n, self.cap), np.uint8)
        breaks = np.zeros_like(eligible)
        self.lib.mcts_root_risks(
            self.h, curves.ravel(), eligible.ravel(), breaks.ravel()
        )
        return curves, eligible.astype(bool), breaks.astype(bool)

    def destroy(self):
        if self.h:
            self.lib.mcts_destroy(self.h)
            self.h = None

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass
