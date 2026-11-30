import ctypes
import numpy as np
import os
import glob
from operator import index
from typing import Tuple


class CB2BSearch:
    def __init__(self):
        curr_dir = os.path.dirname(os.path.abspath(__file__))

        candidates = (
            glob.glob(os.path.join(curr_dir, "b2b_search*.so"))
            + glob.glob(os.path.join(curr_dir, "..", "b2b_search*.so"))
            + glob.glob(os.path.join(curr_dir, "b2b_search.so"))
        )

        if not candidates:
            lib_path = os.path.join(curr_dir, "b2b_search.so")
        else:
            lib_path = candidates[0]

        try:
            self._lib = ctypes.CDLL(lib_path)
        except OSError as e:
            print(f"Warning: Could not load b2b_search library at {lib_path}: {e}")
            self._lib = None

        if self._lib:
            try:
                self._lib.b2b_root_score_version.argtypes = []
                self._lib.b2b_root_score_version.restype = ctypes.c_int
                if self._lib.b2b_root_score_version() != 2:
                    raise RuntimeError(
                        "Oracle score protocol mismatch; rebuild tetrisenv"
                    )
            except AttributeError:
                raise RuntimeError(
                    "Stale oracle score protocol; rebuild tetrisenv"
                ) from None
            self._lib.b2b_search_c.argtypes = [
                np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,  # board_height
                ctypes.c_int,  # active_piece
                ctypes.c_int,  # hold_piece
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,  # queue_len
                ctypes.c_int,  # b2b
                ctypes.c_int,  # combo
                ctypes.c_int,  # total_garbage
                ctypes.c_int,  # garbage_push_delay
                ctypes.c_int,  # bag_seen_init
                ctypes.c_int,  # search_depth
                ctypes.c_int,  # beam_width
                ctypes.c_int,  # max_len
                ctypes.POINTER(ctypes.c_int),  # out_action_index
                np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,  # max_roots
                ctypes.POINTER(ctypes.c_int),  # out_num_roots
                ctypes.POINTER(ctypes.c_int),  # out_root_action_indices
                ctypes.POINTER(ctypes.c_float),  # out_root_scores
                ctypes.POINTER(ctypes.c_int64),  # out_root_sequences
                ctypes.POINTER(ctypes.c_int),  # out_root_landing_rows
            ]
            self._lib.b2b_search_c.restype = None

            # --- single placement lock + score (MCTS placement step) ---
            self._lib.b2b_lock_score_c.argtypes = [
                np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,  # board_height
                ctypes.c_int,  # piece_type
                ctypes.c_int,  # rot
                ctypes.c_int,  # norm_col
                ctypes.c_int,  # landing_row
                ctypes.c_int,  # spin_type
                ctypes.c_int,  # b2b
                ctypes.c_int,  # combo
                ctypes.POINTER(ctypes.c_int),  # out_clears
                ctypes.POINTER(ctypes.c_float),  # out_attack
                ctypes.POINTER(ctypes.c_int),  # out_new_b2b
                ctypes.POINTER(ctypes.c_int),  # out_new_combo
            ]
            self._lib.b2b_lock_score_c.restype = None

        self._col_bits = (np.uint16(1) << np.arange(10, dtype=np.uint16)).astype(
            np.uint16
        )

    def _beam_function(self, exact_locks, keep_bank, max_holes, max_len):
        if not exact_locks and not keep_bank and max_holes is None:
            return self._lib.b2b_search_c, ()
        if max_len < (2 if exact_locks else 3):
            raise ValueError("Beam key limit is too short")
        if max_holes is not None:
            max_holes = index(max_holes)
            if not 0 <= max_holes <= np.iinfo(np.int32).max:
                raise ValueError("Invalid max_holes")
        try:
            function = self._lib.b2b_search_with_options_c
        except AttributeError:
            raise RuntimeError(
                "Rebuild tetrisenv to enable beam search options"
            ) from None
        if function.argtypes is None:
            function.argtypes = self._lib.b2b_search_c.argtypes + [ctypes.c_int] * 3
            function.restype = None
        return function, (
            bool(exact_locks),
            bool(keep_bank),
            -1 if max_holes is None else max_holes,
        )

    def search(
        self,
        board: np.ndarray,
        active_piece: int,
        hold_piece: int,
        queue: np.ndarray,
        b2b: int,
        combo: int,
        total_garbage: int,
        garbage_push_delay: int = 1,
        bag_seen: int = 0,
        search_depth: int = 7,
        beam_width: int = 128,
        max_len: int = 15,
        *,
        exact_locks: bool = False,
        keep_bank: bool = False,
        max_holes: int | None = None,
    ) -> Tuple[int, np.ndarray]:
        if not self._lib:
            raise RuntimeError("b2b_search C library not loaded")

        # Convert board to uint16 bitmasks
        occupied = (board != 0).astype(np.uint16)
        mask_rows = (occupied * self._col_bits).sum(axis=1, dtype=np.uint16)
        if not mask_rows.flags["C_CONTIGUOUS"]:
            mask_rows = np.ascontiguousarray(mask_rows)

        board_height = board.shape[0]

        # Prepare queue as int32 array
        queue_arr = np.asarray(queue, dtype=np.int32)
        if not queue_arr.flags["C_CONTIGUOUS"]:
            queue_arr = np.ascontiguousarray(queue_arr)

        # Output buffers
        out_action = ctypes.c_int(-1)
        out_sequence = np.full(max_len, 11, dtype=np.int64)  # PAD = 11

        search, options = self._beam_function(
            exact_locks, keep_bank, max_holes, max_len
        )
        search(
            mask_rows,
            board_height,
            active_piece,
            hold_piece,
            queue_arr,
            len(queue_arr),
            b2b,
            combo,
            total_garbage,
            garbage_push_delay,
            bag_seen,
            search_depth,
            beam_width,
            max_len,
            ctypes.byref(out_action),
            out_sequence,
            0,
            None,
            None,
            None,
            None,
            None,  # no per-root output
            *options,
        )

        return out_action.value, out_sequence

    def preview_scores(
        self,
        board,
        active,
        hold,
        queue,
        b2b,
        combo,
        max_holes,
        roots,
        depth,
        width,
        seconds,
    ):
        """Score executable roots against the public preview at a common horizon."""
        try:
            score = self._lib.b2b_preview_scores_c
        except AttributeError as exc:
            raise RuntimeError(
                "Rebuild tetrisenv to enable public-preview search"
            ) from exc
        if score.argtypes is None:
            flat_i32 = np.ctypeslib.ndpointer(
                dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"
            )
            score.argtypes = [
                np.ctypeslib.ndpointer(dtype=np.uint16, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                ctypes.c_int,
                flat_i32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                flat_i32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
            ]
            score.restype = ctypes.c_int
        board = np.asarray(board)
        queue = np.asarray(queue, dtype=np.int32, order="C")
        roots = np.asarray(roots, dtype=np.int32, order="C")
        if board.shape != (40, 10) or queue.shape != (5,) or roots.shape[1:] != (5,):
            raise ValueError("Expected a 40x10 board, five previews, and 5-value roots")
        if (
            not 1 <= active <= 7
            or not 0 <= hold <= 7
            or not np.all((1 <= queue) & (queue <= 7))
        ):
            raise ValueError("Invalid preview piece ID")
        if np.any(roots < (0, 0, 0, -3, 0)) or np.any(roots > (1, 3, 9, 39, 3)):
            raise ValueError("Invalid preview root descriptor")
        rows = ((board != 0) * self._col_bits).sum(axis=1, dtype=np.uint16)
        values = np.full(len(roots), -np.inf, dtype=np.float32)
        reached = score(
            rows,
            active,
            hold,
            queue,
            b2b,
            combo,
            max_holes,
            roots.reshape(-1),
            len(roots),
            depth,
            width,
            seconds,
            values,
        )
        return reached, values

    def search_with_scores(
        self,
        board: np.ndarray,
        active_piece: int,
        hold_piece: int,
        queue: np.ndarray,
        b2b: int,
        combo: int,
        total_garbage: int,
        garbage_push_delay: int = 1,
        bag_seen: int = 0,
        search_depth: int = 7,
        beam_width: int = 128,
        max_len: int = 15,
        max_roots: int = 512,
        *,
        exact_locks: bool = False,
        keep_bank: bool = False,
        max_holes: int | None = None,
    ) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run the search and also return per-root candidates.

        Returns (best_action_idx, best_sequence, cand_action_indices,
        cand_scores, cand_sequences, cand_landing_rows) where the candidate arrays
        cover legal roots up to max_roots. Scores are raw final-frontier maxima,
        with a finite floor for roots absent there. A nonempty, untruncated export
        has the played line's value as its maximum. All-dead fallback exports no roots.
        `cand_landing_rows` is each placement's BFS lock row (0..board_height-1).
        `best_sequence` is the chosen move's key sequence (PAD-filled to max_len).
        `exact_locks` uses rotation-aware key paths at every depth. The bank and
        hole limits apply to every simulated lock. A limited search with no surviving
        frontier returns action -1 and no roots.
        """
        if not self._lib:
            raise RuntimeError("b2b_search C library not loaded")

        occupied = (board != 0).astype(np.uint16)
        mask_rows = (occupied * self._col_bits).sum(axis=1, dtype=np.uint16)
        if not mask_rows.flags["C_CONTIGUOUS"]:
            mask_rows = np.ascontiguousarray(mask_rows)
        board_height = board.shape[0]
        queue_arr = np.asarray(queue, dtype=np.int32)
        if not queue_arr.flags["C_CONTIGUOUS"]:
            queue_arr = np.ascontiguousarray(queue_arr)

        out_action = ctypes.c_int(-1)
        out_sequence = np.full(max_len, 11, dtype=np.int64)

        num_roots = ctypes.c_int(0)
        root_actions = np.zeros(max_roots, dtype=np.int32)
        root_scores = np.zeros(max_roots, dtype=np.float32)
        root_sequences = np.full(max_roots * max_len, 11, dtype=np.int64)
        root_landing_rows = np.zeros(max_roots, dtype=np.int32)

        search, options = self._beam_function(
            exact_locks, keep_bank, max_holes, max_len
        )
        search(
            mask_rows,
            board_height,
            active_piece,
            hold_piece,
            queue_arr,
            len(queue_arr),
            b2b,
            combo,
            total_garbage,
            garbage_push_delay,
            bag_seen,
            search_depth,
            beam_width,
            max_len,
            ctypes.byref(out_action),
            out_sequence,
            max_roots,
            ctypes.byref(num_roots),
            root_actions.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            root_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            root_sequences.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            root_landing_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            *options,
        )

        n = num_roots.value
        return (
            out_action.value,
            out_sequence,
            root_actions[:n],
            root_scores[:n],
            root_sequences[: n * max_len].reshape(n, max_len),
            root_landing_rows[:n],
        )

    def lock_score(
        self,
        board: np.ndarray,
        piece_type: int,
        rot: int,
        norm_col: int,
        landing_row: int,
        spin_type: int,
        b2b: int,
        combo: int,
    ) -> Tuple[np.ndarray, int, float, int, int]:
        """Lock one placement on `board` (24x10 occupancy, garbage as plain cells) and
        score it - the C core of `_lock_piece` + `Scorer.judge`. Returns (new_board,
        clears, attack, new_b2b, new_combo). Garbage / stats / reward stay in Python."""
        if not self._lib:
            raise RuntimeError("b2b_search C library not loaded")

        occupied = (board != 0).astype(np.uint16)
        mask_rows = np.ascontiguousarray(
            (occupied * self._col_bits).sum(axis=1, dtype=np.uint16)
        )
        board_height = board.shape[0]

        out_clears = ctypes.c_int(0)
        out_attack = ctypes.c_float(0.0)
        out_new_b2b = ctypes.c_int(0)
        out_new_combo = ctypes.c_int(0)

        self._lib.b2b_lock_score_c(
            mask_rows,
            board_height,
            piece_type,
            rot,
            norm_col,
            landing_row,
            spin_type,
            b2b,
            combo,
            ctypes.byref(out_clears),
            ctypes.byref(out_attack),
            ctypes.byref(out_new_b2b),
            ctypes.byref(out_new_combo),
        )

        new_board = ((mask_rows[:, None] & self._col_bits) > 0).astype(np.float32)
        return (
            new_board,
            out_clears.value,
            out_attack.value,
            out_new_b2b.value,
            out_new_combo.value,
        )
