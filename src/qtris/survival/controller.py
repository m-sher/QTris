"""Choose executable placements using only the player's own public history."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import cached_property
from operator import index
from time import perf_counter

import numpy as np
from TetrisEnv import PieceType, RotationSystem, spawn_envelope_blocked
from TetrisEnv.CB2BSearch import CB2BSearch
from TetrisEnv.CHoleFinder import CHoleFinder
from TetrisEnv.CLockPaths import direct_locks, enumerate_locks
from TetrisEnv.PyTetrisEnv import DEATH_HEIGHT_CAP, SPAWN_ENVELOPE

from .model import CANDIDATE_CAPACITY, HISTORY_LENGTH, PositionFeatures, pack_inputs

_BOARD_ROWS = 40
_VISIBLE_ROWS = 24
_FIRST_VISIBLE = _BOARD_ROWS - _VISIBLE_ROWS
_COLS = 10
_SPAWN_ROWS, _SPAWN_COLS = SPAWN_ENVELOPE.T
_FATAL_PUSH = _BOARD_ROWS - int(_SPAWN_ROWS.max())
_FULL_BAG = (1 << 7) - 1
_BUDGET = 0.100
_OUTPUT_RESERVE = 0.003
_RISK_THRESHOLD = 0.10
_RISK_IMPROVEMENT = 0.05


@dataclass(frozen=True)
class PublicObservation:
    board: np.ndarray
    pieces: tuple[int, ...]
    b2b: int
    combo: int
    pending: int

    @classmethod
    def read(cls, observation) -> PublicObservation:
        board = np.asarray(observation["board"])
        if board.shape != (_VISIBLE_ROWS, _COLS, 1):
            raise ValueError("Expected the player's bottom 24 occupancy rows")
        pieces = tuple(int(piece) for piece in observation["pieces"])
        if len(pieces) != 7 or any(
            not 1 <= piece <= 7 for piece in pieces[:1] + pieces[2:]
        ):
            raise ValueError("Expected active, hold, and five ordered previews")
        if not 0 <= pieces[1] <= 7:
            raise ValueError("Invalid hold piece")
        b2b, combo, pending = map(int, observation["b2b_combo_garbage"])
        if b2b < -1 or combo < -1 or pending < 0:
            raise ValueError("Invalid own B2B, combo, or pending garbage")
        return cls(board[..., 0] != 0, pieces, b2b, combo, pending)


@dataclass(frozen=True)
class Candidate:
    keys: tuple[int, ...]
    is_hold: bool
    placement: tuple[int, int, int, int]
    after: PositionFeatures
    pre_push_board: np.ndarray
    pre_push_known: np.ndarray
    push_bounds: tuple[int, int]
    attack_bounds: tuple[float, float]
    productive_bounds: tuple[float, float]
    b2b_bounds: tuple[int, int]
    possibly_dies: bool
    certainly_dies: bool
    is_keep: bool
    breaks: bool
    board_cost: float

    @property
    def immediate_productive(self) -> float | None:
        lower, upper = self.productive_bounds
        return lower if lower == upper else None


@dataclass(frozen=True)
class Position:
    observation: PublicObservation
    features: PositionFeatures
    history: tuple[np.ndarray, ...]
    bag_remainders: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    coverage_complete: bool
    fallback: Candidate | None
    timed_out: bool
    pending_packets: tuple[int, ...] | None = None

    @property
    def scored_candidates(self) -> tuple[Candidate, ...]:
        return self.candidates[:CANDIDATE_CAPACITY]

    @cached_property
    def inputs(self) -> dict[str, np.ndarray]:
        return pack_inputs(
            self.features,
            self.history,
            (candidate.after for candidate in self.scored_candidates),
        )


@dataclass(frozen=True)
class Decision:
    candidate: Candidate | None
    reason: str
    elapsed_ms: float
    coverage_complete: bool
    deadline_missed: bool
    used_inference: bool
    inference_attempted: bool

    @property
    def keys(self) -> tuple[int, ...]:
        return self.candidate.keys if self.candidate is not None else ()


class _BudgetExpired(Exception):
    pass


def _check_time(deadline: float | None) -> None:
    if deadline is not None and perf_counter() >= deadline:
        raise _BudgetExpired


def _remainder_after(masks: tuple[int, ...], draws: tuple[int, ...]) -> tuple[int, ...]:
    for piece in draws:
        bit = 1 << (piece - 1)
        masks = tuple(
            sorted(
                {
                    mask ^ bit
                    for remainder in masks
                    if (mask := remainder or _FULL_BAG) & bit
                }
            )
        )
    return masks


def _geometry(board: np.ndarray, rows: int, hole: int) -> np.ndarray:
    if rows == 0:
        return board
    tail = np.ones((rows, _COLS), dtype=bool)
    tail[:, hole] = False
    return np.concatenate((board[rows:], tail), axis=0)


def _knowledge_after_push(
    board: np.ndarray, known: np.ndarray, push: tuple[int, int], deadline: float | None
) -> tuple[np.ndarray, np.ndarray]:
    first, last = push
    if last == 0:
        return board, known
    mask = np.zeros_like(known)
    cells = np.zeros_like(board)
    if last == _BOARD_ROWS:
        return cells, mask
    if first < _BOARD_ROWS:
        end = _BOARD_ROWS - first
        mask[:end] = known[first:]
        cells[:end] = board[first:]
    for rows in range(first + 1, last + 1):
        _check_time(deadline)
        end = _BOARD_ROWS - rows
        mask[:end] &= known[rows:] & (cells[:end] == board[rows:])
        mask[end:] = False
    return cells & mask, mask


def _recover(
    observation: PublicObservation,
    previous: tuple[Position, Candidate] | None,
    from_reset: bool,
    deadline: float | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    visible = observation.board
    if previous is None:
        board = np.zeros((_BOARD_ROWS, _COLS), dtype=bool)
        known = np.full_like(
            board,
            from_reset
            and not visible.any()
            and observation.b2b == observation.combo == -1,
        )
        board[_FIRST_VISIBLE:] = visible
        known[_FIRST_VISIBLE:] = True
        return board, known, (0, 0)

    position, candidate = previous
    base, seen = candidate.pre_push_board, candidate.pre_push_known
    first, last = candidate.push_bounds
    if last == 0 and seen.all() and (base[_FIRST_VISIBLE:] == visible).all():
        return base, seen, (0, 0)
    remaining = max(0, position.observation.pending - int(candidate.attack_bounds[1]))
    # New arrivals can only increase the total after this lock's cancellation and push.
    first = max(first, min(_BOARD_ROWS, remaining - observation.pending))
    exact = []
    for rows in range(first, last + 1):
        _check_time(deadline)
        end = _BOARD_ROWS - rows
        shifted_board = np.zeros_like(base)
        shifted_board[:end] = base[rows:]
        shifted_known = np.ones_like(seen)
        shifted_known[:end] = seen[rows:]
        compatible_prefix = (
            (
                shifted_board[_FIRST_VISIBLE:end]
                == visible[: max(0, end - _FIRST_VISIBLE)]
            )
            | ~shifted_known[_FIRST_VISIBLE:end]
        ).all()
        if not compatible_prefix:
            continue
        if rows:
            bottom = visible[-min(rows, _VISIBLE_ROWS) :]
            # A single pushed packet has a fixed open column.
            if bottom[0].sum() != _COLS - 1 or not (bottom == bottom[0]).all():
                continue
            shifted_board[end:] = bottom[0]
        exact.append((shifted_board, shifted_known, rows))

    if exact:
        board, known, _ = exact[0]
        for alt_board, alt_known, _ in exact[1:]:
            known &= alt_known & (board == alt_board)
        pushes = exact[0][2], exact[-1][2]
    else:
        board = np.zeros_like(base)
        known = np.zeros_like(seen)
        pushes = candidate.push_bounds
    board[_FIRST_VISIBLE:] = visible
    known[_FIRST_VISIBLE:] = True
    return board & known, known, pushes


def _action_order(candidate: Candidate) -> tuple[int, tuple[int, ...]]:
    return len(candidate.keys), candidate.keys


def _public_packets(
    current: PublicObservation,
    previous: tuple[Position, Candidate] | None,
    single_packet_limit: int | None,
) -> tuple[int, ...] | None:
    if single_packet_limit is None:
        return None
    if not current.pending:
        return ()
    if previous is None:
        return None
    position, candidate = previous
    prior = position.pending_packets if position.observation.pending else ()
    if prior is None:
        return None
    packets = deque(prior)
    if packets:
        low, high = map(int, candidate.attack_bounds)
        if low != high:
            return None
        while packets and low >= packets[0]:
            low -= packets.popleft()
        if packets:
            packets[0] -= low
            if candidate.push_bounds[0]:
                packets.popleft()
    incoming = current.pending - sum(packets)
    if not 0 <= incoming <= single_packet_limit:
        return None
    if incoming:
        packets.append(incoming)
    return tuple(packets)


def _fallback_order(candidate: Candidate) -> tuple:
    return (
        candidate.possibly_dies,
        -candidate.b2b_bounds[0],
        -candidate.productive_bounds[0],
        candidate.board_cost,
        _action_order(candidate),
    )


def _possible_keeps(position: Position) -> list[Candidate]:
    if position.observation.b2b < 0:
        return [
            candidate
            for candidate in position.candidates
            if not candidate.certainly_dies
        ]
    return [
        candidate
        for candidate in position.candidates
        if candidate.is_keep and not candidate.certainly_dies
    ]


class Controller:
    """Maintain public state and choose a placement within a single decision budget."""

    def __init__(
        self,
        predictor=None,
        profile: dict | None = None,
        *,
        max_holes: int | None = 50,
        from_reset: bool = True,
        single_packet_limit: int | None = None,
    ):
        profile = {} if profile is None else profile
        self._groups = frozenset(profile.get("forecast_groups", ()))
        self._risk_margin = float(profile.get("risk_margin", 0.0))
        limit = profile.get("forecast_lock_limit")
        self._forecast_lock_limit = None if limit is None else index(limit)
        if self._forecast_lock_limit is not None and self._forecast_lock_limit < 0:
            raise ValueError("Forecast lock limit must be nonnegative")
        if not 0 <= self._risk_margin <= 1:
            raise ValueError("Risk margin must be in [0,1]")
        self.predictor = predictor
        self._scorer = CB2BSearch()
        self._holes = CHoleFinder()
        self._rotations = RotationSystem()
        self.max_holes = max_holes
        self._single_packet_limit = (
            None if single_packet_limit is None else index(single_packet_limit)
        )
        if self._single_packet_limit is not None and self._single_packet_limit < 1:
            raise ValueError("Single-packet arrival limit must be positive")
        self._from_reset = from_reset
        self._locks_seen = 0
        self._previous: tuple[Position, Candidate] | None = None

    def reset(self) -> None:
        self._previous = None
        self._from_reset = True
        self._locks_seen = 0

    def fork(self) -> Controller:
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        return clone

    def commit(self, position: Position, candidate: Candidate) -> None:
        self._previous = position, candidate
        self._locks_seen += 1

    def _top_out(self, board: np.ndarray, known: np.ndarray) -> tuple[bool, bool]:
        height_rows = _BOARD_ROWS - DEATH_HEIGHT_CAP + 1
        if spawn_envelope_blocked(board) or board[:height_rows].any():
            return True, True
        return (
            not known[:height_rows].all() or not known[_SPAWN_ROWS, _SPAWN_COLS].all(),
            False,
        )

    def _terminal(
        self, board: np.ndarray, known: np.ndarray, holes: int | None = None
    ) -> tuple[bool, bool]:
        possible, certain = self._top_out(board, known)
        if certain or self.max_holes is None:
            return possible, certain
        if holes is None:
            holes = self._holes.count_holes(board)
        unknown = int(known.size - np.count_nonzero(known))
        if holes - unknown > self.max_holes:
            return True, True
        return possible or unknown > 0, False

    def _after_push_death(
        self,
        board: np.ndarray,
        known: np.ndarray,
        push: tuple[int, int],
        holes: int,
        deadline: float | None,
    ) -> tuple[bool, bool]:
        first, last = push
        if last == 0:
            return self._terminal(board, known, holes)
        possible, certain = self._top_out(board, known)
        if certain or first >= _FATAL_PUSH:
            return True, True
        if (
            known.all()
            and last < _FATAL_PUSH
            and not board[: int(_SPAWN_ROWS.max()) + 1 + last].any()
            and (self.max_holes is None or holes + last <= self.max_holes)
        ):
            return False, False
        possible |= last >= _FATAL_PUSH
        all_die = True
        for rows in range(first, min(last + 1, _FATAL_PUSH)):
            _check_time(deadline)
            shifted_known = np.ones_like(known)
            shifted_known[: _BOARD_ROWS - rows] = known[rows:]
            for hole in range(_COLS):
                outcome = _geometry(board, rows, hole)
                might_die, must_die = self._terminal(outcome, shifted_known)
                possible |= might_die
                all_die &= must_die
                if possible and not all_die:
                    return True, False
        return possible, all_die

    def _candidate(
        self,
        observation: PublicObservation,
        board: np.ndarray,
        known: np.ndarray,
        piece: int,
        use_hold: bool,
        lock: tuple,
        deadline: float | None,
        known_push: int | None,
    ) -> Candidate:
        rot, col, row, spin, keys = lock
        scores = [
            self._scorer.lock_score(
                board, piece, rot, col, row, spin, observation.b2b, observation.combo
            )
        ]
        new_board, clears, attack, b2b, combo = scores[0]
        new_board = new_board != 0
        new_known = known
        if not known.all():
            # Direct input paths touch only visible rows. Hidden rows cannot be full
            # between locks, but can distinguish a perfect clear from an ordinary clear.
            cells = self._rotations.orientations[PieceType(piece)][rot]
            rows, cols = (cells + (row, col - cells[:, 1].min())).T
            occupied = board.copy()
            occupied[rows, cols] = True
            completed = occupied.all(axis=1)
            new_known = np.ones_like(known)
            new_known[clears:] = known[~completed]
            if clears and not new_board.any() and not new_known.all():
                alternate = board.copy()
                alternate.flat[np.flatnonzero(~known)[0]] = True
                scores.append(
                    self._scorer.lock_score(
                        alternate,
                        piece,
                        rot,
                        col,
                        row,
                        spin,
                        observation.b2b,
                        observation.combo,
                    )
                )
            new_board &= new_known

        banks = [score[3] for score in scores]
        attacks = [score[2] for score in scores]
        productive = [
            score[2] if clears > 0 and score[3] > observation.b2b else 0.0
            for score in scores
        ]
        pending_after = (
            max(0, observation.pending - int(attack)) if len(scores) == 1 else -1
        )
        push = (0, 0)
        if not clears and observation.pending:
            push = (
                (known_push, known_push)
                if known_push is not None
                else (1, min(observation.pending, _BOARD_ROWS))
            )
        holes = self._holes.count_holes(new_board)
        possibly_dies, certainly_dies = self._after_push_death(
            new_board, new_known, push, holes, deadline
        )
        after_board, after_known = _knowledge_after_push(
            new_board, new_known, push, deadline
        )
        pieces = observation.pieces
        index = 3 if use_hold and pieces[1] == 0 else 2
        next_pieces = (
            pieces[index],
            pieces[0] if use_hold else pieces[1],
            *pieces[index + 1 :],
        )
        next_pieces += (-1,) * (7 - len(next_pieces))
        after = PositionFeatures(
            after_board,
            after_known,
            np.asarray(next_pieces, dtype=np.int32),
            np.asarray(
                [
                    b2b if len(set(banks)) == 1 else -2,
                    combo,
                    -1 if push[1] else pending_after,
                    *push,
                    clears,
                    clears,
                    min(attacks),
                    max(attacks),
                    possibly_dies,
                    certainly_dies,
                    use_hold,
                ],
                dtype=np.float32,
            ),
        )
        skyline = _BOARD_ROWS - np.argmax(
            np.vstack((new_board, np.ones((1, _COLS)))), axis=0
        )
        board_cost = skyline.sum() + 2 * np.abs(np.diff(skyline)).sum() + 8 * holes
        return Candidate(
            keys,
            use_hold,
            (rot, col, row, spin),
            after,
            new_board,
            new_known,
            push,
            (min(attacks), max(attacks)),
            (min(productive), max(productive)),
            (min(banks), max(banks)),
            possibly_dies,
            certainly_dies,
            observation.b2b < 0 or min(banks) >= observation.b2b,
            observation.b2b >= 0 and max(banks) < observation.b2b,
            float(board_cost),
        )

    def collect(self, observation, *, deadline: float | None = None) -> Position:
        current = PublicObservation.read(observation)
        packets = _public_packets(current, self._previous, self._single_packet_limit)
        known_push = min(packets[0], _BOARD_ROWS) if packets else None
        last_position, last_candidate = self._previous or (None, None)
        try:
            board, known, pushed = _recover(
                current, self._previous, self._from_reset, deadline
            )
        except _BudgetExpired:
            board, known, _ = _recover(current, None, False, None)
            pushed = last_candidate.push_bounds

        if last_position is None:
            draws = (current.pieces[0], *current.pieces[2:])
            old_bags = (
                (_FULL_BAG,) if self._from_reset else tuple(range(1, _FULL_BAG + 1))
            )
            history = ()
        else:
            consumed = (
                2
                if last_candidate.is_hold and last_position.observation.pieces[1] == 0
                else 1
            )
            draws = current.pieces[-consumed:]
            old_bags = last_position.bag_remainders
            history = last_position.history[-(HISTORY_LENGTH - 1) :]
        bags = _remainder_after(old_bags, draws)
        feature_state = np.asarray(
            [current.b2b, current.combo, current.pending, *pushed, *([0] * 7)],
            dtype=np.float32,
        )
        features = PositionFeatures(
            board, known, np.asarray(current.pieces, dtype=np.int32), feature_state
        )
        event = feature_state.copy()
        event[5:11] = (*draws, *([0] * (6 - len(draws))))
        event[11] = len(bags)
        history += (event,)

        candidates: dict[tuple, Candidate] = {}
        cached = None
        active, hold, preview = current.pieces[:3]
        branches = [(active, False)]
        if active != hold:
            branches.append((hold or preview, True))
        complete, timed_out = bool(known.all()), False
        try:
            for enumerate_branch in (direct_locks, enumerate_locks):
                if enumerate_branch is enumerate_locks and not complete:
                    break
                for piece, use_hold in branches:
                    _check_time(deadline)
                    for lock in enumerate_branch(board, piece, use_hold):
                        _check_time(deadline)
                        identity = (use_hold, *lock[:4])
                        saved = candidates.get(identity)
                        if saved is not None and _action_order(saved) <= (
                            len(lock[4]),
                            lock[4],
                        ):
                            continue
                        candidate = self._candidate(
                            current,
                            board,
                            known,
                            piece,
                            use_hold,
                            lock,
                            deadline,
                            known_push,
                        )
                        candidates[identity] = candidate
                        if (
                            candidate.is_keep
                            and not candidate.certainly_dies
                            and (
                                cached is None
                                or _fallback_order(candidate) < _fallback_order(cached)
                            )
                        ):
                            cached = candidate
        except _BudgetExpired:
            complete, timed_out = False, True
        else:
            complete |= not candidates
        return Position(
            current,
            features,
            history,
            bags,
            tuple(sorted(candidates.values(), key=_action_order)),
            complete,
            cached,
            timed_out,
            packets,
        )

    def _select(self, position: Position, forecast) -> tuple[Candidate | None, str]:
        all_actions = position.candidates
        keeps = _possible_keeps(position)
        ranking = forecast.ranking_logits if forecast is not None else None
        if ranking is not None:
            forecast = None
        if position.coverage_complete and not all_actions:
            return None, "no_executable_move"
        if position.coverage_complete and all(
            candidate.certainly_dies for candidate in all_actions
        ):
            return min(all_actions, key=_fallback_order), "forced_loss"

        active = position.observation.b2b >= 0
        breaks = [
            candidate
            for candidate in all_actions
            if candidate.breaks and not candidate.certainly_dies
        ]
        scored = (
            {
                candidate.keys: i
                for i, candidate in enumerate(position.scored_candidates)
            }
            if forecast is not None
            else {}
        )
        group = "pending" if position.observation.pending else "no_pending"
        qualified = (
            group in self._groups
            and self._from_reset
            and (
                self._forecast_lock_limit is None
                or self._locks_seen < self._forecast_lock_limit
            )
        )

        def bounds(candidate: Candidate, *, spend: bool = False) -> tuple[float, float]:
            if candidate.certainly_dies:
                return 1.0, 1.0
            index = scored.get(candidate.keys)
            if index is None or (spend and not qualified):
                return 0.0, 1.0
            estimate = forecast.death_risk[index]
            if not np.isfinite(estimate) or not 0 <= estimate <= 1:
                return 0.0, 1.0
            margin = (
                self._risk_margin
                if spend
                else max(self._risk_margin, _RISK_IMPROVEMENT / 2)
            )
            return max(0.0, estimate - margin), min(1.0, estimate + margin)

        def earned(candidate: Candidate) -> float:
            index = scored.get(candidate.keys)
            future = forecast.residual_attack[index] if index is not None else 0.0
            return (candidate.immediate_productive or 0.0) + (
                future if np.isfinite(future) else 0.0
            )

        if active and position.coverage_complete and not keeps and breaks:
            chosen = min(
                breaks,
                key=lambda candidate: (
                    candidate.possibly_dies,
                    bounds(candidate)[1],
                    -earned(candidate),
                    _fallback_order(candidate),
                ),
            )
            if all(candidate.breaks for candidate in all_actions):
                return chosen, "forced_spend"
            if chosen.possibly_dies:
                return chosen, "uncertain_last_chance"
            return chosen, "immediate_rescue"
        if not keeps:
            return None, "unresolved_no_action"

        reason = (
            "keep"
            if active and position.coverage_complete
            else ("unresolved_keep" if active else "inactive")
        )
        if ranking is not None:
            if ranking.shape != (len(all_actions),) or not np.isfinite(ranking).all():
                return position.fallback, reason
            scores = dict(zip((candidate.keys for candidate in all_actions), ranking))
            return min(
                keeps,
                key=lambda candidate: self._ranking_order(
                    candidate, scores[candidate.keys], active
                ),
            ), reason
        if forecast is None:
            return position.fallback, reason
        if active and qualified and position.coverage_complete and breaks:
            lower = min(
                bounds(candidate, spend=True)[0]
                for candidate in all_actions
                if candidate.is_keep
            )
            licensed = [
                candidate
                for candidate in breaks
                if lower > _RISK_THRESHOLD
                and lower - bounds(candidate, spend=True)[1] > _RISK_IMPROVEMENT
            ]
            if licensed:
                return min(
                    licensed,
                    key=lambda candidate: (
                        bounds(candidate)[1],
                        -earned(candidate),
                        _action_order(candidate),
                    ),
                ), "forecast_rescue"

        best_upper = min(bounds(candidate)[1] for candidate in keeps)
        admissible = [
            candidate for candidate in keeps if bounds(candidate)[0] <= best_upper
        ]

        def keep_order(candidate: Candidate) -> tuple:
            index = scored.get(candidate.keys)
            activation_score = 0.0
            if not active:
                if candidate.b2b_bounds[0] >= 0 and not candidate.possibly_dies:
                    activation_score = 1.0
                elif index is not None and np.isfinite(forecast.activation[index]):
                    activation_score = float(
                        np.clip(forecast.activation[index], 0.0, 1.0)
                    )
            return -activation_score, -earned(candidate), _action_order(candidate)

        return min(admissible, key=keep_order), reason

    def select_fallback(self, position: Position) -> tuple[Candidate | None, str]:
        """Select a placement using exact public evidence and the fallback order."""
        return self._select(position, None)

    def _ranking_order(self, candidate: Candidate, score: float, active: bool) -> tuple:
        return (
            candidate.possibly_dies,
            not active and candidate.b2b_bounds[0] < 0,
            -score,
            _fallback_order(candidate),
        )

    def inference_inputs(self, position: Position):
        return position.inputs

    def inference_admission(self, position: Position, reason: str) -> tuple[bool, str]:
        """Return whether to score the position and the applicable fallback reason."""
        keeping = reason in {"keep", "unresolved_keep", "inactive"}
        rescuing = reason in {
            "immediate_rescue",
            "uncertain_last_chance",
            "forced_spend",
        }
        ranking = bool(getattr(self.predictor, "ranking", False))
        if keeping and ranking and len(position.candidates) > CANDIDATE_CAPACITY:
            return False, "candidate_capacity_fallback"
        return self.predictor is not None and (
            keeping or (rescuing and not ranking)
        ), reason

    def decide(self, observation) -> Decision:
        start = perf_counter()
        deadline = start + _BUDGET - _OUTPUT_RESERVE
        position = self.collect(observation, deadline=deadline)
        certified = self.select_fallback(position)
        candidate, reason = certified
        used_inference = inference_attempted = False
        allowed, reason = self.inference_admission(position, reason)
        if allowed:
            if perf_counter() < deadline and position.scored_candidates:
                inputs = self.inference_inputs(position)
                if perf_counter() < deadline:
                    inference_attempted = True
                    try:
                        forecast = self.predictor.predict(inputs, deadline)
                    except OSError:
                        forecast = None
                    if forecast is not None and perf_counter() < deadline:
                        candidate, reason = self._select(position, forecast)
                        used_inference = True
        if position.timed_out or perf_counter() >= deadline:
            used_inference = False
            candidate, reason = certified
            if reason not in {
                "forced_loss",
                "no_executable_move",
                "immediate_rescue",
                "uncertain_last_chance",
                "forced_spend",
            }:
                candidate = position.fallback
                reason = (
                    "deadline_fallback"
                    if candidate is not None
                    else "deadline_no_action"
                )
        if candidate is not None:
            self.commit(position, candidate)
        elapsed = perf_counter() - start
        return Decision(
            candidate,
            reason,
            elapsed * 1000,
            position.coverage_complete,
            elapsed > _BUDGET,
            used_inference,
            inference_attempted,
        )
