"""Plan executable placements from the current board and five public previews."""

from copy import copy
from dataclasses import replace
from operator import index
from time import perf_counter

import numpy as np

from .controller import Controller, Position


class PreviewController(Controller):
    """Use the public preview to choose among safe bank-preserving locks."""

    def __init__(self, *, depth=5, width=16, **kwargs):
        super().__init__(**kwargs)
        self.depth = index(depth)
        self.width = index(width)
        if not 1 <= self.depth <= 5 or not 1 <= self.width <= 128:
            raise ValueError(
                "Expected a preview depth of 1–5 and a beam width of 1–128"
            )
        self.last_completed_depth = 0

    def reset(self) -> None:
        super().reset()
        self.last_completed_depth = 0

    def fork(self):
        return copy(self)

    def collect(self, observation, *, deadline: float | None = None) -> Position:
        position = super().collect(observation, deadline=deadline)
        self.last_completed_depth = 0
        current = position.observation
        if (
            current.pending
            or not position.coverage_complete
            or position.fallback is None
        ):
            return position

        candidates = [
            candidate
            for candidate in position.candidates
            if candidate.is_keep and not candidate.possibly_dies
        ]
        if len(candidates) < 2:
            return position
        active, hold, *queue = current.pieces
        roots = [(candidate.is_hold, *candidate.placement) for candidate in candidates]
        seconds = -1.0 if deadline is None else deadline - perf_counter() - 0.003
        if deadline is not None and seconds <= 0:
            return position
        reached, scores = self._scorer.preview_scores(
            position.features.board,
            active,
            hold,
            queue,
            current.b2b,
            current.combo,
            -1 if self.max_holes is None else self.max_holes,
            roots,
            self.depth,
            self.width,
            seconds,
        )
        self.last_completed_depth = reached
        if reached:
            return replace(position, fallback=candidates[int(np.argmax(scores))])
        return position
