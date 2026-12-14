"""Measure host CPU time and Python GC around a public decision's key return."""

from collections import deque
from dataclasses import dataclass, field
import gc
from threading import get_native_id
from time import perf_counter_ns, thread_time_ns


def stamp():
    return perf_counter_ns(), thread_time_ns()


def milliseconds(nanoseconds):
    return nanoseconds * 1e-6


def duration(start, end):
    return dict(
        wall_ms=milliseconds(end[0] - start[0]),
        thread_cpu_ms=milliseconds(end[1] - start[1]),
    )


@dataclass
class WorkerSpan:
    episode: int
    decision: int
    native_thread: int | None = None
    start: tuple | None = None
    end: tuple | None = None

    def report(self, opened, closed):
        start, end = self.start, self.end
        finished = end is not None and end[0] <= closed
        stop = end[0] if finished else closed
        return dict(
            originating_episode=self.episode,
            originating_decision=self.decision,
            native_thread=self.native_thread,
            started_by_key_return=start is not None and start[0] <= closed,
            finished_by_key_return=finished,
            start_offset_ms=milliseconds(start[0] - opened) if start else None,
            wall_overlap_ms=milliseconds(max(0, stop - max(opened, start[0])))
            if start
            else 0.0,
            full_thread_cpu_ms=duration(start, end)["thread_cpu_ms"]
            if finished
            else None,
        )


@dataclass
class DecisionSpan:
    index: int
    marks: list = field(default_factory=list)
    worker: WorkerSpan | None = None


class KeyReturnProbe:
    """Record timing for the caller, worker and process-wide GC intervals."""

    def __init__(self):
        self._active_gc = {}
        self._finished_gc = deque()
        self._current = None
        self._latest_worker = None
        self._callback = self._gc
        self._episode = 1
        self.rows = []

    def __enter__(self):
        gc.callbacks.append(self._callback)
        return self

    def __exit__(self, *_):
        gc.callbacks.remove(self._callback)

    def _gc(self, phase, info):
        time = stamp()
        thread = get_native_id()
        key = thread, info["generation"]
        if phase == "start":
            self._active_gc[key] = time
        elif phase == "stop":
            start = self._active_gc.pop(key, None)
            if start is not None:
                self._finished_gc.append((key, start, time, info.get("collected", 0)))

    def mark(self, name):
        if self._current is not None:
            self._current.marks.append((name, stamp()))

    def bind_worker(self, function):
        frame = self._current
        if frame is None:
            return function
        span = WorkerSpan(self._episode, frame.index)
        frame.worker = self._latest_worker = span

        def invoke(*args):
            span.native_thread = get_native_id()
            span.start = stamp()
            try:
                return function(*args)
            finally:
                span.end = stamp()

        return invoke

    def note_busy_worker(self):
        if self._current is not None:
            self._current.worker = self._latest_worker

    def choose(self, controller, observation, serialize):
        frame = DecisionSpan(len(self.rows) + 1)
        self._current = frame
        opened = stamp()
        try:
            decision = controller.decide(observation)
            decided = stamp()
            keys = serialize(decision.keys) if decision.keys else None
            closed = stamp()
        finally:
            self._current = None
        worker = (
            None if frame.worker is None else frame.worker.report(opened[0], closed[0])
        )
        pauses = self._overlapping_gc(opened[0], closed[0])
        timing = duration(opened, closed)
        self.rows.append(
            dict(
                decision=frame.index,
                reason=decision.reason,
                keys_ready=keys is not None,
                native_thread=get_native_id(),
                decision_cpu_and_wall=duration(opened, decided),
                serialization_cpu_and_wall=duration(decided, closed),
                key_return_cpu_and_wall=timing,
                marks=[
                    dict(name=name, **duration(opened, mark))
                    for name, mark in frame.marks
                ],
                worker=worker,
                gc_overlap_ms=sum(pause["overlap_ms"] for pause in pauses),
                gc_pauses=pauses,
            )
        )
        return decision, keys, timing["wall_ms"]

    def _overlapping_gc(self, start, end):
        while self._finished_gc and self._finished_gc[0][2][0] <= start:
            self._finished_gc.popleft()
        active = self._active_gc.copy()
        pauses = [
            (key, opened, closed, collected)
            for key, opened, closed, collected in tuple(self._finished_gc)
            if opened[0] < end
        ]
        finished = {(key, opened) for key, opened, _, _ in pauses}
        pauses.extend(
            (key, opened, None, None)
            for key, opened in active.items()
            if opened[0] < end and (key, opened) not in finished
        )
        return [
            dict(
                native_thread=thread,
                generation=generation,
                start_offset_ms=milliseconds(opened[0] - start),
                overlap_ms=milliseconds(
                    max(
                        0,
                        min(closed[0] if closed else end, end) - max(opened[0], start),
                    )
                ),
                thread_cpu_ms=duration(opened, closed)["thread_cpu_ms"]
                if closed
                else None,
                collected=collected,
                finished_by_key_return=bool(closed and closed[0] <= end),
            )
            for (thread, generation), opened, closed, collected in pauses
        ]

    def drain(self):
        rows, self.rows = self.rows, []
        self._episode += 1
        return rows
