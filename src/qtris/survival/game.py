"""Matched exogenous-pressure games using the environment's real key playback."""

from copy import copy, deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
from TetrisEnv.PyTetrisEnv import PyTetrisEnv, _surge_segments

DEADLINE_MS = 100


def latency_summary(timings: list[float]) -> dict[str, float]:
    median, p95, p99, maximum = np.percentile(timings, [50, 95, 99, 100]).tolist()
    return {"median": median, "p95": p95, "p99": p99, "max": maximum}


@dataclass(frozen=True)
class PressureLaw:
    chance: float = 0.0
    traces: tuple[Path, ...] = ()

    def __post_init__(self):
        if not 0 <= self.chance <= 1:
            raise ValueError("garbage chance must be in [0, 1]")

    @property
    def name(self):
        if self.traces:
            return "trace-cap10-wave-gt6-v1"
        chance = float(self.chance) or 0.0
        return f"chance-{chance}-uniform1to4-v1"

    @property
    def reference_id(self):
        digest = sha256(self.name.encode())
        for path in self.traces:
            digest.update(sha256(path.read_bytes()).digest())
        return digest.hexdigest()

    def chance_event(self, rng):
        rows = rng.randint(1, 4) if rng.random() < self.chance else 0
        return ((rows,) if rows else ()), rng.randrange(10)

    def events(self, seed, length):
        rng = Random(f"qtris-pressure-v1/{seed}")
        trace = None
        source = None
        offset = 0
        if self.traces:
            path = rng.choice(self.traces)
            trace = np.load(path, allow_pickle=False)
            if trace.ndim != 1 or not len(trace) or not np.isfinite(trace).all():
                raise ValueError(f"invalid attack trace {path}")
            source = sha256(path.read_bytes()).hexdigest()
            offset = rng.randrange(len(trace))
        events = []
        for step in range(length):
            if trace is None:
                events.append(self.chance_event(rng))
                continue
            rows = int(np.clip(trace[(offset + step) % len(trace)], 0, 10))
            waves = _surge_segments(rows) if rows else ()
            events.append((tuple(waves), rng.randrange(10)))
        return tuple(events), source


class MatchedEnv(PyTetrisEnv):
    """Apply the same pre-drawn arrival on a given lock in every alternative."""

    def __init__(self, seed, law, length, *, max_len=15):
        self._pressure_law = law
        self._pressure_seed = f"qtris-pressure-v1/{seed}"
        self._pressure_rng = None
        if length is None:
            if law.traces:
                raise ValueError("Trace playback requires a finite horizon")
            if law.chance:
                self._pressure_rng = Random(self._pressure_seed)
            self.arrivals = self.trace_source = None
        else:
            self.arrivals, self.trace_source = law.events(seed, length)
        super().__init__(
            queue_size=5,
            max_holes=50,
            max_steps=None,
            max_len=max_len,
            pathfinding=False,
            seed=seed - 1,
            idx=0,
            use_shaping=False,
            garbage_push_delay=1,
        )
        self.reset()

    def _reset(self):
        if self._pressure_rng is not None:
            self._pressure_rng.seed(self._pressure_seed)
        return super()._reset()

    def _add_to_garbage_queue(self):
        if self.arrivals is not None:
            segments, hole = self.arrivals[self._step_num - 1]
        elif self._pressure_rng is not None:
            segments, hole = self._pressure_law.chance_event(self._pressure_rng)
        else:
            return
        for rows in segments:
            self._garbage_queue.append((rows, hole, self._garbage_push_delay))

    def fork(self):
        branch = copy(self)
        for attr in (
            "_board",
            "_vis_board",
            "_active_piece",
            "_next_bag",
            "_queue",
            "_scorer",
            "_random",
            "_tetrio_rng",
            "_garbage_queue",
            "_pressure_rng",
        ):
            setattr(branch, attr, deepcopy(getattr(self, attr)))
        return branch

    def public(self):
        return public_view(self._create_observation())

    def play(self, keys):
        if self._episode_ended:
            raise RuntimeError("cannot play after own death")
        before = self._scorer._b2b
        old_combo = self._scorer._combo
        before_pending = self._get_total_garbage()
        ts = self.step(
            keys if isinstance(keys, np.ndarray) else serialize(keys, self._max_len)
        )
        bank = self._scorer._b2b
        attack = int(ts.reward["attack"])
        lines = int(ts.reward["clear"])
        productive = attack if bank > before else 0
        # Each positive pre-combo base in Scorer.judge maps strictly increasingly
        # to its multiplied score at fixed combo, including integer rounding.
        base = (
            (4 * productive + 3 + old_combo) // (4 + old_combo)
            if old_combo > 0
            else productive
        )
        if (
            before < 0
            and bank >= 0
            and lines == 1
            and old_combo > 0
            and attack == int(np.log1p(1.25 * old_combo))
        ):
            base = 0
        broke = before >= 0 and bank == -1
        surge = surge_potential(before) if broke else 0
        return Lock(
            observation=public_view(ts.observation),
            died=bool(ts.is_last()),
            bank=bank,
            lines=lines,
            attack=attack,
            productive=productive,
            combo_uplift=productive - base,
            broke=broke,
            surge=surge,
            outgoing_on_surge=max(0, attack - before_pending) if surge else 0,
        )


def surge_potential(bank):
    """Return the surge bonus payable by breaking this B2B bank."""
    return bank if bank >= 4 else 0


def public_view(raw, prefix=""):
    return {
        name: raw[prefix + name] for name in ("board", "pieces", "b2b_combo_garbage")
    }


def timed_choice(policy, observation, *, max_len=15):
    """Measure the deployed interface through serialization of the actual key buffer."""
    start = perf_counter()
    decision = policy.decide(observation)
    action = serialize(decision.keys, max_len) if decision.keys else None
    elapsed_ms = (perf_counter() - start) * 1000
    if elapsed_ms > DEADLINE_MS:
        action = None
    return decision, action, elapsed_ms


def serialize(keys, max_len=15):
    if not keys or len(keys) > max_len or keys[-1] != 10 or keys.count(10) != 1:
        raise ValueError("expected one executable lock ending in HARD_DROP")
    out = np.full(max_len, 11, dtype=np.int64)
    out[: len(keys)] = keys
    return out


@dataclass(frozen=True)
class Lock:
    observation: dict
    died: bool
    bank: int
    lines: int
    attack: int
    productive: int
    combo_uplift: int
    broke: bool
    surge: int
    outgoing_on_surge: int
