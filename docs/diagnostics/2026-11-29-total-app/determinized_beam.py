"""Play the archived native beam using public seven-bag determinizations."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import blake2b
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from deep_beam_labels import action_representatives, public_queue, scenario_ranks
from improve_pairs import reveal
from native_preview import payable, rank_fallback
from offline_frontier import BITS, classify_productive, native_modules, piece_stream

COLS = np.arange(10)
SHAPES = (
    ((0, 15, 0, 0), (4, 4, 4, 4), (0, 0, 15, 0), (2, 2, 2, 2)),
    ((1, 7, 0), (6, 2, 2), (0, 7, 4), (2, 2, 3)),
    ((4, 7, 0), (2, 2, 6), (0, 7, 1), (3, 2, 2)),
    ((6, 6),) * 4,
    ((6, 3, 0), (2, 6, 4), (0, 6, 3), (1, 3, 2)),
    ((2, 7, 0), (2, 6, 2), (0, 7, 2), (2, 3, 2)),
    ((3, 6, 0), (4, 6, 2), (0, 3, 6), (2, 3, 1)),
)


def shape_aliases():
    result = {}
    for piece, rotations in enumerate(SHAPES, 1):
        forms = []
        for rows in rotations:
            occupied = [
                (y, x) for y, row in enumerate(rows) for x in range(4) if row & (1 << x)
            ]
            ymin = min(y for y, _ in occupied)
            xmin = min(x for _, x in occupied)
            forms.append((tuple((y - ymin, x - xmin) for y, x in occupied), ymin))
        for rotation, (shape, ymin) in enumerate(forms):
            result[piece, rotation] = tuple(
                (i, ymin - other_ymin)
                for i, (other, other_ymin) in enumerate(forms)
                if shape == other
            )
    return result


ALIASES = shape_aliases()


@dataclass(frozen=True)
class Config:
    name: str
    teacher_depth: int
    teacher_width: int
    samples: int
    privileged: bool = False
    proposal_seed: int = 614371
    teacher_exact_locks: bool = False
    teacher_keep_bank: bool = False
    teacher_max_holes: int | None = None


CONFIGS = {
    c.name: c
    for width in (16, 48)
    for c in (
        Config(f"public1-w{width}", 10, width, 1),
        Config(f"public3-w{width}", 10, width, 3),
        Config(f"privileged10-w{width}", 10, width, 1, privileged=True),
        Config(f"observed5-w{width}", 5, width, 1),
    )
}


@dataclass(frozen=True)
class PublicRoot:
    board: np.ndarray
    pieces: np.ndarray
    bank: int
    combo: int
    remaining: int
    lock: int

    @property
    def seed(self):
        raw = (
            self.board.astype("<u2", copy=False).tobytes()
            + self.pieces.astype("u1").tobytes()
        )
        counters = np.array([self.bank, self.combo, self.remaining], dtype="<i4")
        return int.from_bytes(
            blake2b(raw + counters.tobytes(), digest_size=8).digest(), "little"
        )


def legal_tail(remaining, seed, length):
    rng = np.random.default_rng(seed)
    pieces = np.arange(1, 8, dtype=np.int32)
    available = pieces[(remaining & (1 << (pieces - 1))) != 0]
    result = list(rng.permutation(available))
    while len(result) < length:
        result.extend(rng.permutation(pieces))
    return np.array(result[:length], dtype=np.int32)


def root_aliases(batch, root, fallback):
    direct, _ = action_representatives(
        batch, 0, len(batch.moves), root.bank, tuple(batch.moves[fallback])
    )
    mapped = dict(direct)
    active, hold, preview = map(int, root.pieces[:3])
    for (swap, rot, col, landing, spin), slot in direct.items():
        kind = (hold or preview) if swap else active
        for other_rot, row_shift in ALIASES[kind, rot]:
            alias = swap, other_rot, col, landing + row_shift, spin
            if alias in mapped and mapped[alias] != slot:
                raise RuntimeError(
                    "Equivalent legacy rotations mapped to different exact outcomes"
                )
            mapped[alias] = slot
    return mapped, len(set(direct.values()))


class Beam:
    def __init__(self, engine, search):
        self.engine = engine
        self.search = search

    def public_decision(self, root, config):
        if config.privileged:
            raise ValueError(
                "Privileged mode requires the separate reference entry point"
            )

        def scenarios():
            passed = set()
            index = 0
            while len(passed) < config.samples:
                queue, seen = public_queue(root, config, index, legal_tail)
                index += 1
                if queue.tobytes() in passed:
                    continue
                passed.add(queue.tobytes())
                yield queue, seen

        return self._choose(root, config, scenarios())

    def privileged_decision(self, root, config, real_queue):
        if (
            not config.privileged
            or len(real_queue) != 10
            or not np.array_equal(real_queue[:5], root.pieces[2:])
        ):
            raise ValueError("Expected a matching real ten-preview reference root")
        remaining = reveal(root.remaining, real_queue[5:])
        seen = ((127 ^ remaining) << 1) if remaining else 0
        return self._choose(root, config, [(real_queue, seen)])

    def _choose(self, root, config, scenarios):
        batch = self.engine.enumerate(
            root.board[None, :], root.pieces[None, :], [root.bank], [root.combo]
        )
        if not len(batch.moves):
            return batch, None, {"reason": "no_executable_move"}
        baseline = rank_fallback(batch, root.bank)
        post_bank, _, _, _, died = batch.effects[baseline]
        if died or post_bank < root.bank:
            reason = "forced_loss" if died else "immediate_rescue"
            return batch, baseline, {"reason": reason}

        matches, unique = root_aliases(batch, root, baseline)
        if unique < 2:
            return (
                batch,
                baseline,
                {"reason": "one_exact_outcome", "eligible_outcomes": unique},
            )
        board = ((root.board[:, None] >> COLS) & 1).astype(bool)
        votes, support = Counter(), Counter()
        audits = []
        for queue, seen in scenarios:
            ranks, audit = scenario_ranks(
                self.search, board, root, queue, seen, matches, config
            )
            audits.append(audit)
            for slot, rank in ranks.items():
                votes[slot] += 1 / rank
                support[slot] += 1
        if not votes:
            return (
                batch,
                baseline,
                dict(
                    reason="no_mapped_search_path",
                    scenarios=audits,
                    eligible_outcomes=unique,
                ),
            )
        choice = min(votes, key=lambda slot: (-votes[slot], -support[slot], slot))
        return (
            batch,
            choice,
            dict(
                reason="beam",
                selected_vote=votes[choice] / len(audits),
                selected_support=support[choice],
                scenarios=audits,
                eligible_outcomes=unique,
            ),
        )


def run(policy, rng, seed, config, steps, trace):
    stream = piece_stream(rng, seed, steps + 13)
    board = np.zeros(40, dtype=np.uint16)
    hold = draw = 0
    bank = combo = -1
    remaining = reveal(0, stream[:6])
    counts, reasons, search_totals = Counter(), Counter(), Counter()
    history, timings = [], []
    died = False
    locks = 0
    for lock in range(steps):
        started = perf_counter()
        public = np.array(
            [stream[draw], hold, *stream[draw + 1 : draw + 6]], dtype=np.int32
        )
        root = PublicRoot(board, public, bank, combo, remaining, lock)
        if config.privileged:
            batch, selected, audit = policy.privileged_decision(
                root, config, stream[draw + 1 : draw + 11]
            )
        else:
            batch, selected, audit = policy.public_decision(root, config)
        keys = None if selected is None else batch.keys[selected].astype(np.int64)
        elapsed = (perf_counter() - started) * 1000
        timings.append(elapsed)
        reasons[audit["reason"]] += 1
        scenarios = audit.get("scenarios", ())
        search_totals["calls"] += len(scenarios)
        search_totals["calls_with_mapped_outcome"] += sum(
            bool(row.get("top_slots")) for row in scenarios
        )
        search_totals["truncated_exports"] += sum(
            row.get("truncated", False) for row in scenarios
        )
        if selected is None:
            break
        locks += 1
        move = batch.moves[selected]
        post_bank, post_combo, rows, attack, death_flag = map(
            int, batch.effects[selected]
        )
        died = bool(death_flag)
        after = batch.boards[selected]
        broke = bank >= 0 and post_bank < 0
        surge = bank if broke and bank >= 4 else 0
        name, uplift, difficult = classify_productive(
            rows, int(move[4]), bank, post_bank, attack - surge, int(BITS[after].sum())
        )
        counts[name] += 1
        counts["realized_attack"] += attack
        counts["productive_attack"] += attack if difficult else 0
        counts["breaks"] += broke
        counts["activations"] += bank < 0 <= post_bank
        counts["combo_uplift"] += uplift
        counts["surge_paid"] += surge
        counts["rows"] += rows
        if trace:
            history.append(
                dict(
                    lock=lock,
                    board=board.tolist(),
                    pieces=public.tolist(),
                    remainder_mask=remaining,
                    bank=bank,
                    combo=combo,
                    move=move.tolist(),
                    keys=keys.tolist(),
                    post_board=after.tolist(),
                    effects=batch.effects[selected].tolist(),
                    elapsed_ms=elapsed,
                    combo_uplift=uplift,
                    **audit,
                )
            )
        next_draw = draw + 1 + (hold == 0 and bool(move[0]))
        remaining = reveal(remaining, stream[draw + 6 : next_draw + 6])
        hold = int(batch.next_pieces[selected, 1])
        if stream[next_draw] != batch.next_pieces[selected, 0]:
            raise RuntimeError("Native replay consumed the wrong procedural pieces")
        draw, board, bank, combo = next_draw, after, post_bank, post_combo
        if died:
            break
    payable_bank = payable(bank)
    cashable = 0 if died else payable_bank
    gross = counts["realized_attack"]
    result = dict(
        seed=seed,
        locks=locks,
        own_death=died,
        survived_cap=locks == steps and not died,
        breaks=counts["breaks"],
        terminal_bank=bank,
        terminal_payable_bank=payable_bank,
        cashable_ending_bank=cashable,
        realized_attack=gross,
        realized_plus_cashable_app=(gross + cashable) / locks if locks else None,
        productive_app=counts["productive_attack"] / locks if locks else None,
        combo_uplift=counts["combo_uplift"],
        counts=dict(counts),
        reasons=dict(reasons),
        search=dict(search_totals),
        over_100ms=sum(t > 100 for t in timings),
        timing_ms=dict(
            zip(
                ("median", "p95", "p99", "max"),
                np.percentile(timings, [50, 95, 99, 100]).tolist(),
            )
        )
        if timings
        else {},
    )
    if trace:
        result["trajectory"] = history
    return result


def aggregate(rows):
    locks = sum(row["locks"] for row in rows)
    attack = sum(row["realized_attack"] for row in rows)
    bank = sum(row["cashable_ending_bank"] for row in rows)
    return dict(
        games=len(rows),
        locks=locks,
        own_deaths=sum(row["own_death"] for row in rows),
        survived_cap=sum(row["survived_cap"] for row in rows),
        survived_cap_no_breaks=sum(
            row["survived_cap"] and not row["breaks"] for row in rows
        ),
        breaks=sum(row["breaks"] for row in rows),
        gross_attack=attack,
        cashable_ending_bank=bank,
        realized_plus_cashable_app=(attack + bank) / locks if locks else None,
        over_100ms=sum(row["over_100ms"] for row in rows),
        max_decision_ms=max(
            (row["timing_ms"].get("max", 0) for row in rows), default=0
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--config", choices=list(CONFIGS), action="append")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--teacher-exact-locks", action="store_true")
    p.add_argument("--teacher-keep-bank", action="store_true")
    p.add_argument("--teacher-max-holes", type=int)
    args = p.parse_args()
    if args.output.exists() or not (
        0 <= args.seed <= args.seed + args.games - 1 < 2**31 - 1
        and 1 <= args.steps <= 32760
        and 1 <= args.threads <= 16
    ):
        p.error("Choose a fresh output and valid seed, lock and thread counts")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    engine, rng = native_modules()
    native_search = import_module("_offline_qtris_native.CB2BSearch").CB2BSearch()
    policy = Beam(engine(), native_search)
    report = dict(
        method=(
            "Native zero-garbage playback. One or three independent legal bag continuations "
            "supply public depth-10 hypotheses. The privileged controls use ten true previews. "
            "Only exact live preserving roots receive beam votes. Timing through ready keys is measured "
            "without an interruptible deadline in the archived search."
        ),
        threads=args.threads,
        games={},
    )
    for name in dict.fromkeys(args.config or CONFIGS):
        config = replace(
            CONFIGS[name],
            teacher_exact_locks=args.teacher_exact_locks,
            teacher_keep_bank=args.teacher_keep_bank,
            teacher_max_holes=args.teacher_max_holes,
        )
        rows = []
        for seed in range(args.seed, args.seed + args.games):
            row = run(policy, rng, seed, config, args.steps, not args.summary_only)
            rows.append(row)
            print(
                name,
                seed,
                row["locks"],
                row["own_death"],
                row["realized_plus_cashable_app"],
                row["timing_ms"].get("max"),
                flush=True,
            )
        report["games"][name] = dict(
            config=vars(config), aggregate=aggregate(rows), episodes=rows
        )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
