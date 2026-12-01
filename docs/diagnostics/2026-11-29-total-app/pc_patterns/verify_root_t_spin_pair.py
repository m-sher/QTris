"""Check matched T-spin-root games, including every played supplemental placement."""

import argparse
from collections import Counter
from ctypes import CDLL, POINTER, byref, c_double, c_int, c_void_p
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from chain_audit import landing, payable, shapes_and_kicks
from known_book_keycheck import core
from paired_seed_bootstrap import bootstrap
from visible_survival_audit import real_replay


MATCHED = (
    "checkpoint_sha256",
    "book_sha256",
    "overlay_sha256",
    "boundary_overlay_sha256",
    "opening_table_sha256",
    "library_sha256",
    "repair_library_sha256",
    "salvage_library_sha256",
    "cap",
    "seeds",
    "sims",
    "leaves",
    "worlds",
    "total_attack_credit",
    "decision_ms",
    "planner_ms",
    "fallback_ms",
    "finish_ms",
    "deadline_ms",
    "enforce_deadline",
    "prefetch_forced_exit",
    "anytime_book",
    "fallback_finish",
    "warm_credit_target",
)


class Roots:
    def __init__(self, library, rules):
        native = CDLL(str(library.resolve()))
        self.legacy = native.mcts_debug_enum
        self.legacy.argtypes = [c_void_p, *[c_int] * 5, c_void_p]
        self.legacy.restype = c_int
        self.added = native.probe_complete_root
        self.added.argtypes = [c_void_p, *[c_int] * 5, c_void_p, POINTER(c_double)]
        self.added.restype = c_int
        self.descriptors = np.empty((128, 5), dtype=np.int32)
        self.rules = rules

    def offers(self, before, event, bank, combo):
        active, hold, preview = event["pieces_before"][:3]
        packed = np.array(before, np.uint16)
        timing = c_double()
        return self.added(
            packed.ctypes.data,
            active,
            hold,
            preview,
            bank,
            combo,
            self.descriptors.ctypes.data,
            byref(timing),
        )

    def new_move(self, before, event, bank, combo):
        if event["decision_reason"] != "anytime_mcts" or event["effect"][0] <= bank:
            return False
        active, hold, preview = event["pieces_before"][:3]
        keys = event["keys"][: event["keys"].index(10) + 1]
        swap = keys[0] == 1
        piece = (hold or preview) if swap else active
        if piece != 6:
            return False
        pose, _ = landing(before, piece, keys[swap:], self.rules)
        if not pose[-1]:
            return False
        packed = np.array(before, np.uint16)
        chosen = (swap, *pose)
        self.legacy(
            packed.ctypes.data,
            40,
            active,
            hold,
            preview,
            15,
            self.descriptors.ctypes.data,
        )
        if np.any(np.all(self.descriptors == chosen, axis=1)):
            return False
        timing = c_double()
        count = self.added(
            packed.ctypes.data,
            active,
            hold,
            preview,
            bank,
            combo,
            self.descriptors.ctypes.data,
            byref(timing),
        )
        assert np.any(np.all(self.descriptors[:count] == chosen, axis=1))
        return True


def verify_game(game, cap, treatment, roots, env):
    assert game["complete_root_t_spins"] == treatment
    trajectory = game["trajectory"]
    assert len(trajectory) == game["locks"]
    real_replay(game, len(trajectory), [], roots.rules, env, legal=False)
    assert game["own_death"] == bool(trajectory[-1]["effect"][4])
    bank = combo = -1
    board = (0,) * 40
    new, tally = [], Counter()
    for i, event in enumerate(trajectory, 1):
        after_bank, after_combo, lines, attack, dead = event["effect"]
        tally.update(
            generated=attack,
            breaks=bank >= 0 and after_bank == -1,
            pcs=bool(lines and not any(event["board"])),
        )
        if event["decision_reason"] == "anytime_mcts":
            tally["roots_with_supplemental"] += bool(
                roots.offers(board, event, bank, combo)
            )
        if roots.new_move(board, event, bank, combo):
            assert treatment and not dead
            new.append(
                dict(
                    lock=i,
                    keys=event["keys"],
                    rows=lines,
                    generated=attack,
                    payable_growth=payable(after_bank) - payable(bank),
                    completed_sims=game["completed_simulations_by_decision"][i - 1],
                )
            )
        board, bank, combo = tuple(event["board"]), after_bank, after_combo
    assert (
        tally["generated"] == game["realized_attack"]
        and tally["breaks"] == game["breaks"]
    )
    assert bank == game["terminal_bank"]
    paid = None if game["censored"] else 0 if game["own_death"] else payable(bank)
    assert paid == game["cashable_terminal_surge_potential"]
    timings = game["timings"]
    assert game["misses"] == sum(v > 100 for v in timings)
    assert all(0 < v <= 100 for v in timings[: len(trajectory)])
    return dict(
        seed=game["seed"],
        locks=len(trajectory),
        generated=tally["generated"],
        payable=paid,
        breaks=tally["breaks"],
        pcs=tally["pcs"],
        roots_with_supplemental=tally["roots_with_supplemental"],
        completed=len(trajectory) == cap and not game["own_death"],
        dead=game["own_death"],
        censored=game["censored"],
        misses=game["misses"],
        max_serialized_ms=max(timings),
        supplemental=new,
    )


def first_difference(a, b, roots):
    board, bank, combo = (0,) * 40, -1, -1
    for i, (x, y) in enumerate(zip(a["trajectory"], b["trajectory"]), 1):
        fields = "board", "pieces_after", "effect"
        if any(x[k] != y[k] for k in fields):
            assert x["pieces_before"] == y["pieces_before"]
            return dict(
                lock=i,
                control=x["decision_reason"],
                treatment=y["decision_reason"],
                control_completed_sims=a["completed_simulations_by_decision"][i - 1],
                treatment_completed_sims=b["completed_simulations_by_decision"][i - 1],
                root_supplemental_count=roots.offers(board, y, bank, combo),
            )
        board, bank, combo = x["board"], *x["effect"][:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "reference", "library", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    reference = args.reference.read_bytes()
    panel = json.loads(raw)
    anchor = json.loads(reference)
    assert all(panel[k] == anchor[k] for k in MATCHED)
    cap = panel["cap"]
    seeds = panel["seeds"]
    assert len(seeds) == len(set(seeds)) == 8 and cap == 512
    order = panel["paired_root_t_spins"]["order"]
    arms = ("control_episodes", "episodes")
    assert order == [
        [arm, seed]
        for i, seed in enumerate(seeds)
        for arm in (arms if i % 2 == 0 else arms[::-1])
    ]
    pair = list(zip(*(panel[arm] for arm in arms), strict=True))
    assert len(pair) == len(seeds)
    rules, env = shapes_and_kicks(), core()
    roots = Roots(args.library, rules)
    games = []
    for seed, (control, treatment) in zip(seeds, pair, strict=True):
        assert control["seed"] == treatment["seed"] == seed
        results = [
            verify_game(g, cap, on, roots, env)
            for on, g in enumerate((control, treatment))
        ]
        first = first_difference(control, treatment, roots)
        later = results[1]["supplemental"]
        changed_by_added = first is not None and any(
            r["lock"] == first["lock"] for r in later
        )
        games.append(
            dict(
                seed=seed,
                first=first,
                first_uses_supplemental=changed_by_added,
                control=results[0],
                treatment=results[1],
            )
        )
    report = dict(
        source_sha256=sha256(raw).hexdigest(),
        reference_sha256=sha256(reference).hexdigest(),
        verified_locks=sum(
            g[a]["locks"] for g in games for a in ("control", "treatment")
        ),
        games=games,
        totals={},
    )
    for arm in ("control", "treatment"):
        rows = [g[arm] for g in games]
        totals = {
            k: sum(row[k] or 0 for row in rows)
            for k in (
                "locks",
                "generated",
                "payable",
                "pcs",
                "breaks",
                "misses",
                "dead",
                "completed",
                "censored",
                "roots_with_supplemental",
            )
        }
        totals["max_serialized_ms"] = max(row["max_serialized_ms"] for row in rows)
        totals["supplemental_count"] = sum(len(row["supplemental"]) for row in rows)
        totals["scheduled_app"] = (
            (totals["generated"] + totals["payable"]) / (cap * len(seeds))
            if not totals["censored"]
            else None
        )
        report["totals"][arm] = totals
    if all(not g[a]["censored"] for g in games for a in ("control", "treatment")):
        gains = [
            g["treatment"]["generated"]
            + g["treatment"]["payable"]
            - g["control"]["generated"]
            - g["control"]["payable"]
            for g in games
        ]
        report["paired_credit_gains"] = gains
        report["paired_seed_scheduled_app_95"] = bootstrap(gains, cap * len(seeds))
    assert "tensorflow" not in sys.modules
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
    print(report["totals"], flush=True)


if __name__ == "__main__":
    main()
