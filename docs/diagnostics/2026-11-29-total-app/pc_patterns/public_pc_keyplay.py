"""Play public six- and seven-lock perfect-clear certificates with Sold PC18."""

import argparse
from collections import Counter, deque
from contextlib import contextmanager
import json
from hashlib import file_digest
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from bridge_teacher import Database, State, credit
from chain_frontier import offline
from public_pc_bridge import routes, visible
from retro_book import ALL, bit
from retro_sold import summary


class PublicPC:
    def __init__(self, engine, db, args):
        self.engine = engine
        self.db = db
        self.args = args
        self.events = deque()
        self.counts = Counter()

    def final_keys(self, end, symbols):
        before = end.previous
        pieces = [[active, before.hold, 1, 2, 3, 4, 5] for active in symbols]
        batch = self.engine.enumerate(
            [before.board] * len(symbols),
            pieces,
            [before.bank] * len(symbols),
            [before.combo] * len(symbols),
        )
        events = {}
        for i, active in enumerate(symbols):
            slots = np.arange(batch.offsets[i], batch.offsets[i + 1])
            matches = slots[
                (batch.moves[slots, 0] == (active != before.hold))
                & (batch.next_pieces[slots, 1] == active)
                & np.all(batch.effects[slots] == end.last["effects"], axis=1)
                & np.all(batch.boards[slots] == end.board, axis=1)
            ]
            if not len(matches):
                return None
            slot = matches[0]
            events[active] = dict(
                active=active,
                hold=before.hold,
                keys=batch.keys[slot].tolist(),
                effects=end.last["effects"],
                board=end.last["board"],
            )
        return events

    def select(
        self,
        batch,
        board,
        pieces,
        bank,
        combo,
        remainder,
        baseline,
        lock,
        left,
        started,
    ):
        if not self.events:
            if not pieces[1] or bank < 4:
                return None
            draws = visible(tuple(map(int, pieces)), remainder)
            volume = int(offline().BITS[board].sum())
            max_depth = min(len(draws) + self.args.reserve_finish, left)
            horizons = list(range(6, max_depth + 1))
            if getattr(self.args, "short_pc", False):
                horizons.extend(range(3, min(max_depth, 5) + 1))
            n = next((n for n in horizons if (volume + 4 * n) % 10 == 0), None)
            if n is None:
                return None
            rows = (volume + 4 * n) // 10
            if np.count_nonzero(board) > rows:
                return None
            now = perf_counter()
            deadline = min(started + 0.094, now + self.args.search_ms / 1000)
            if deadline <= now:
                return None
            options = SimpleNamespace(
                width=self.args.width,
                batch=8,
                nodes=100000,
                seconds=deadline - now,
                suffix_width=32,
            )
            self.counts["queries"] += 1
            symbols = ()
            if n > len(draws):
                mask = ALL if len(draws) == 7 else remainder or ALL
                symbols = tuple(p for p in range(1, 8) if mask & bit(p))
                draws = (*draws, symbols[0])
                self.counts["reserve_queries"] += 1
            results = routes(
                self.engine,
                self.db,
                State(board, 0, int(pieces[1]), bank, combo),
                draws,
                n,
                options,
            )
            if symbols:
                results = [end for end in results if end.hold == symbols[0]]
            if not results:
                return None
            if self.args.price_t:
                available_ts = draws[:n].count(6) + int(pieces[1] == 6)
                best = max(
                    results,
                    key=lambda end: (credit(end) + 2 * (end.hold == 6), end.attack),
                )
                spent_ts = available_ts - int(best.hold == 6)
                admitted = 7 * (credit(best) - bank) >= 16 * rows + 14 * spent_ts
            else:
                best = max(results, key=lambda end: (credit(end), end.attack))
                admitted = credit(best) - bank >= 3 * rows
            if perf_counter() >= deadline or not admitted:
                return None
            if symbols:
                endings = self.final_keys(best, symbols)
                if endings is None or perf_counter() >= deadline:
                    return None
                self.events.append({"by_active": endings})
                self.counts["reserve_plans"] += 1
                best = best.previous
            self.counts["started"] += 1
            self.counts[f"started_{n}_locks"] += 1
            while best.previous is not None:
                self.events.appendleft(best.last)
                best = best.previous
        step = self.events.popleft()
        if "by_active" in step:
            step = step["by_active"][int(pieces[0])]
        if (step["active"], step["hold"]) != tuple(pieces[:2]):
            raise RuntimeError("Certified piece or hold diverged")
        hits = np.flatnonzero(
            np.all(batch.keys == step["keys"], axis=1)
            & np.all(batch.effects == step["effects"], axis=1)
            & np.all(batch.boards == step["board"], axis=1)
        )
        if not len(hits):
            raise RuntimeError("Certified key, board or score diverged")
        self.counts["executed"] += 1
        self.counts["changed_choices"] += int(hits[0]) != baseline
        if not self.events:
            if any(step["board"]):
                raise RuntimeError("Certified path ended on a nonempty board")
            self.counts["completed"] += 1
        return int(hits[0])

    def report(self):
        return dict(counts=self.counts, pending=len(self.events))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "recipes", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--wasm", type=Path, required=True)
    p.add_argument("--native-sold", type=Path)
    p.add_argument("--surplus-weight", type=float, default=0)
    p.add_argument("--pc-leaf-weight", type=float, default=0)
    p.add_argument("--pc-leaf-table", type=Path)
    p.add_argument("--pc-leaf-recipes", type=Path)
    p.add_argument("--pc-leaf-away-from-t", action="store_true")
    p.add_argument("--short-pc", action="store_true")
    p.add_argument("--seed", type=int, default=32000)
    p.add_argument("--sample-seeds", action="store_true")
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--search-ms", type=float, default=40)
    p.add_argument("--selections", type=int, default=768)
    p.add_argument("--sold-weights", type=json.loads, default={})
    p.add_argument("--paired", action="store_true")
    p.add_argument("--price-t", action="store_true")
    p.add_argument("--reserve-finish", action="store_true")
    args = p.parse_args()
    if (
        args.output.exists()
        or min(
            args.steps,
            args.count,
            args.seed,
            args.width,
            args.search_ms,
            args.selections,
        )
        <= 0
    ):
        p.error("Choose positive limits and a fresh output")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from external_teacher import engine_process, play_game

    db = Database(args.table, args.recipes, 4)
    args.engine, args.ms, args.threads, args.sold_bag = "sold", None, 1, "public"
    args.trajectory, args.verify, args.pose_only, args.node = True, True, False, "node"
    os.environ["QTRIS_SOLD_WEIGHTS"] = json.dumps(
        {"perfect_clear": "18", **args.sold_weights}
    )
    if args.native_sold:
        os.environ["QTRIS_SOLD_NATIVE"] = str(args.native_sold.resolve(strict=True))
    else:
        os.environ.pop("QTRIS_SOLD_NATIVE", None)
        if args.surplus_weight or args.pc_leaf_weight:
            p.error("The inner search weights require the patched native binary")
    os.environ["QTRIS_SOLD_SURPLUS"] = str(args.surplus_weight)
    os.environ.pop("QTRIS_SOLD_PC_RECIPES", None)
    if args.pc_leaf_weight:
        leaf_table = args.pc_leaf_table or args.table
        os.environ["QTRIS_SOLD_PC_TABLE"] = str(leaf_table.resolve(strict=True))
        with leaf_table.open("rb") as binary:
            args.pc_leaf_sha256 = file_digest(binary, "sha256").hexdigest()
        os.environ["QTRIS_SOLD_PC_LEAF_WEIGHT"] = str(args.pc_leaf_weight)
        if args.pc_leaf_recipes:
            recipe_path = args.pc_leaf_recipes.resolve(strict=True)
            os.environ["QTRIS_SOLD_PC_RECIPES"] = str(recipe_path)
            with recipe_path.open("rb") as binary:
                args.pc_leaf_recipes_sha256 = file_digest(binary, "sha256").hexdigest()
    else:
        if args.pc_leaf_away_from_t or args.pc_leaf_table or args.pc_leaf_recipes:
            p.error("The PC leaf options require a PC leaf weight")
        os.environ.pop("QTRIS_SOLD_PC_TABLE", None)
        os.environ.pop("QTRIS_SOLD_PC_LEAF_WEIGHT", None)
    with (args.native_sold or args.wasm).open("rb") as binary:
        binary_sha = file_digest(binary, "sha256").hexdigest()
    rollout, rng = offline().native_modules()
    native = rollout()
    seeds = (
        Random(args.seed).sample(range(1, 2**31 - 1), args.count)
        if args.sample_seeds
        else list(range(args.seed, args.seed + args.count))
    )

    @contextmanager
    def engines():
        with engine_process(args) as (leaf, profile):
            if not args.pc_leaf_away_from_t:
                yield leaf, profile
                return
            table_path = os.environ.pop("QTRIS_SOLD_PC_TABLE")
            recipe_path = os.environ.pop("QTRIS_SOLD_PC_RECIPES", None)
            try:
                with engine_process(args) as (base, base_profile):
                    if profile != base_profile:
                        raise ValueError(
                            "The two proposal sessions require the same profile"
                        )

                    def choose(request):
                        prefix = (
                            request["active"],
                            request["hold"],
                            request["preview"][0],
                        )
                        return (base if "T" in prefix else leaf)(request)

                    yield choose, profile
            finally:
                os.environ["QTRIS_SOLD_PC_TABLE"] = table_path
                if recipe_path is not None:
                    os.environ["QTRIS_SOLD_PC_RECIPES"] = recipe_path

    out = {}
    for enable in (False, True) if args.paired else (True,):
        with engines() as (propose, profile):
            games = []
            for seed in seeds:
                control = PublicPC(native, db, args) if enable else None
                game = play_game(args, seed, native, rng, propose, control)
                games.append(game)
                print(enable, seed, game["total_app"], flush=True)
        out["pc_bridge" if enable else "sold_pc18"] = dict(
            profile=profile, summary=summary(games, args.steps), games=games
        )
    with args.output.open("x") as f:
        json.dump(
            dict(options=vars(args), binary_sha256=binary_sha, arms=out),
            f,
            default=str,
            separators=(",", ":"),
        )
    from qtris.demo.replay_archive import archive_evaluation

    for arm, result in out.items():
        title = "Sold PC18" if arm == "sold_pc18" else "Public PC search + Sold PC18"
        if arm == "pc_bridge" and args.reserve_finish:
            title += " · reserve finish"
        if args.native_sold:
            title += f" · native, surplus {args.surplus_weight:g}"
        if args.pc_leaf_weight:
            source = "recipe" if args.pc_leaf_recipes else "geometry"
            title += f", PC {source} {args.pc_leaf_weight:g}"
        if args.pc_leaf_table:
            title += f" ({args.pc_leaf_table.stem})"
        if args.pc_leaf_away_from_t:
            title += " away from T"
        if args.short_pc and arm == "pc_bridge":
            title += ", 3–5 lock finishes"
        archive_evaluation(
            result["games"], title=title, cap=args.steps, source=args.output
        )


if __name__ == "__main__":
    main()
