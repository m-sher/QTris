"""Recheck depth-four departures against public supply and fresh native keys."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from chain_audit import PIECES, payable, seed_draws, shapes_and_kicks
from column_pc_repair import ColumnPC
from full_leaf_live_verify import verify_keys
from qtris.survival.live_pc10 import archived_repair, native_library
from terminal_tsd_pc2_public import P, ROOT, board_key, closed2649
from visible_survival_audit import core, real_replay

D = P.parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def material_test(shapes):
    profiles = {piece: set() for piece in shapes}
    for piece, rotations in shapes.items():
        for shape in rotations:
            columns = Counter(x for _, x in shape)
            widths = tuple(columns[x] for x in range(min(columns), max(columns) + 1))
            assert all(widths) and sum(widths) == 4
            profiles[piece].add(widths)

    @cache
    def fit(deficit, pieces):
        if not pieces:
            return not any(deficit)
        left = next(i for i, d in enumerate(deficit) if d)
        for piece in set(pieces):
            remain = list(pieces)
            remain.remove(piece)
            for pattern in profiles[piece]:
                span = deficit[left : left + len(pattern)]
                if len(span) != len(pattern) or any(
                    d < n for d, n in zip(span, pattern, strict=True)
                ):
                    continue
                after = tuple(d - n for d, n in zip(span, pattern, strict=True))
                rest = (*deficit[:left], *after, *deficit[left + len(pattern) :])
                if fit(rest, tuple(remain)):
                    return True
        return False

    def bound(board, six, hold):
        cells = sum(row.bit_count() for row in board)
        rows, leftover = divmod(cells + 24, 10)
        if leftover or sum(bool(row) for row in board) > rows:
            return "row_material"
        deficit = tuple(rows - sum((row >> c) & 1 for row in board) for c in range(10))
        pieces = sorted((*six, hold))
        if min(deficit) < 0 or not any(
            fit(deficit, tuple(pieces[:j] + pieces[j + 1 :])) for j in range(7)
        ):
            return "typed_column_material"
        return "possible"

    return bound


def check_route(game, index, keys, rules, env):
    trace = game["trajectory"]
    old = trace[index - 1]["effect"][0]
    checked = real_replay(game, index, keys, rules, env)
    assert not any(e["break_bank"] for e in checked)
    credit = sum(e["effect"][3] for e in checked)
    if checked:
        credit += payable(checked[-1]["effect"][0]) - payable(old)
    return checked, credit


def read_positions(game):
    trace = game["trajectory"]
    tape = tuple(PIECES.index(p) for p in seed_draws(game["seed"], len(trace) + 24))
    offset = 0
    for event in trace:
        active, held, *preview = event["pieces_before"]
        visible = active, *preview
        assert visible == tape[offset : offset + 6]
        yield visible, held
        use_hold = event["keys"][0] == 1
        offset += 1 + int(use_hold and not held)


def verify_game(game, dep, repair, indices, rules, env):
    trace = game["trajectory"]
    n = verify_keys(game, env, rules)
    assert n == len(trace) and game["seed"] == dep["seed"] == repair["seed"]
    positions = list(read_positions(game))
    observed = {row["lock"]: row for row in repair["roots"]}
    expected = [
        i
        for i in range(1, n - 9)
        if not any(trace[i - 1]["board"])
        and trace[i - 1]["effect"][0] >= 4
        and positions[i][1]
    ]
    assert [i + 1 for i in expected] == [r["lock"] for r in dep["roots"]]
    counter, verify_negatives = Counter(replayed_source=n), []
    for start, root in zip(expected, dep["roots"], strict=True):
        episode = trace[start : start + 10]
        initial = trace[start - 1]["effect"][0]
        credit = sum(e["effect"][3] for e in episode)
        credit += payable(episode[-1]["effect"][0]) - payable(initial)
        assert credit == root["credit"]
        assert root["completed"] == (not any(episode[-1]["board"]))
        present = {}
        for depth in range(10):
            before = trace[start + depth - 1]["board"]
            if (depth, board_key(before)) in indices:
                present[depth] = episode[depth]["decision_reason"]
        assert present == {e["depth"]: e["reason"] for e in root["choices"]}
        for alt in root["alternatives"].values():
            depth = alt["depth"]
            route = alt["route"]
            played, bank = check_route(game, start + depth, route["keys"], rules, env)
            assert bank == route["credit"]
            complete = len(played) == 10 - depth and not any(played[-1]["board"])
            assert route["completed"] == complete
            assert route["met"] == (complete and alt["prefix"] + bank >= 12)
            counter["replayed_book_alternative_locks"] += len(played)

        i = start + 4
        info = next((e for e in root["choices"] if e["depth"] == 4), None)
        eligible = info is None or info["best"] == "0"
        assert eligible == (root["lock"] in observed)
        if not eligible:
            continue
        row = observed.pop(root["lock"])
        counter["eligible"] += 1
        counter["absent_depth4_board" if info is None else "present_depth4_zero"] += 1
        visible, held = positions[i]
        board = episode[3]["board"]
        bank, combo = episode[3]["effect"][:2]
        assert held and all(positions[j][1] for j in range(i, i + 6))
        assert tuple(e["pieces_before"][0] for e in episode[4:]) == visible
        sunk = (
            sum(e["effect"][3] for e in episode[:4]) + payable(bank) - payable(initial)
        )
        assert row["sunk"] == sunk and row["reason"] == episode[4]["decision_reason"]
        end = episode[-1]
        assert (row["factual_hold"], row["factual_bank"], row["factual_combo"]) == (
            end["pieces_after"][1],
            *end["effect"][:2],
        )
        assert row["terminal_cells"] == sum(bits.bit_count() for bits in end["board"])
        assert row["factual_credit"] == credit
        minimum, *later = row["trials"]
        assert minimum["target"] == max(0, 12 - sunk)
        assert all(t["target"] in (minimum["target"], 0) for t in later)
        last = row["trials"][-1]
        if last["status"] == "no_completion":
            assert last["best"] is None
            # A factual preserving PC on the same public supply is already a witness.
            assert (
                not root["completed"] or min(e["effect"][0] for e in episode[4:]) < bank
            )
            verify_negatives.append((root["lock"], board, visible, held, bank, combo))
        else:
            assert last["status"] in ("certified", "optimal") and len(last["keys"]) == 6
            after, recovered = check_route(game, i, last["keys"], rules, env)
            assert not any(after[-1]["board"]) and last["best"] == recovered
            assert last["credit"] == sunk + recovered and recovered >= last["target"]
            assert (after[-1]["hold"], *after[-1]["effect"][:2]) == (
                last["end_hand"],
                last["bank"],
                last["combo"],
            )
            counter["verified_finishes"] += 1
            counter["reaches_12"] += sunk + recovered >= 12
            counter["beats_factual"] += sunk + recovered > credit
            counter["same_handoff"] += (
                not row["terminal_cells"]
                and last["end_hand"] == row["factual_hold"]
                and last["bank"] >= row["factual_bank"]
                and last["combo"] == row["factual_combo"]
            )
        counter[last["status"]] += 1
    assert not observed
    return counter, verify_negatives


def setup_libraries(cache_dir, receipt):
    engine = ROOT / "tetrisenv/TetrisEnv"
    strict = P / "column_pc_repair_strict.c"
    units = (engine / "pathfinder.c",)
    headers = tuple(engine / n for n in ("b2b_search.c", "lock_paths.h", "residuals.h"))
    fresh = native_library(strict, cache_dir, units=units, headers=headers)
    archived = archived_repair(cache_dir, receipt["inputs"]["library"])
    files = (strict, *units, *headers)
    return archived, fresh, {str(p.relative_to(ROOT)): digest(p) for p in files}


def main():
    ap = ArgumentParser(description=__doc__)
    for arg in ("source", "departures", "repairs", "cache", "output"):
        ap.add_argument(arg, type=Path)
    cfg = ap.parse_args()
    if cfg.output.exists():
        ap.error("Choose a fresh output")
    source, dep, repair = [
        json.loads(x.read_bytes()) for x in (cfg.source, cfg.departures, cfg.repairs)
    ]
    assert digest(cfg.source) == dep["source"] == repair["inputs"]["source"]
    assert digest(cfg.departures) == repair["inputs"]["departures"]
    book, book_hashes = closed2649()
    assert book_hashes == dep["book"]
    indices = set(book.nodes)
    del book
    archived, fresh, fingerprints = setup_libraries(cfg.cache, repair)
    archived_hash, fresh_hash = digest(archived), digest(fresh)
    solvers = {"fresh": ColumnPC(fresh)}
    if fresh_hash != archived_hash:
        solvers["archived"] = ColumnPC(archived)
    rules, env = shapes_and_kicks(), core()
    bound = material_test(rules[0])
    result = dict(
        inputs={"repairs": digest(cfg.repairs), **repair["inputs"]},
        build_inputs=fingerprints,
        fresh_sha256=fresh_hash,
        per_call_budget=dict(filtered_ms=350, unfiltered_ms=150, max_nodes=3_000_000),
        arms={},
    )
    for arm, games in dep["arms"].items():
        entries, counters, queries = 0, Counter(), Counter()
        results = []
        for game, g, verified in zip(
            source[arm], games, repair["arms"][arm], strict=True
        ):
            counts, negatives = verify_game(game, g, verified, indices, rules, env)
            counters.update(counts)
            entries += len(g["roots"])
            for lock, board, six, held, bank, combo in negatives:
                relaxation = bound(board, six, held)
                queries[relaxation] += 1
                outcome = dict(seed=g["seed"], lock=lock, column_bound=relaxation)
                for name, solver in solvers.items():
                    for filtered, ms in ((True, 350), (False, 150)):
                        if name == "archived" and not filtered:
                            continue
                        r = solver.solve(
                            board,
                            six,
                            held,
                            bank,
                            combo,
                            locks=6,
                            min_credit=0,
                            max_nodes=3_000_000,
                            deadline=perf_counter() + ms / 1000,
                            column_filter=filtered,
                        )
                        label = f"{name}_{'filtered' if filtered else 'unfiltered'}"
                        outcome[label] = [r.status, r.nodes]
                        queries[f"{label}/{r.status}"] += 1
                        if r.plan:
                            after, _ = check_route(
                                game,
                                lock + 3,
                                [step.keys for step in r.plan.steps],
                                rules,
                                env,
                            )
                            assert len(after) == 6 and not any(after[-1]["board"])
                            outcome[f"{label}_counterexample"] = [
                                s.keys for s in r.plan.steps
                            ]
                results.append(outcome)
            print(arm, g["seed"], len(negatives), flush=True)
        result["arms"][arm] = dict(
            entries=entries, audited=counters, bounds=queries, negative_cases=results
        )
    assert "tensorflow" not in sys.modules
    with cfg.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
