"""Compare time and credit gates for short empty returns on saved fallback locks."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from chain_audit import shapes_and_kicks
from column_pc_repair import ColumnPC
from mcts_pc_options import independent_step, ledger, public_roots, volume


BUDGETS = (8, 24)
GATES = (2, 0)
DEFAULT = "8ms-2row"
FALLBACK = "anytime_mcts"


def sizes(board, left):
    cells, occupied = volume(board), sum(map(bool, board))
    for length in range(1, min(6, left) + 1):
        rows, residue = divmod(cells + 4 * length, 10)
        if not residue and rows >= occupied:
            yield length, rows


def query(solver, board, bank, combo, hold, draws, lengths, budget, gate):
    began = perf_counter()
    deadline = began + budget / 1000
    calls = []
    for length, rows in lengths:
        if perf_counter() >= deadline:
            break
        answer = solver.solve(
            board,
            draws,
            hold,
            bank,
            combo,
            locks=length,
            deadline=deadline,
            min_credit=gate * rows,
        )
        calls.append((length, answer.status, answer.nodes))
        elapsed = (perf_counter() - began) * 1000
        if answer.plan is not None and elapsed < budget:
            return answer.plan, calls, elapsed
    return None, calls, (perf_counter() - began) * 1000


def verify(plan, board, bank, combo, hold, draws, rules):
    starting_bank = bank
    generated = 0
    for active, step in zip(draws, plan.steps):
        case = dict(
            keys=step.keys,
            board=list(step.board),
            effect=[step.bank, step.combo, step.lines, step.attack, 0],
        )
        board, post_bank, combo, hold = independent_step(
            board, active, hold, bank, combo, case, rules
        )
        if post_bank < bank or hold != step.hold:
            raise ValueError("Independent keyplay disagrees on keep or hold")
        bank = post_bank
        generated += step.attack
    if any(board) or generated != plan.generated:
        raise ValueError("Short finish is not a verified empty return")
    net = (bank if bank >= 4 else 0) - (starting_bank if starting_bank >= 4 else 0)
    if plan.payable_delta != net or plan.credit != generated + net:
        raise ValueError("Short finish credit differs from observed board and bank")


def comparison(plan, game, offset, bank):
    length = len(plan.steps)
    actual = game["trajectory"][offset : offset + length]
    factual = ledger(actual, bank)
    rows = sum(step.lines for step in plan.steps)
    extra_rows = rows - factual["rows"]
    if extra_rows < 0 or 10 * extra_rows != factual["ending_cells"]:
        raise ValueError("Archived material disagrees with empty-return conservation")
    first = plan.steps[0]
    changed_first = (
        list(first.board) != actual[0]["board"]
        or first.hold != actual[0]["pieces_after"][1]
        or [first.bank, first.combo, first.lines, first.attack, 0]
        != actual[0]["effect"]
    )
    generated_gain = plan.generated - factual["generated"]
    total_gain = plan.credit - factual["credit"]
    return dict(
        start=offset + 1,
        end=offset + length,
        length=length,
        rows=rows,
        extra_rows=extra_rows,
        ending_hold=plan.steps[-1].hold,
        ending_bank=plan.steps[-1].bank,
        ending_combo=plan.steps[-1].combo,
        archive_empty_within=any(not any(step["board"]) for step in actual),
        archived=factual,
        changed_first=changed_first,
        generated_gain=generated_gain,
        payable_gain=plan.payable_delta - factual["net_bank"],
        total_gain=total_gain,
        gain_at_two_per_row=total_gain - 2 * extra_rows,
        gain_at_three_per_row=total_gain - 3 * extra_rows,
        twice_generated_gain_at_two_and_half_per_row=2 * generated_gain
        - 5 * extra_rows,
        plan=asdict(plan),
    )


def exit_key(game, window):
    return game["seed"], window["end"]


def nonoverlap(windows):
    chosen, last = [], {}
    for game, window in sorted(
        windows, key=lambda pair: (pair[1]["end"], pair[1]["start"])
    ):
        seed = game["seed"]
        if window["start"] <= last.get(seed, 0):
            continue
        last[seed] = window["end"]
        chosen.append((game, window))
    return chosen


def economics(windows):
    keys = (
        "length",
        "rows",
        "extra_rows",
        "generated_gain",
        "payable_gain",
        "total_gain",
        "gain_at_two_per_row",
        "gain_at_three_per_row",
        "twice_generated_gain_at_two_and_half_per_row",
    )
    return {name: sum(case[name] for _, case in windows) for name in keys} | dict(
        certified_generated=sum(case["plan"]["generated"] for _, case in windows),
        certified_payable=sum(case["plan"]["payable_delta"] for _, case in windows),
        changed_first=sum(case["changed_first"] for _, case in windows),
        good_after_three=sum(case["gain_at_three_per_row"] > 0 for _, case in windows),
        good_both_after_charge=sum(
            case["gain_at_three_per_row"] > 0
            and case["twice_generated_gain_at_two_and_half_per_row"] > 0
            for _, case in windows
        ),
    )


def exits(windows, baseline):
    new_times = [(root, result) for root, result in windows if result["extra_rows"]]
    new_stretches = [
        (root, result)
        for root, result in new_times
        if not result["archive_empty_within"]
    ]
    marginal = [
        (root, result)
        for root, result in new_times
        if exit_key(root, result) not in baseline
    ]
    chosen = nonoverlap(new_stretches)
    return dict(
        roots=len(windows),
        distinct_ends=len({exit_key(root, result) for root, result in new_times}),
        distinct_ends_hold=len(
            {
                (*exit_key(root, result), result["ending_hold"])
                for root, result in new_times
            }
        ),
        same_archived_end=len(windows) - len(new_times),
        no_archived_empty_in_window=len(
            {exit_key(root, result) for root, result in new_stretches}
        ),
        beyond_current_distinct=len(
            {exit_key(root, result) for root, result in marginal}
        ),
        beyond_current_nonoverlap=len(nonoverlap(marginal)),
        beyond_current_nonoverlap_ledger=economics(nonoverlap(marginal)),
        nonoverlap=len(chosen),
        nonoverlap_ledger=economics(chosen),
    )


def summarize(arms, roots):
    current = {
        exit_key(root, root["arms"][DEFAULT]["certificate"])
        for root in roots
        if root["bank"] >= 4
        and root["arms"][DEFAULT]["certificate"] is not None
        and root["arms"][DEFAULT]["certificate"]["extra_rows"]
    }
    outputs = {}
    for arm, _, _ in arms:
        times, statuses = [], Counter()
        groups = {"mature": [], "young": []}
        time_groups = {"mature": [], "young": []}
        for root in roots:
            result = root["arms"][arm]
            times.append(result["ms"])
            statuses.update(x[1] for x in result["calls"])
            group = "mature" if root["bank"] >= 4 else "young"
            time_groups[group].append(result["ms"])
            if result["certificate"] is not None:
                groups[group].append((root, result["certificate"]))
        outputs[arm] = dict(
            calls=statuses,
            total_ms=sum(times),
            median_ms=median(times),
            **{
                group: dict(
                    eligible_roots=len(time_groups[group]), **exits(found, current)
                )
                for group, found in groups.items()
            },
        )
    return outputs


def survey(data, solver):
    rules = shapes_and_kicks()
    roots, counts = [], Counter()
    arms = [(f"{ms}ms-{gate}row", ms, gate) for ms in BUDGETS for gate in GATES]
    for game in data["episodes"]:
        trace = game["trajectory"]
        for offset, board, bank, combo, pieces, _ in public_roots(game, rules):
            if trace[offset]["decision_reason"] != FALLBACK:
                continue
            counts["fallback"] += 1
            if bank < 0 or not pieces[1] or not any(board):
                continue
            lengths = tuple(sizes(board, len(trace) - offset))
            counts["active_occupied_nonempty"] += 1
            if not lengths:
                continue
            active, hold, *preview = pieces
            draws = (active, *preview)
            first = offset == 0 or trace[offset - 1]["decision_reason"] != FALLBACK
            row = dict(
                seed=game["seed"],
                lock=offset + 1,
                first=first,
                bank=bank,
                combo=combo,
                pieces=pieces,
                arms={},
            )
            for arm, ms, gate in arms:
                plan, calls, spent = query(
                    solver, board, bank, combo, hold, draws, lengths, ms, gate
                )
                if plan is not None:
                    verify(plan, board, bank, combo, hold, draws, rules)
                row["arms"][arm] = dict(
                    ms=spent,
                    calls=calls,
                    certificate=comparison(plan, game, offset, bank)
                    if plan is not None
                    else None,
                )
            if any(a["certificate"] is not None for a in row["arms"].values()):
                row["board"] = board
            roots.append(row)
        print(game["seed"], len(roots), flush=True)
    if "tensorflow" in sys.modules:
        raise RuntimeError("Unexpected TensorFlow import")
    return dict(counts=counts, summary=summarize(arms, roots), roots=roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a fresh output path")
    raw = args.source.read_bytes()
    report = survey(json.loads(raw), ColumnPC(args.library))
    with args.output.open("x") as output:
        json.dump(
            dict(
                source_sha256=sha256(raw).hexdigest(),
                library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                **report,
            ),
            output,
            separators=(",", ":"),
        )
        output.write("\n")
    print(report["counts"], flush=True)
    for arm, result in report["summary"].items():
        ends = {group: result[group]["distinct_ends"] for group in ("mature", "young")}
        print(arm, ends, flush=True)


if __name__ == "__main__":
    main()
