"""Check sparse fallback eligibility, alignment and timed receipts without loading a model."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median, quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from paired_seed_bootstrap import bootstrap


BOOK = {
    "pc_book_cold",
    "pc_book_warm",
    "pc_book_salvage",
    "pc_repair",
}
PLANNER = BOOK | {"public_pc_finish", "visible_survival_rescue"}
ATTEMPTS = {"anytime_mcts", "anytime_prior", "anytime_exact_fallback"}
RETURNS = {"anytime_mcts", "anytime_prior"}
DEADLINE_MS = 100


def latency(timings):
    if len(timings) == 1:
        return dict.fromkeys(("median", "p95", "p99", "max"), timings[0])
    return dict(
        median=median(timings),
        p95=quantiles(timings, n=100, method="inclusive")[94],
        p99=quantiles(timings, n=100, method="inclusive")[98],
        max=max(timings),
    )


def verify_game(game, cap):
    trace, timings = game["trajectory"], game["timings"]
    locks = len(trace)
    assert game["locks"] == locks <= cap
    assert len(timings) == len(game["completed_simulations_by_decision"])
    assert all(isfinite(ms) and ms >= 0 for ms in timings)
    censored = len(timings) == locks + 1
    assert len(timings) == locks + censored
    assert game["censored"] == censored
    reasons = [row["decision_reason"] for row in trace]
    assert game["book"]["played_locks"] == sum(reason in BOOK for reason in reasons)
    remaining = Counter(game["reasons"])
    remaining.subtract(reasons)
    assert all(count >= 0 for count in remaining.values())
    assert remaining.total() == censored
    reasons.extend(remaining.elements())
    misses = [i for i, ms in enumerate(timings) if ms > DEADLINE_MS]
    assert misses in ([], [locks])
    assert game["misses"] == len(misses)
    assert game["keys_ready_within_deadline"] == game["timely_prefix_locks"] == locks
    for key, value in latency(timings).items():
        assert isclose(value, game["latency_ms"][key], abs_tol=1e-9)

    bank_path = [row["effect"][0] for row in trace]
    attack = sum(row["effect"][3] for row in trace)
    died = bool(trace and trace[-1]["effect"][4])
    assert all(not row["effect"][4] for row in trace[:-1])
    stop = (
        "deadline" if misses else "no_keys" if censored else "death" if died else "cap"
    )
    assert game["stop_reason"] == stop and game["own_death"] == died
    assert stop != "cap" or locks == cap
    assert game["coverage_failures"] == int(stop == "no_keys")
    assert game["bank_path"] == bank_path and game["realized_attack"] == attack
    terminal_bank = bank_path[-1] if locks else -1
    assert game["terminal_bank"] == terminal_bank
    cashable = None if censored else 0 if died or terminal_bank < 4 else terminal_bank
    assert game["cashable_terminal_surge_potential"] == cashable
    credit = attack + cashable if cashable is not None else None
    assert game["realized_plus_cashable_app"] == (
        credit / locks if credit is not None and locks else None
    )

    calls = {row["lock"]: row for row in game["fallback_calls"]}
    assert list(calls) == [
        i for i, reason in enumerate(reasons, 1) if reason not in PLANNER
    ]
    assert len(calls) == len(game["fallback_calls"])
    count, switched, prior_slot = 0, 0, False
    slots, submitted, returned = [], [], []
    states, effects = [], []
    bank, combo, draws, board = -1, -1, 6, [0] * 40
    pieces = trace[0]["pieces_before"] if trace else [0] * 7
    breaks = 0
    for i, (reason, simulations) in enumerate(
        zip(reasons, game["completed_simulations_by_decision"], strict=True), 1
    ):
        assert (simulations > 0) == (reason == "anytime_mcts")
        assert simulations >= 0
        if i in calls:
            eligible = bool(bank >= 4 and pieces[1] and any(board[-24:]))
            slot = eligible and count % 8 == 0
            count += int(eligible)
            assert calls[i] == dict(
                lock=i, eligible=eligible, slot=slot, submitted=reason in ATTEMPTS
            )
            if reason in ATTEMPTS:
                switched += int(slot != prior_slot)
                prior_slot = slot
            if slot:
                slots.append(i)
                if reason in ATTEMPTS:
                    submitted.append(i)
                if reason in RETURNS:
                    returned.append(i)
        if i <= locks:
            event = trace[i - 1]
            assert tuple(pieces) == tuple(event["pieces_before"])
            assert len(event["board"]) == 40
            states.append((tuple(board), tuple(pieces), bank, combo, draws))
            draws += 1 + int(event["keys"][0] == 1 and not pieces[1])
            board, pieces = event["board"], event["pieces_after"]
            after, combo, lines, generated, death = event["effect"]
            breaks += int(bank >= 0 and after == -1)
            if i in returned:
                assert after >= bank and not death
            bank = after
            effects.append(
                (tuple(board), pieces[1], bank, combo, lines, generated, death)
            )
    assert len(slots) == (count + 7) // 8
    assert game["breaks"] == breaks
    assert game["mcts_attempts"] == sum(reason in ATTEMPTS for reason in reasons)
    assert game["mcts_matches"] == sum(reason in RETURNS for reason in reasons)
    result = dict(
        locks=locks,
        eligible=count,
        scheduled_slots=slots,
        submitted_slots=submitted,
        returned_slots=returned,
        played_slots=[i for i in returned if i <= locks],
        kernel_transitions=switched,
        searches=game["mcts_attempts"],
        completed_searches=reasons.count("anytime_mcts"),
        misses=len(misses),
        max_ms=max(timings),
        slot_p95_ms=latency([timings[i - 1] for i in slots])["p95"] if slots else None,
        slot_simulations=median(
            game["completed_simulations_by_decision"][i - 1] for i in returned
        )
        if returned
        else None,
        death=died,
        censored=censored,
        breaks=breaks,
        attack=attack,
        payable=cashable,
        credit=credit,
        physical_pcs=sum(effect[-3] > 0 and not any(effect[0]) for effect in effects),
        completed_book_cycles=game["book"]["completed"],
    )
    return result, states, effects


def compare(seed, games, cap):
    checked = {arm: verify_game(game, cap) for arm, game in games.items()}
    parent, parent_states, parent_effects = checked["selected"]
    sparse, sparse_states, sparse_effects = checked["sparse"]
    aligned = [
        i for i, (a, b) in enumerate(zip(parent_states, sparse_states), 1) if a == b
    ]
    disagreements = [
        i for i in aligned if parent_effects[i - 1] != sparse_effects[i - 1]
    ]
    shared_slots = sorted(
        set(parent["returned_slots"]) & set(sparse["returned_slots"]) & set(aligned)
    )
    first = disagreements[0] if disagreements else None
    delta = (
        sparse["credit"] - parent["credit"]
        if None not in (parent["credit"], sparse["credit"])
        else None
    )
    first_search = (
        {
            arm: dict(
                previous_reason=game["trajectory"][first - 2]["decision_reason"]
                if first > 1
                else "reset",
                effect=game["trajectory"][first - 1]["effect"],
                simulations=game["completed_simulations_by_decision"][first - 1],
                serialized_ms=game["timings"][first - 1],
            )
            for arm, game in games.items()
        }
        if first
        else None
    )
    return dict(
        seed=seed,
        selected=parent,
        sparse=sparse,
        aligned_locks=len(aligned),
        first_physical_disagreement=first,
        first_disagreement_both_slots=first in shared_slots,
        first_disagreement_receipt=first_search,
        shared_returned_slots=shared_slots,
        matched_slot_disagreements=[i for i in shared_slots if i in disagreements],
        delta_credit=delta,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    data = args.source.read_bytes()
    raw = json.loads(data)
    seeds, cap = raw["seeds"], raw["cap"]
    expected = [
        int.from_bytes(
            sha256(f"qtris-sparse-projection-v1/{i}".encode()).digest()[:8], "big"
        )
        % 2147483646
        + 1
        for i in range(args.offset, args.offset + len(seeds))
    ]
    assert seeds == expected and len(seeds) == len(set(seeds))
    assert raw["arms"] == {
        "selected": "sham",
        "sparse": "alternate on slots 1,9,17,...",
    }
    arms = ("selected", "sparse")
    for arm in arms:
        assert [game["seed"] for game in raw[arm]] == seeds
    fits = json.loads(
        Path(__file__).with_name("fork_projection_fit01.json").read_bytes()
    )
    assert not set(seeds) & set(fits["train_seeds"] + fits["validation_seeds"])
    reference_sha = None
    if args.reference:
        reference_bytes = args.reference.read_bytes()
        reference = json.loads(reference_bytes)
        assert not set(seeds) & set(reference["seeds"])
        assert raw["checkpoints"] == reference["checkpoints"]
        reference_sha = sha256(reference_bytes).hexdigest()
    rows = [
        compare(seed, {arm: raw[arm][i] for arm in arms}, cap)
        for i, seed in enumerate(seeds)
    ]
    deltas = [row["delta_credit"] for row in rows]
    full = all(
        row[arm]["locks"] == cap and not row[arm]["death"]
        for row in rows
        for arm in arms
    )
    output = dict(
        source_sha256=sha256(data).hexdigest(),
        cap=cap,
        rows=rows,
        interval_delta_total_app=bootstrap(deltas, len(seeds) * cap) if full else None,
    )
    if reference_sha:
        output["independent_panel_sha256"] = reference_sha
    with args.output.open("x") as dest:
        json.dump(output, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    main()
