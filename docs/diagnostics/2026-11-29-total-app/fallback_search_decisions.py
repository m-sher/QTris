"""Measure how the public prior, search visits and final risk gate rank fallback moves."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from queue import SimpleQueue
from random import Random
from time import perf_counter

import numpy as np

from attention_mcts_roots import snapshots
from qtris.survival.controller import Controller
from qtris.survival.public_mcts import PublicMCTSController, anytime_from_fixed


def probe(player, position, record, budget, results):
    actions = position.candidates
    admitted = [i for i, a in enumerate(actions) if a.is_keep and not a.possibly_dies]
    player.searcher.cfg.num_simulations = budget
    updates = SimpleQueue()
    player._search(position, admitted, perf_counter() + 8, updates)
    assert len(results) == 1
    result = results.pop()
    published = []
    while not updates.empty():
        _, selected, simulations = updates.get_nowait()
        published.append((selected, simulations))
    prior, _ = published[0]
    chosen, complete = published[-1]
    assert complete == budget and chosen is not None and not result["dead"]
    pieces = position.observation.pieces

    def key(action):
        return player.placement_key(pieces, (action.is_hold, *action.placement))

    physical = {key(actions[i]) for i in admitted}
    slots = np.flatnonzero(result["cand_mask"])
    grouped = {}
    for i in slots:
        identity = player.placement_key(
            pieces, tuple(map(int, result["descriptors"][i]))
        )
        if identity in physical:
            grouped.setdefault(identity, []).append(i)
    selected = key(actions[chosen])
    visits = result["counts"]
    gate = result["gate_mask"]
    max_free = max(max(visits[v]) for v in grouped.values())
    max_gated = max(
        max(visits[i] for i in v if gate[i]) for v in grouped.values() if any(gate[v])
    )
    totals = {k: sum(int(visits[i]) for i in v if gate[i]) for k, v in grouped.items()}
    chosen_slots = [i for i in grouped[selected] if gate[i]]
    assert max(visits[chosen_slots]) == max_gated
    prior_key = key(actions[prior])
    return dict(
        budget=budget,
        depth=result["max_depth"],
        height=int(position.features.board.any(axis=1).sum()),
        prior_changed=prior_key != selected,
        archive_match=key(record) == selected,
        physical_actions=len(grouped),
        native_slots=sum(len(v) for v in grouped.values()),
        eligible_actions=sum(bool(np.any(gate[v])) for v in grouped.values()),
        highest_visits_excluded=bool(max_free > max_gated),
        extra_visits_excluded=int(max_free - max_gated),
        aggregate_winner_differs=totals[selected] < max(totals.values()),
        best_keep_risk=result["risk_best_keep"],
        selected_risk=result["risk_chosen"],
        selected_keys=list(actions[chosen].keys),
        prior_keys=list(actions[prior].keys),
        selected_visits=int(max_gated),
        prior_visits=int(max(visits[grouped[prior_key]]))
        if prior_key in grouped
        else 0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--per-seed", type=int, default=24)
    p.add_argument("--fixed-sims", type=int)
    args = p.parse_args()
    if args.fixed_sims is not None and args.fixed_sims <= 0:
        p.error("Expected a positive search budget")
    data = json.loads(args.source.read_bytes())
    fixed = PublicMCTSController(
        Path(data["checkpoint"]), data["sims"], data["leaves"], "/GPU:0"
    )
    fixed.searcher.cfg.total_attack_credit = data["total_attack_credit"]
    fixed.searcher.cfg.pc_prior_bonus = data["pc_prior_bonus"]
    player = anytime_from_fixed(fixed, data["fallback_ms"])
    results = []
    search = player.searcher.search

    def capture(*args, **kwargs):
        batch = search(*args, **kwargs, include_descriptors=True)
        results.extend(batch)
        return batch

    player.searcher.search = capture
    rows = []
    collector = Controller()
    try:
        for game in data["episodes"]:
            fallback = [
                i
                for i, s in enumerate(game["trajectory"], 1)
                if s["decision_reason"] == "anytime_mcts"
            ]
            locks = set(
                Random(game["seed"] ^ 24691).sample(
                    fallback, min(len(fallback), args.per_seed)
                )
            )
            for lock, _, _, keys, pos in snapshots(collector, game, locks):
                record = next(a for a in pos.candidates if a.keys == keys)
                budget = (
                    args.fixed_sims
                    or game["completed_simulations_by_decision"][lock - 1]
                )
                rows.append(
                    dict(
                        seed=game["seed"],
                        lock=lock,
                        **probe(player, pos, record, budget, results),
                    )
                )
            print(game["seed"], len(rows), flush=True)
    finally:
        player.close()
    counts = Counter(
        {
            k: sum(r[k] for r in rows)
            for k in (
                "prior_changed",
                "archive_match",
                "highest_visits_excluded",
                "aggregate_winner_differs",
            )
        }
    )
    report = dict(
        source_sha256=sha256(args.source.read_bytes()).hexdigest(),
        checkpoint_sha256=data["checkpoint_sha256"],
        per_seed=args.per_seed,
        fixed_sims=args.fixed_sims,
        counts=counts,
        rows=rows,
    )
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(counts, flush=True)


if __name__ == "__main__":
    main()
