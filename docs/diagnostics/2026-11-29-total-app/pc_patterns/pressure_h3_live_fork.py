"""Run a timed restored pressure fork with an opt-in public H3 intervention."""

from argparse import ArgumentParser
from functools import lru_cache, partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from chain_audit import landing, payable, shapes_and_kicks
from mcts_pc_options import lock_keys
from pressure_packet_h3 import H, bounded_keep, continuation_id
from pressure_preterminal_audit import Audit, forecast_action
from pressure_two_lock_guard import PublicHistory
from public_pressure_verify import pressure_environment, pressure_events
from retro_reentry import load_rollout

SEED = 1956974593
LOCK = 152
ARMS = ("ordinary", "archived_first", "public_h3")


class Fork:
    def __init__(self, player, path, arm, rules, decision_type, engine):
        self.player = player
        self.rules = rules
        self.arm = arm
        self.observer = PublicHistory(rules)
        self.schedule = {}
        self.stage = 0
        self.interventions = []
        self.original = lock_keys(path[LOCK - 1]["keys"])
        self.Decision = decision_type
        self.native = SimpleNamespace(engine=engine)
        self.native.actions = lru_cache(maxsize=8000)(
            partial(Audit._actions, self.native)
        )

    def position(self, observation, began):
        return self.player.fallback.collect(observation, deadline=began + 0.092)

    def selected(self, position, view, keys):
        if not (
            position.coverage_complete
            and position.features.known.all()
            and position.pending_packets == view.packets
        ):
            raise ValueError(
                "The live controller did not recover exact public coverage"
            )
        active, hold, preview, *_ = view.pieces
        swap = keys[0] == 1
        piece = (hold or preview) if swap else active
        move, _ = landing(view.board, piece, keys[int(swap) :], self.rules)
        matches = [
            c
            for c in position.candidates
            if c.placement == move and c.is_hold == swap and not c.possibly_dies
        ]
        if len(matches) != 1:
            raise ValueError("The certified keys lack one live physical action")
        return matches[0]

    def commit(self, position, view, candidate, keys, reason, began):
        self.player.fallback.commit(position, candidate)
        self.player.reasons.append(reason)
        self.player.last_completed_simulations = 0
        self.observer.commit(keys)
        ms = (perf_counter() - began) * 1000
        decision = self.Decision(candidate, reason, ms, True, ms > 100, False, False)
        if decision.keys != keys:
            self.interventions[-1]["requested_keys"] = keys
        return decision

    def decide(self, observation):
        began = perf_counter()
        if self.arm == "ordinary" or self.stage is None:
            return self.player.decide(observation)
        view = self.observer.observe(observation)
        position = self.position(observation, began)
        if self.arm == "archived_first":
            candidate = self.selected(position, view, self.original)
            self.stage = None
            self.interventions.append(
                dict(stage=0, keys=self.original, kind="archived_first")
            )
            return self.commit(
                position, view, candidate, self.original, "archived_public_first", began
            )
        if self.stage == 0:
            old = forecast_action(
                view.board,
                view.pieces,
                view.bank,
                view.combo,
                self.original,
                self.rules,
            )
            remaining = min(12, max(0, 1000 * (began + 0.092 - perf_counter())))
            trial = bounded_keep(self.native, view, old, remaining, self.schedule)
            self.interventions.append(dict(stage=0, kind="public_h3", **trial))
            if not trial["keys"]:
                self.stage = None
                candidate = self.selected(position, view, self.original)
                return self.commit(
                    position,
                    view,
                    candidate,
                    self.original,
                    "public_h3_abstained",
                    began,
                )
        node = continuation_id(
            view.board, view.pieces, view.bank, view.combo, view.packets
        )
        keys = self.schedule[self.stage, node]
        candidate = self.selected(position, view, keys)
        if candidate.breaks:
            keeps = [
                m for m in position.candidates if m.is_keep and not m.certainly_dies
            ]
            if keeps:
                raise ValueError("The planned bank spend has a possible surviving keep")
        status = (
            "public_h3_preserve" if candidate.is_keep else "public_h3_emergency_cash"
        )
        if self.stage:
            self.interventions.append(
                dict(
                    stage=self.stage,
                    keys=keys,
                    kind=status,
                    packets=view.packets,
                    prior_bank=view.bank,
                )
            )
        self.stage += 1
        if self.stage == H:
            self.stage = None
        return self.commit(position, view, candidate, keys, status, began)


def verify_run(source, guard, receipt):
    original = json.loads(source)
    data = json.loads(receipt)
    assert (data["source_sha256"], data["guard_sha256"]) == (
        sha256(source).hexdigest(),
        sha256(guard).hexdigest(),
    )
    archived = next(row for row in original["episodes"] if row["seed"] == SEED)
    prefix = archived["trajectory"][: LOCK - 1]
    expected = [(i, arm) for i, order in enumerate((ARMS, ARMS[::-1])) for arm in order]
    assert [(r["round"], r["arm"]) for r in data["runs"]] == expected
    rules, engine, env = shapes_and_kicks(), load_rollout(), pressure_environment()
    checked, scenarios = 0, []
    for result in data["runs"]:
        rows = list(prefix)
        for move in result["trace"]:
            assert move["serialized_ms"] <= 100 and move["lock"] == len(rows) + 1
            rows.append(
                move
                | dict(
                    decision_reason=move["reason"],
                    pressure=dict(
                        incoming=move["incoming"],
                        pending_before=move["pending"],
                        cancelled=move["cancelled"],
                        pushed=move["pushed"],
                        pending_after=move["pending"]
                        - move["cancelled"]
                        - move["pushed"]
                        + move["incoming"],
                    ),
                )
            )
        report = dict(seed=SEED, trajectory=rows, own_death=result["stop"] == "death")
        actual = Audit(
            engine, rules, env, report, original["cap"], 0.15, require_death=False
        )
        checked += len(actual.factual)
        terminal = rows[-1]["effect"][0]
        final_payable = (
            0
            if report["own_death"]
            else payable(terminal)
            if len(rows) == original["cap"]
            else None
        )
        generated = sum(row["effect"][3] for row in rows)
        assert (len(rows), generated, terminal, final_payable) == (
            result["final_lock"],
            result["generated"],
            result["terminal_bank"],
            result["payable"],
        )
        if result["guard_completed"]:
            assert result["trace"][2]["reason"] == "public_h3_emergency_cash"
            assert result["trace"][2]["broke"] and result["trace"][2]["surge"] == 0
        if result["arm"] == "archived_first" and result["trace"]:
            assert all(
                result["trace"][0][k] == archived["trajectory"][LOCK - 1][k]
                for k in ("board", "effect", "pieces_after")
            )
        scenarios.append(
            [
                result["round"],
                result["arm"],
                len(rows),
                result["stop"],
                generated,
                final_payable,
            ]
        )
    return dict(
        live_sha256=sha256(receipt).hexdigest(),
        checked_locks=checked,
        scenarios=scenarios,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("guard_receipt", type=Path)
    p.add_argument("out", type=Path)
    operation = p.add_mutually_exclusive_group(required=True)
    operation.add_argument("--live", action="store_true")
    operation.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.verify:
        result = verify_run(
            a.source.read_bytes(), a.guard_receipt.read_bytes(), a.out.read_bytes()
        )
        with a.verify.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(result, flush=True)
        return
    if a.out.exists():
        p.error("A fresh output path is required")
    from public_pressure_rescue_follow import restore, step
    from qtris.survival.controller import Decision
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.survival.live_pc10 import open_live_pc10
    from qtris.survival import public_mcts_anytime
    from qtris.training.attack_risk import resolve_checkpoint

    src = a.source.read_bytes()
    data = json.loads(src)
    guard_bytes = a.guard_receipt.read_bytes()
    evidence = json.loads(guard_bytes)
    assert sha256(src).hexdigest() == evidence["sources"][a.source.name]
    (expected,) = [
        r for r in evidence["records"] if (r["seed"], r["lock"]) == (SEED, LOCK)
    ]
    checked = expected["recorded_pressure_guard_replay"]
    assert checked["survived_locks"] == H
    game_row = next(g for g in data["episodes"] if g["seed"] == SEED)
    prefix = game_row["trajectory"][: LOCK - 1]
    assert prefix[-1]["decision_reason"].startswith("anytime_")
    checkpoint = Path(data["checkpoint"])
    assert (
        checkpoint_hashes(resolve_checkpoint(checkpoint)) == data["checkpoint_sha256"]
    )
    cap = data["cap"]
    law = PressureLaw(data["pressure"]["chance"])
    assert law.reference_id == data["pressure"]["reference_id"]
    arrivals = tuple(pressure_events(SEED, cap, law.chance))
    rules = shapes_and_kicks()
    output = dict(
        source_sha256=sha256(src).hexdigest(),
        guard_sha256=sha256(guard_bytes).hexdigest(),
        checkpoint_sha256=data["checkpoint_sha256"],
        seed=SEED,
        first_lock=LOCK,
        cap=cap,
        archived=dict(
            death_lock=game_row["locks"],
            generated=game_row["realized_attack"],
            payable=0,
        ),
        runs=[],
    )
    with open_live_pc10(
        checkpoint,
        cap=cap,
        sims=data["sims"],
        leaves=data["leaves"],
        search_budget_ms=data["fallback_ms"],
        pc_prior_bonus=data["pc_prior_bonus"],
        planner="closed2649",
        single_packet_limit=4,
    ) as player:
        assert (
            player.fallback.search_pending_packets
            and player.args.planner_ms == data["planner_ms"]
        )
        assert (
            player.args.decision_ms == data["decision_ms"]
            and player.args.anytime_book == data["anytime_book"]
        )
        cfg = player.fallback.searcher.cfg
        assert (
            cfg.num_simulations == data["sims"]
            and cfg.leaves_per_round == data["leaves"]
        )
        assert cfg.total_attack_credit == data["total_attack_credit"]
        output["runtime"] = dict(
            device=player.fallback.device,
            pressure_law=law.reference_id,
            fallback_source_sha256=sha256(
                Path(public_mcts_anytime.__file__).read_bytes()
            ).hexdigest(),
            book_library_sha256=sha256(
                Path(player.library._name).read_bytes()
            ).hexdigest(),
            sims=cfg.num_simulations,
            leaves=cfg.leaves_per_round,
            c_puct=cfg.c_puct,
            gamma=cfg.gamma,
        )
        engine = load_rollout()
        for round_i, order in enumerate((ARMS, ARMS[::-1])):
            for arm in order:
                game = MatchedEnv(SEED, law, cap)
                player.reset()
                fork = Fork(
                    player, game_row["trajectory"], arm, rules, Decision, engine
                )
                for row in prefix:
                    fork.observer.observe(game.public())
                    fork.observer.commit(lock_keys(row["keys"]))
                    restore(player.fallback, game, (row,), rules)
                player.reasons = [r["decision_reason"] for r in prefix]
                trace, timings, stop = [], [], None
                while game._step_num < cap and not stop:
                    event, ms, stop = step(fork, game, arrivals, rules)
                    timings.append(ms)
                    if event:
                        trace.append(event)
                if arm == "archived_first" and trace:
                    assert (
                        tuple(trace[0]["keys"])
                        == lock_keys(game_row["trajectory"][LOCK - 1]["keys"])
                        or trace[0]["board"]
                        == game_row["trajectory"][LOCK - 1]["board"]
                    )
                guard_active = arm == "public_h3" and bool(
                    fork.interventions[0].get("keys")
                )
                if guard_active:
                    for actual, before in zip(
                        trace[:H], checked["steps"], strict=False
                    ):
                        assert actual["board"] == before["board"]
                        assert actual["effect"] == [
                            before[k] for k in ("bank", "combo", "lines", "attack")
                        ] + [0]
                generated = sum(r["effect"][3] for r in [*prefix, *trace])
                bank = int(game._scorer._b2b)
                credits = (
                    0
                    if stop == "death"
                    else payable(bank)
                    if game._step_num == cap
                    else None
                )
                result = dict(
                    round=round_i,
                    arm=arm,
                    final_lock=game._step_num,
                    stop=stop or "cap",
                    generated=generated,
                    terminal_bank=bank,
                    payable=credits,
                    total_app=(generated + credits) / game._step_num
                    if credits is not None
                    else None,
                    scheduled_app=(generated + credits) / cap
                    if credits is not None
                    else None,
                    new_breaks=sum(r["broke"] for r in trace),
                    new_surge=sum(r["surge"] for r in trace),
                    max_ms=max(timings),
                    guard_completed=guard_active and len(trace) >= H,
                    measured_ms=timings,
                    interventions=fork.interventions,
                    trace=trace,
                )
                output["runs"].append(result)
                part = a.out.with_suffix(".tmp")
                part.write_text(json.dumps(output, separators=(",", ":")) + "\n")
                part.replace(a.out)
                print(
                    arm,
                    round_i,
                    result["final_lock"],
                    result["stop"],
                    generated,
                    credits,
                    round(max(timings), 3),
                    flush=True,
                )


if __name__ == "__main__":
    main()
