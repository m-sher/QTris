"""Stage and admit an exact public empty-board PC5 after the PC10 forecast."""

from collections import deque
from time import perf_counter

from retro_book import Action, payable, score_lock


class CertifiedPC5:
    def __init__(self, book):
        self.book = book
        self.steps = deque()
        self.events = []

    def start(self, position, lock, forecast, deadline, match, board_word):
        observation = position.observation
        bank, combo = observation.b2b, observation.combo
        active, hold, *preview = observation.pieces
        raw = (active, *preview)
        mass = forecast.get("total_future_suffixes")
        expected = forecast.get("attempted_credit")
        if (
            bank < 4
            or not mass
            or expected is None
            or forecast.get("source") != "native"
            or forecast.get("stopped") is not None
            or forecast.get("partial")
            or perf_counter() + 0.0005 >= deadline
        ):
            return None

        plans = self.book.choices(raw, hold, bank)
        if not plans or plans[0].credit * mass <= expected:
            return None
        plan = plans[0]
        generated, consumed, before, start_bank = 0, 0, (), bank
        staged = deque()
        for edge, keys in zip(plan.edges, plan.moves, strict=True):
            swap = keys[0] == 1
            current = raw[consumed]
            next_hold = current if swap else hold
            used = 1 + int(swap and not hold)
            placed = (hold or raw[consumed + 1]) if swap else current
            if placed != edge.piece or (swap and hold == current):
                raise ValueError("PC5 receipt has an invalid hold transition")
            low, high = edge.after & 1023, edge.after >> 10
            after = (high, low) if high else (low,) if low else ()
            base = (
                (6 if not after else (3 if edge.spin == 2 else 1)) if edge.lines else 0
            )
            next_bank, next_combo, attack = score_lock(bank, combo, edge.lines, base)
            outcome = (next_bank, next_combo, edge.lines, attack, 0)
            staged.append(
                (
                    before,
                    hold,
                    bank,
                    combo,
                    raw[consumed:],
                    Action((), after, keys, next_hold, used, edge.lines, base),
                    outcome,
                )
            )
            consumed += used
            generated += attack
            before, hold, bank, combo = after, next_hold, next_bank, next_combo
        if (
            len(staged) != 5
            or before
            or (consumed, hold, bank, combo, generated)
            != (plan.consumed, plan.ending_hold, plan.bank, plan.combo, plan.generated)
            or generated + payable(bank) - payable(start_bank) != plan.credit
        ):
            raise ValueError("PC5 certificate differs from its exact score ledger")

        self.steps = staged
        self.events.append(
            dict(
                lock=lock,
                credit=plan.credit,
                generated=generated,
                payable_growth=payable(bank) - payable(start_bank),
                pc10_expected_credit=expected / mass,
                pc10_completion_probability=forecast.get("completion_probability"),
                category=plan.category,
                played=[],
            )
        )
        choice = self.follow(position, deadline, match, board_word)
        if choice is None:
            self.events.pop()
        return choice

    def follow(self, position, deadline, match, board_word):
        if not self.steps:
            return None
        before, hold, bank, combo, raw, action, effect = self.steps[0]
        obs = position.observation
        active, held, *preview = obs.pieces
        if (
            obs.pending
            or not position.coverage_complete
            or not position.features.known.all()
            or (held, obs.b2b, obs.combo) != (hold, bank, combo)
            or (active, *preview)[: len(raw)] != raw
            or board_word(position.features.board) != before
            or perf_counter() >= deadline
        ):
            self.steps.clear()
            return None
        admitted = match(position, action, effect)
        if admitted is None or perf_counter() >= deadline:
            self.steps.clear()
            return None
        candidate, outcome = admitted
        self.steps.popleft()
        self.events[-1]["played"].append(
            (candidate.keys, outcome, action.board, action.held)
        )
        return candidate, "pc5_certified", action, outcome

    def report(self, trace):
        reports = []
        for event in self.events:
            start = event["lock"] - 1
            confirmed = 0
            for i, (keys, effect, board, hold) in enumerate(event["played"], start):
                if i >= len(trace):
                    break
                row = trace[i]
                if (
                    row["keys"] != list(keys) + [11] * (15 - len(keys))
                    or row["effect"] != effect
                    or row["board"] != [0] * (40 - len(board)) + list(board)
                    or row["pieces_after"][1] != hold
                ):
                    raise RuntimeError(
                        "Played PC5 differs from its admitted key receipt"
                    )
                confirmed += 1
            recorded = {key: value for key, value in event.items() if key != "played"}
            reports.append(dict(**recorded, played=confirmed, completed=confirmed == 5))
        return reports
