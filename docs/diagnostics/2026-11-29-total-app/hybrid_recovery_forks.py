"""Compare two keyed actions under the same live hybrid on new public bag tails."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite, lcm
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))
from chain_audit import PIECES, landing, payable, seed_draws, shapes_and_kicks
from known_book_keycheck import core
from matched_fallback_forks import natural
from paired_seed_bootstrap import bootstrap
from paired_puct_first_move import digest, endpoint, save, stock
from retro_book import revealed
from retro_boundary_hold_value import raw_tail
from visible_survival_audit import holes, occupies_spawn_or_height, place


ARMS = ("selected", "paired_fit")
FROZEN_ARMS = ("actual", "alternative")
SELECTED_CHECKPOINT = Path("checkpoints/survival_sold_pc18_distill_01")
DOMAIN = "qtris-hybrid-recovery-fork-v1"
FROZEN_DOMAIN = "qtris-hybrid-frozen-root-v1"
FALLBACK = "anytime_mcts"
RECOVERY_LOCKS = 30
CYCLE_LOCKS = 10
MIN_CREDIT = 12
COLUMNS = 1 << np.arange(10)


@dataclass(frozen=True)
class State:
    cursor: int = 0
    board: tuple = (0,) * 40
    held: int = 0
    bank: int = -1
    combo: int = -1

    def visible(self, raw):
        return tuple(raw[self.cursor : self.cursor + 6])

    def pieces(self, raw):
        active, *preview = self.visible(raw)
        return [active, self.held, *preview]


def action_effect(state, keys, raw, rules):
    swap = keys[0] == 1
    visible = state.visible(raw)
    piece = (state.held or visible[1]) if swap else visible[0]
    pose, footprint = landing(state.board, piece, keys[swap:], rules)
    board, (bank, combo, lines, generated) = place(
        state.board, footprint, pose[-1], state.bank, state.combo
    )
    held = visible[0] if swap else state.held
    after = State(
        state.cursor + 1 + int(swap and not state.held), board, held, bank, combo
    )
    dead = occupies_spawn_or_height(board) or holes(board) > 50
    return (
        after,
        pose,
        (piece, tuple(sorted(footprint)), pose[-1], after),
        [bank, combo, lines, generated, int(dead)],
    )


def advance(state, event, raw, rules):
    if event["pieces_before"] != state.pieces(raw):
        raise ValueError(
            "Key archive disagrees with independently reconstructed preview"
        )
    keys = natural(event["keys"])
    after, _, physical, effect = action_effect(state, keys, raw, rules)
    if (event["board"], event["effect"], event["pieces_after"]) != (
        list(after.board),
        effect,
        after.pieces(raw),
    ):
        raise ValueError(
            "Key archive disagrees with independent geometry, scoring, or survival"
        )
    return after, physical, keys


def cohort(source, horizon, rules):
    arms = {name: {game["seed"]: game for game in source[name]} for name in ARMS}
    if len(set(source["seeds"])) != len(source["seeds"]) or any(
        len(arms[name]) != len(source[name]) or set(arms[name]) - set(source["seeds"])
        for name in ARMS
    ):
        raise ValueError("Fresh cohort seed metadata disagrees with the games")

    roots, selection = [], []
    for seed in source["seeds"]:
        if any(seed not in arms[name] for name in ARMS):
            selection.append(dict(seed=seed, excluded=["unpaired_snapshot"]))
            continue
        games = [arms[name][seed] for name in ARMS]
        trajectories = [game["trajectory"] for game in games]
        if any(len(game["trajectory"]) != game["locks"] for game in games):
            raise ValueError("Source game has an incomplete key ledger")
        raw = tuple(map(PIECES.index, seed_draws(seed, source["cap"] + 9)))
        shared = State()
        for index, events in enumerate(zip(*trajectories)):
            if any(event["pieces_before"] != shared.pieces(raw) for event in events):
                selection.append(
                    dict(
                        seed=seed, lock=index + 1, excluded=["different_pre_root_state"]
                    )
                )
                break
            left, right = [advance(shared, event, raw, rules) for event in events]
            if left[1] == right[1]:
                shared = left[0]
                continue

            reasons = [event["decision_reason"] for event in events]
            excluded = [
                label
                for label, test in (
                    ("nonordinary_action", reasons != [FALLBACK, FALLBACK]),
                    ("bank_below_four", shared.bank < 4),
                    ("empty_root", not any(shared.board)),
                    ("empty_hold", not shared.held),
                    (
                        "nonordinary_afterstate",
                        any(
                            event["effect"][4]
                            or not any(event["board"])
                            or event["effect"][0] < shared.bank
                            for event in events
                        ),
                    ),
                    (
                        "equivalent_afterstates",
                        left[0] == right[0]
                        and events[0]["effect"] == events[1]["effect"],
                    ),
                    ("past_original_cap", index + horizon > source["cap"]),
                )
                if test
            ]
            known = shared.visible(raw)
            remainder = revealed(0, raw[: shared.cursor + 6])
            metadata = dict(
                seed=seed,
                lock=index + 1,
                raw_cursor=shared.cursor,
                stock=stock(shared.board),
                board=shared.board,
                public=(known, remainder, shared.held, shared.bank, shared.combo),
                reasons=dict(zip(ARMS, reasons, strict=True)),
                prior_reasons={
                    name: path[index - 1]["decision_reason"] if index else None
                    for name, path in zip(ARMS, trajectories, strict=True)
                },
                actions={
                    name: dict(
                        keys=event["keys"],
                        effect=event["effect"],
                        board=event["board"],
                        hold=event["pieces_after"][1],
                    )
                    for name, event in zip(ARMS, events, strict=True)
                },
                excluded=excluded,
            )
            selection.append(metadata)
            if not excluded:
                roots.append((metadata, shared, trajectories[0][:index]))
            break
        else:
            selection.append(
                dict(seed=seed, excluded=["no_physical_divergence_in_overlap"])
            )
    return roots, selection


def frozen_cohort(source, frozen, source_sha, horizon, rules):
    if frozen["source_sha256"] != source_sha:
        raise ValueError("Frozen actions refer to a different source receipt")
    arm = frozen["arm"]
    source_games = source[arm]
    games = {game["seed"]: game for game in source_games}
    if len(games) != len(source_games):
        raise ValueError("Source arm has duplicate seeds")
    chosen = {}
    by_seed = defaultdict(dict)
    for row in frozen["roots"]:
        seed, lock = row["seed"], row["lock"]
        if (seed, lock) in chosen or seed not in games or not 1 <= lock:
            raise ValueError(f"Repeated or unknown frozen root {(seed, lock)}")
        by_seed[seed][lock] = row
        chosen[seed, lock] = None

    for seed, requested in by_seed.items():
        game = games[seed]
        trace = game["trajectory"]
        last = max(requested)
        if (
            len(trace) != game["locks"]
            or last > len(trace)
            or last + horizon - 1 > source["cap"]
        ):
            raise ValueError(
                f"Frozen roots exceed the archived locks or cap on seed {seed}"
            )
        raw = tuple(map(PIECES.index, seed_draws(seed, source["cap"] + 9)))
        state = State()
        for lock, event in enumerate(trace[:last], 1):
            over, _, _ = advance(state, event, raw, rules)
            if lock in requested:
                row = requested[lock]
                root = frozen_root(row, state, trace, raw, rules, arm)
                chosen[seed, lock] = root, state, trace[: lock - 1]
            state = over
    roots = list(chosen.values())
    return roots, [root for root, _, _ in roots]


def frozen_root(row, state, trace, raw, rules, arm):
    seed, lock = row["seed"], row["lock"]
    event = trace[lock - 1]
    if (
        event["decision_reason"] != FALLBACK
        or state.bank < 4
        or not state.held
        or not any(state.board)
        or any(move["effect"][4] or move.get("pressure") for move in trace[:lock])
    ):
        raise ValueError(
            f"Expected a mature ordinary zero-garbage fallback at {(seed, lock)}"
        )
    remainder = revealed(0, raw[: state.cursor + 6])
    public = dict(
        board=list(state.board),
        pieces=state.pieces(raw),
        bank=state.bank,
        combo=state.combo,
        remainder=remainder,
        pending=0,
    )
    if any(row["public"].get(k) != v for k, v in public.items()):
        raise ValueError(f"Frozen public observation differs at {(seed, lock)}")
    if row["actions"]["actual"]["keys"] != event["keys"]:
        raise ValueError(f"Frozen actual keys differ at {(seed, lock)}")
    if set(row["actions"]) != set(FROZEN_ARMS):
        raise ValueError("Each frozen root must supply exactly two actions")
    actions = {}
    physical = []
    for name in FROZEN_ARMS:
        candidate = row["actions"][name]
        keys = candidate["keys"]
        after, pose, identity, effect = action_effect(state, natural(keys), raw, rules)
        known = after.pieces(raw)[:-1]
        expected = dict(
            board=list(after.board),
            effect=effect,
            hold=after.held,
            pieces_after_known=known,
        )
        if (
            any(candidate[k] != v for k, v in expected.items())
            or effect[-1]
            or after.bank < state.bank
        ):
            raise ValueError(
                f"Unsafe or incorrect frozen {name} action at {(seed, lock)}"
            )
        physical.append((identity, effect))
        actions[name] = dict(keys=keys, placement=pose, **expected)
    if physical[0] == physical[1] or all(
        actions[FROZEN_ARMS[0]][field] == actions[FROZEN_ARMS[1]][field]
        for field in ("board", "effect", "hold")
    ):
        raise ValueError(
            f"Frozen placements are physically equivalent at {(seed, lock)}"
        )
    return dict(
        seed=seed,
        lock=lock,
        raw_cursor=state.cursor,
        stock=stock(state.board),
        board=state.board,
        public=(state.visible(raw), remainder, state.held, state.bank, state.combo),
        source_arm=arm,
        source_reason=event["decision_reason"],
        prior_reason=trace[lock - 2]["decision_reason"] if lock > 1 else None,
        actions=actions,
    )


class FutureBags:
    def __init__(self, bags):
        self.bags = iter(bags)

    def next_bag(self):
        return list(next(self.bags))


def install_bags(game, draws, remainder):
    """Replace only the hidden deck, with a real partial bag then full bags."""
    hidden = tuple(draws[6:])
    size = remainder.bit_count() or 7
    first, future = hidden[:size], hidden[size:]
    if len(future) % 7 or len(set(first)) != size or revealed(remainder, first):
        raise ValueError("Tail does not finish the actual remainder and whole bags")
    pieces = type(game._hold_piece)
    bags = [future[i : i + 7] for i in range(0, len(future), 7)]
    if any(set(bag) != set(range(1, 8)) for bag in bags):
        raise ValueError("Tail contains an illegal full bag")
    game._next_bag = list(map(pieces, first))
    game._tetrio_rng = FutureBags([tuple(map(pieces, bag)) for bag in bags])


def forced_event(root, action, draws):
    known, _, hand, _, _ = root["public"]
    return dict(
        keys=action["keys"],
        board=action["board"],
        effect=action["effect"],
        pieces_before=[known[0], hand, *known[1:]],
        pieces_after=[draws[1], action["hold"], *draws[2:7]],
        decision_reason="forced_first",
    )


def audit(state, trace, draws, rules):
    here = State(0, state.board, state.held, state.bank, state.combo)
    for event in trace:
        here = advance(here, event, draws, rules)[0]
    return len(trace)


def recovery(trace, died):
    empties = [
        i
        for i, event in enumerate(trace)
        if event["effect"][2] and not any(event["board"])
    ]
    within = [i for i in empties if 1 <= i <= RECOVERY_LOCKS]
    cycles = []
    for start, finish in zip(empties, empties[1:]):
        if finish - start != CYCLE_LOCKS or trace[start]["effect"][0] < 4:
            continue
        generated = sum(m["effect"][3] for m in trace[start + 1 : finish + 1])
        bank = payable(trace[finish]["effect"][0]) - payable(trace[start]["effect"][0])
        cycles.append(
            dict(
                seam=start + 1,
                end=finish + 1,
                generated=generated,
                net_payable=bank,
                credit=generated + bank,
            )
        )
    first = within[0] if within else None
    examined = first is not None and (
        len(trace) >= first + CYCLE_LOCKS + 1
        or died
        or any(i < first + CYCLE_LOCKS for i in empties if i > first)
    )
    next_paid = None
    if first is None and (len(trace) > RECOVERY_LOCKS or died):
        next_paid = False
    elif examined:
        next_paid = any(
            c["seam"] == first + 1 and c["credit"] >= MIN_CREDIT for c in cycles
        )
    return dict(
        first_empty=first + 1 if first is not None else None,
        first_empty_within_30_observed=first is not None
        or len(trace) > RECOVERY_LOCKS
        or died,
        first_empty_followed_by_paid_pc10=next_paid,
        first_paid_pc10=next((c for c in cycles if c["credit"] >= MIN_CREDIT), None),
        perfect_clears=[i + 1 for i in empties],
    )


def endpoints(root, trace, horizon):
    marks = sorted({horizon, *(h for h in (8, 16, 32, 40) if h < horizon)})
    result = {}
    for h in marks:
        row = endpoint(trace, root["public"][3], root["stock"], h)
        row["stock_adjusted"] = (
            row["credit"] + 0.3 * (row["stock"] - root["stock"])
            if not row["censored"] and not row["died"]
            else None
        )
        result[str(h)] = row
    return result


def summarize(records, horizon, arms=ARMS):
    deaths, censored, metrics = Counter(), Counter(), Counter()
    for pair in records:
        a, b = (pair["arms"][arm] for arm in arms)
        low, high = (side["endpoints"][str(horizon)] for side in (a, b))
        for arm, side in zip(arms, (low, high), strict=True):
            deaths[arm] += side["died"]
            censored[arm] += side["censored"]
        if low["credit"] is not None and high["credit"] is not None:
            metrics["resolved"] += 1
            metrics["credit_difference"] += high["credit"] - low["credit"]
        if low["stock_adjusted"] is not None and high["stock_adjusted"] is not None:
            metrics["joint_survivors"] += 1
            metrics["stock_adjusted_difference"] += (
                high["stock_adjusted"] - low["stock_adjusted"]
            )
        left, right = (
            side["recovery"]["first_empty_followed_by_paid_pc10"] for side in (a, b)
        )
        if left is not None and right is not None:
            metrics["both_recovery_labels_observed"] += 1
            metrics["next_paid_pc10_disagreements"] += left != right
    return dict(
        pairs=len(records), deaths=dict(deaths), censored=dict(censored), **metrics
    )


class Continuation:
    def __init__(self, player, game, prefix, forced, draws, root, rules, restore):
        self.player, self.game, self.prefix, self.forced = player, game, prefix, forced
        self.draws, self.root, self.rules, self.restore = draws, root, rules, restore
        self.admission = None

    def reset(self):
        self.player.reset()
        self.restore(self.player.fallback, self.game, self.prefix, self.rules)
        _, mask, _, bank, combo = self.root["public"]
        position = self.player.fallback.collect(self.game.public())
        if (
            not position.coverage_complete
            or not position.features.known.all()
            or position.bag_remainders != (mask,)
            or tuple(position.features.board @ COLUMNS) != tuple(self.root["board"])
            or (
                position.observation.b2b,
                position.observation.combo,
                position.observation.pending,
            )
            != (bank, combo, 0)
        ):
            raise ValueError(
                "Live reconstruction lacks the exact historical observation and bag state"
            )
        if "source_arm" in self.root:
            self.admission = live_admission(self.player.fallback, position, self.root)
        install_bags(self.game, self.draws, mask)
        self.restore(self.player.fallback, self.game, [self.forced], self.rules)
        self.player.reasons.extend(["archived"] * len(self.prefix) + ["forced_first"])

    @property
    def last_completed_simulations(self):
        return self.player.last_completed_simulations

    def decide(self, observation):
        return self.player.decide(observation)


def live_admission(bot, position, root):
    from qtris.data.placement_features import MCTS_CANDIDATE_CAPACITY

    _, reason = bot.select_fallback(position)
    if reason != "keep" or len(position.candidates) > MCTS_CANDIDATE_CAPACITY:
        raise ValueError("Frozen root failed the exact production fallback gate")
    admitted = {}
    for arm, action in root["actions"].items():
        hold = action["keys"][0] == 1
        (match,) = (
            (i, candidate)
            for i, candidate in enumerate(position.candidates)
            if candidate.placement == action["placement"] and candidate.is_hold == hold
        )
        index, candidate = match
        bank, combo, lines, attack, _ = action["effect"]
        if (
            not candidate.is_keep
            or candidate.possibly_dies
            or not candidate.after.known.all()
            or list(candidate.after.board @ COLUMNS) != action["board"]
            or candidate.after.pieces[:-1].tolist() != action["pieces_after_known"]
            or candidate.after.scalars[[0, 1, 5]].tolist() != [bank, combo, lines]
            or candidate.attack_bounds != (attack, attack)
        ):
            raise ValueError(f"Frozen {arm} action differs from live safe admission")
        admitted[arm] = dict(
            slot=index,
            placement=list(candidate.placement),
            hold=hold,
            canonical_keys=list(candidate.keys),
            effect=action["effect"],
        )
    return dict(reason=reason, candidates=len(position.candidates), actions=admitted)


def game_replay(root, prefix, trace, draws, environment):
    env = environment(
        queue_size=5,
        max_holes=50,
        max_steps=None,
        max_len=15,
        pathfinding=False,
        seed=root["seed"] - 1,
        idx=0,
        use_shaping=False,
    )
    observed = env._reset()
    for i, event in enumerate([*prefix, *trace]):
        if i == len(prefix):
            install_bags(env, draws, root["public"][1])
        if observed.observation["pieces"].tolist() != event["pieces_before"]:
            raise ValueError("Independent game replay differs before a lock")
        observed = env._step(np.asarray(event["keys"], dtype=np.int64))
        effect = [
            *map(int, observed.observation["b2b_combo_garbage"][:2]),
            int(observed.reward["clear"]),
            int(observed.reward["attack"]),
            int(env._episode_ended),
        ]
        if (
            observed.observation["pieces"].tolist(),
            effect,
            ((env._board != 0) @ COLUMNS).tolist(),
        ) != (event["pieces_after"], event["effect"], event["board"]):
            raise ValueError(
                "Independent game replay differs on score, board, or reveal"
            )
    return len(prefix) + len(trace)


def cpu_smoke(args, roots, rules, arms=ARMS, domain=DOMAIN):
    environment = core()
    witnessed = []
    for root, state, prefix in roots:
        draws = raw_tail(root, 0, args.horizon + 13, domain)
        for arm in arms:
            trace = [forced_event(root, root["actions"][arm], draws)]
            checked = game_replay(root, prefix, trace, draws, environment)
            verified = audit(state, trace, draws, rules)
            witnessed.append(
                dict(
                    seed=root["seed"],
                    lock=root["lock"],
                    arm=arm,
                    game_locks=checked,
                    scalar_locks=verified,
                    reveal=draws[6],
                )
            )
    return witnessed


def verify(source, receipt, source_sha, rules, reference=None, frozen=None):
    if (
        receipt["source_sha256"] != source_sha
        or receipt["original_cap"] != source["cap"]
    ):
        raise ValueError("The live receipt does not match the exact source snapshot")
    arms = FROZEN_ARMS if frozen else ARMS
    if receipt["domain"] != (FROZEN_DOMAIN if frozen else DOMAIN):
        raise ValueError("Unexpected conditional bag domain")
    roots, selection = (
        frozen_cohort(source, frozen, source_sha, receipt["horizon"], rules)
        if frozen
        else cohort(source, receipt["horizon"], rules)
    )
    if json.dumps(selection, sort_keys=True) != json.dumps(
        receipt["selection"], sort_keys=True
    ):
        raise ValueError("Root selection drifted")
    indexed = {
        (root["seed"], root["lock"]): (root, state, prefix)
        for root, state, prefix in roots
    }
    environment = core()
    counts = Counter()
    seen = set()
    for fork in receipt["forks"]:
        key = fork["seed"], fork["lock"]
        root, state, prefix = indexed[key]
        world = (*key, fork["trial"])
        if world in seen or set(fork["arms"]) != set(arms):
            raise ValueError("Repeated fork world or incorrect arm membership")
        seen.add(world)
        draws = raw_tail(
            root, fork["trial"], receipt["horizon"] + 13, receipt["domain"]
        )
        if list(draws) != fork["draws"] or root["lock"] != fork["lock"]:
            raise ValueError("Recorded fork uses a different draw tape or root")
        for arm, branch in fork["arms"].items():
            trace = branch["trajectory"]
            if trace[0] != forced_event(root, root["actions"][arm], draws):
                raise ValueError("The forced first key or effect differs from source")
            counts["game_locks"] += game_replay(root, prefix, trace, draws, environment)
            counts["scalar_locks"] += audit(state, trace, draws, rules)
            if (
                endpoints(root, trace, receipt["horizon"]) != branch["endpoints"]
                or recovery(trace, branch["live"]["own_death"]) != branch["recovery"]
            ):
                raise ValueError("Reconstructed endpoint or recovery label differs")
            if (
                sum(ms > 100 for ms in branch["live"]["timings"])
                != branch["live"]["misses"]
            ):
                raise ValueError("Deadline misses differ from timings")
            if frozen:
                verify_live_suffix(branch, receipt["horizon"])
            counts["arms"] += 1
    if frozen:
        expected = {
            (*key, trial)
            for key in map(tuple, receipt["chosen"])
            for trial in range(receipt["tails"])
        }
        if seen != expected or len({tuple(key) for key in receipt["chosen"]}) != len(
            receipt["chosen"]
        ):
            raise ValueError(
                "Frozen receipt must contain every root and trial exactly once"
            )
        verify_admissions(receipt, indexed, rules)
        profile = receipt["profile"]
        if (
            profile["checkpoint"] != selected_fingerprints()
            or profile["planner"] != "closed2649"
        ):
            raise ValueError("Frozen gameplay did not use the selected hybrid profile")
    if summarize(receipt["forks"], receipt["horizon"], arms) != receipt["summary"]:
        raise ValueError("Paired summary drifted")
    verified = dict(
        counts, observed=paired_analysis(receipt["forks"], receipt["horizon"], arms)
    )
    if receipt.get("reference"):
        if reference is None:
            raise ValueError("Verify the extended receipt with its --reference")
        selected = [
            entry for entry in roots if identity(entry[0], frozen) in receipt["chosen"]
        ]
        if (
            match_reference(
                reference,
                selected,
                receipt["horizon"],
                receipt["tails"],
                source_sha,
                domain=receipt["domain"],
                frozen_sha=receipt.get("frozen_sha256"),
            )
            != receipt["reference"]
        ):
            raise ValueError("The archived shorter reference does not match")
        verified["extension"] = compare_horizons(
            json.loads(reference.read_bytes()), receipt
        )
    return verified


def verify_live_suffix(branch, horizon):
    live, trace = branch["live"], branch["trajectory"]
    outcome = branch["endpoints"][str(horizon)]
    suffix = trace[1:]
    bank_path = [event["effect"][0] for event in suffix]
    misses = [i for i, ms in enumerate(live["timings"]) if ms > 100]
    stop = (
        "deadline"
        if misses
        else "no_keys"
        if outcome["censored"]
        else "death"
        if outcome["died"]
        else "cap"
    )
    breaks = sum(a["effect"][0] >= 0 > b["effect"][0] for a, b in zip(trace, suffix))
    if (
        any(not isfinite(ms) or ms < 0 for ms in live["timings"])
        or len(live["timings"]) != len(suffix) + int(outcome["censored"])
        or misses not in ([], [len(suffix)])
        or live["locks"] != len(suffix)
        or live["keys_ready_within_deadline"] != len(suffix)
        or live["timely_prefix_locks"] != len(suffix)
        or live["stop_reason"] != stop
        or live["own_death"] != outcome["died"]
        or live["censored"] != outcome["censored"]
        or live["realized_attack"] != sum(event["effect"][3] for event in suffix)
        or live["cashable_terminal_surge_potential"] != outcome["payable"]
        or live["breaks"] != breaks
        or live["bank_path"] != bank_path
        or live["terminal_bank"] != (bank_path[-1] if bank_path else -1)
        or branch["scalar_verified_locks"] != len(trace)
    ):
        raise ValueError("The timed suffix ledger differs from the executed trajectory")


def verify_admissions(receipt, indexed, rules):
    admissions = receipt["admissions"]
    if set(admissions) != {f"{seed}:{lock}" for seed, lock in receipt["chosen"]}:
        raise ValueError("Expected one live admission receipt per frozen root")
    for seed, lock in receipt["chosen"]:
        root, _, _ = indexed[seed, lock]
        gate = admissions[f"{seed}:{lock}"]
        if gate["reason"] != "keep" or set(gate["actions"]) != set(FROZEN_ARMS):
            raise ValueError("Incorrect live admission gate or action names")
        for arm, entered in gate["actions"].items():
            action = root["actions"][arm]
            stored_keys = entered["canonical_keys"]
            keys = natural(stored_keys + [11] * (15 - len(stored_keys)))
            swap = keys[0] == 1
            known, _, hold, _, _ = root["public"]
            pose, _ = landing(
                root["board"], hold if swap else known[0], keys[swap:], rules
            )
            if (
                entered["placement"] != list(action["placement"])
                or entered["hold"] != (action["keys"][0] == 1)
                or swap != entered["hold"]
                or pose != action["placement"]
                or entered["effect"] != action["effect"]
                or not 0 <= entered["slot"] < gate["candidates"]
            ):
                raise ValueError(
                    "Live admission differs from independently replayed action"
                )
        if len({entry["slot"] for entry in gate["actions"].values()}) != len(
            FROZEN_ARMS
        ):
            raise ValueError("Actions share a live admission slot")


def identity(root, frozen):
    return [root["seed"], root["lock"]] if frozen else root["seed"]


def selected_fingerprints():
    fit = Path(__file__).with_name("fork_projection_fit01.json")
    return json.loads(fit.read_bytes())["source_sha256"]


def compare_horizons(reference, extension):
    short, long = str(reference["horizon"]), str(extension["horizon"])
    old = {(f["seed"], f["lock"], f["trial"]): f for f in reference["forks"]}
    arms = FROZEN_ARMS if extension.get("frozen_sha256") else ARMS
    count, delta = Counter(), defaultdict(list)
    for fresh in extension["forks"]:
        pair = old[fresh["seed"], fresh["lock"], fresh["trial"]]
        if fresh["draws"][: len(pair["draws"])] != pair["draws"]:
            raise ValueError("Recorded tapes do not share the archived shorter prefix")
        count["recorded_bag_prefixes"] += 1
        for arm in arms:
            longer = fresh["arms"][arm]["trajectory"][: int(short)]
            shorter = pair["arms"][arm]["trajectory"]
            count["same_short_keys"] += [m["keys"] for m in longer] == [
                m["keys"] for m in shorter
            ]
            count["compared_arms"] += 1
        a, b = (fresh["arms"][arm]["endpoints"] for arm in arms)
        if any(e[long]["stock_adjusted"] is None for e in (a, b)):
            continue

        def advantage(h):
            return 10 * (b[h]["credit"] - a[h]["credit"]) + 3 * (
                b[h]["stock"] - a[h]["stock"]
            )

        first = advantage(short)
        late = advantage(long) - first
        count["surviving_short_tenths"] += first
        count["surviving_late_tenths"] += late
        delta[fresh["seed"]].append(late)
    if delta:
        common = lcm(*(len(rows) for rows in delta.values()))
        sums = [sum(rows) * (common // len(rows)) for rows in delta.values()]
        mean_late_95 = bootstrap(sums, len(sums) * common * 10)
    else:
        mean_late_95 = None
    return dict(count, seed_mean_late_95=mean_late_95)


def paired_analysis(records, horizon, arms=ARMS):
    roots = defaultdict(list)
    resolved = defaultdict(list)
    observed = {arm: Counter() for arm in arms}
    sources = {arm: Counter() for arm in arms}
    next_pc_pairs = Counter()
    for record in records:
        a, b = (record["arms"][arm] for arm in arms)
        for arm, branch in zip(arms, (a, b), strict=True):
            info = branch["recovery"]
            pcs = info["perfect_clears"]
            observed[arm].update(
                perfect_clears=len(pcs),
                any_pc=bool(pcs),
                first_empty=info["first_empty"] is not None,
                observed_paid_cycle=info["first_paid_pc10"] is not None,
                next_paid=info["first_empty_followed_by_paid_pc10"] is True,
                next_paid_censored=info["first_empty_followed_by_paid_pc10"] is None,
                breaks=branch["live"]["breaks"],
                misses=branch["live"]["misses"],
            )
            sources[arm].update(
                branch["trajectory"][i - 1]["decision_reason"] for i in pcs
            )
        left, right = (
            branch["recovery"]["first_empty_followed_by_paid_pc10"] for branch in (a, b)
        )
        if left is not None and right is not None:
            next_pc_pairs[f"{arms[0]}_only"] += left and not right
            next_pc_pairs[f"{arms[1]}_only"] += right and not left
            next_pc_pairs["both"] += left and right
            next_pc_pairs["neither"] += not left and not right
        lo, hi = (branch["endpoints"][str(horizon)] for branch in (a, b))
        for arm, end in zip(arms, (lo, hi), strict=True):
            observed[arm]["forfeited_bank"] += (
                payable(end["bank"]) if end["died"] else 0
            )
        if lo["credit"] is not None and hi["credit"] is not None:
            resolved[record["seed"]].append(hi["credit"] - lo["credit"])
        if lo["stock_adjusted"] is None or hi["stock_adjusted"] is None:
            continue
        row = {
            k: hi[k] - lo[k]
            for k in ("generated", "net_payable", "credit", "stock", "rows")
        }
        row["tenths_adjusted"] = 10 * row["credit"] + 3 * row["stock"]
        if horizon > 8:
            early = [branch["endpoints"]["8"] for branch in (a, b)]
            row["tenths_late"] = row["tenths_adjusted"] - (
                10 * (early[1]["credit"] - early[0]["credit"])
                + 3 * (early[1]["stock"] - early[0]["stock"])
            )
        roots[record["seed"], record["lock"]].append((record["trial"], row))

    seeds = defaultdict(list)
    for (seed, _), rows in roots.items():
        seeds[seed].extend(rows)
    by_seed = {
        seed: dict(
            tails=len(rows), totals={k: sum(r[k] for _, r in rows) for k in rows[0][1]}
        )
        for seed, rows in seeds.items()
    }
    indicators = {}
    for field in (
        ("tenths_adjusted", "tenths_late") if horizon > 8 else ("tenths_adjusted",)
    ):
        controls = Counter()
        for rows in roots.values():
            folded = [
                [r[field] for trial, r in rows if trial % 2 == side] for side in (0, 1)
            ]
            if not all(folded):
                continue
            x, y = (sum(g) for g in folded)
            controls["roots"] += 1
            controls["decisive_both"] += x != 0 and y != 0
            controls["sign_agreement"] += x * y > 0
        indicators[field] = controls

    def seed_interval(values, scale):
        if not values:
            return None
        common = lcm(*(len(v) for v in values))
        sums = [sum(v) * (common // len(v)) for v in values]
        return bootstrap(sums, len(values) * common * scale)

    intervals = dict(
        credit=seed_interval(list(resolved.values()), 1),
        tenths_adjusted=seed_interval(
            [[r["tenths_adjusted"] for _, r in rows] for rows in seeds.values()], 10
        ),
    )
    result = dict(
        arms=observed,
        pc_source_reasons=sources,
        next_pc_pairs=next_pc_pairs,
        by_seed=by_seed,
        independent_half_signs=indicators,
        mean_seed_intervals=intervals,
    )
    if arms == FROZEN_ARMS:
        result["by_root"] = {
            f"{seed}:{lock}": {trial: delta for trial, delta in rows}
            for (seed, lock), rows in roots.items()
        }
    return result


def match_reference(
    path, roots, horizon, tails, source_sha, *, domain=DOMAIN, frozen_sha=None
):
    reference = json.loads(path.read_bytes())
    if (
        reference["source_sha256"] != source_sha
        or reference.get("frozen_sha256") != frozen_sha
        or reference["domain"] != domain
        or reference["tails"] != tails
        or reference["horizon"] >= horizon
    ):
        raise ValueError(
            "The extension requires the exact shorter source and tail count"
        )
    indexed = {(root["seed"], root["lock"]): root for root, _, _ in roots}
    checked = set()
    for pair in reference["forks"]:
        key = pair["seed"], pair["lock"]
        if key not in indexed:
            raise ValueError("The extension cannot select a different cohort")
        root = indexed[key]
        draws = raw_tail(root, pair["trial"], horizon + 13, domain)
        if (
            root["lock"] != pair["lock"]
            or list(draws[: len(pair["draws"])]) != pair["draws"]
        ):
            raise ValueError(
                "The extended tape diverges from a recorded shorter prefix"
            )
        checked.add((*key, pair["trial"]))
    if checked != {(*key, trial) for key in indexed for trial in range(tails)}:
        raise ValueError(
            "The extension does not cover exactly the reference roots and trials"
        )
    return dict(
        sha256=digest(path),
        horizon=reference["horizon"],
        bag_prefixes_verified=len(checked),
    )


def run(args, source, roots, receipt, rules):
    from public_mcts import run_episode
    from qtris.survival import live_pc10 as live
    from qtris.survival.game import MatchedEnv, PressureLaw
    from qtris.survival.geometry_residual import checkpoint_hashes
    from qtris.training.attack_risk import resolve_checkpoint
    from visible_survival_follow import restore

    frozen = receipt.get("frozen_sha256")
    arms = FROZEN_ARMS if frozen else ARMS
    if frozen:
        checkpoint = SELECTED_CHECKPOINT
        expected_hashes = selected_fingerprints()
    else:
        checkpoint = Path(source["arms"]["selected"])
        expected_hashes = source["fingerprints"]["selected"]
    hashes = checkpoint_hashes(resolve_checkpoint(checkpoint))
    if hashes != expected_hashes:
        raise ValueError(
            "Live checkpoint differs from the selected production checkpoint"
        )
    builder = live.native_library

    def library(path, *pos, **kwargs):
        return (
            args.guard_library.resolve()
            if path.name == "visible_survival.c"
            else builder(path, *pos, **kwargs)
        )

    guard = (
        patch.object(live, "native_library", library)
        if args.guard_library
        else nullcontext()
    )
    with (
        guard,
        live.open_live_pc10(
            checkpoint,
            cap=source["cap"],
            planner="closed2649",
            known_zero_garbage=True,
            cpuct=1.5,
        ) as player,
    ):
        config = player.fallback.searcher.cfg
        if (
            config.c_puct,
            config.gamma,
            config.num_simulations,
            config.leaves_per_round,
            player.fallback.search_budget,
        ) != (1.5, 0.97, 256, 16, 0.088) or not config.total_attack_credit:
            raise ValueError("Live search differs from the selected production profile")
        receipt["profile"] = dict(
            checkpoint=hashes,
            device=player.fallback.device,
            planner="closed2649",
            bellman_sha256=digest(Path(player.library._name)),
            guard_sha256=digest(player.args.visible_survival_library),
            salvage_sha256=digest(Path(player.salvage.library._name)),
        )
        for i, (root, state, prefix) in enumerate(roots):
            for trial in range(args.tails):
                draws = raw_tail(root, trial, args.horizon + 13, receipt["domain"])
                order = arms[::-1] if (i + trial + int(args.reverse)) % 2 else arms
                pair = dict(
                    seed=root["seed"],
                    lock=root["lock"],
                    trial=trial,
                    draws=draws,
                    order=order,
                    arms={},
                )
                for arm in order:
                    game = MatchedEnv(root["seed"], PressureLaw(), source["cap"])
                    first = forced_event(root, root["actions"][arm], draws)
                    policy = Continuation(
                        player, game, prefix, first, draws, root, rules, restore
                    )
                    suffix = []
                    result = run_episode(policy, game, args.horizon - 1, True, suffix)
                    if frozen:
                        key = f"{root['seed']}:{root['lock']}"
                        admission = receipt["admissions"].setdefault(
                            key, policy.admission
                        )
                        if admission != policy.admission:
                            raise ValueError(
                                "Production root admission changed between branches"
                            )
                    for event, reason in zip(
                        suffix,
                        player.reasons[len(prefix) + 1 : len(prefix) + 1 + len(suffix)],
                        strict=True,
                    ):
                        event["decision_reason"] = reason
                    trace = [first, *suffix]
                    verified = audit(state, trace, draws, rules)
                    end = endpoints(root, trace, args.horizon)
                    if (
                        end[str(args.horizon)]["payable"]
                        != result["cashable_terminal_surge_potential"]
                    ):
                        raise ValueError(
                            "The forced placement and suffix payable ledgers differ"
                        )
                    pair["arms"][arm] = dict(
                        live=result,
                        endpoints=end,
                        recovery=recovery(trace, result["own_death"]),
                        trajectory=trace,
                        scalar_verified_locks=verified,
                        book=player.report([*prefix, *trace]),
                    )
                    print(
                        root["seed"],
                        root["lock"],
                        trial,
                        arm,
                        end[str(args.horizon)]["credit"],
                        result["stop_reason"],
                        flush=True,
                    )
                receipt["forks"].append(pair)
                receipt["summary"] = summarize(receipt["forks"], args.horizon, arms)
                save(args.out, receipt)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--cpu-smoke", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--tails", type=int, default=2)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--guard-library", type=Path)
    parser.add_argument("--guard-sha256")
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--frozen", type=Path, help="Two safe keyed actions per frozen source root"
    )
    args = parser.parse_args()
    if (
        (args.out.exists() and not args.verify)
        or args.horizon < 2
        or args.tails < 1
        or args.limit < 1
    ):
        parser.error("Use a fresh result, at least two locks and one root and tail")
    if args.guard_library and digest(args.guard_library) != args.guard_sha256:
        parser.error("The guard binary must match --guard-sha256")
    payload = args.source.read_bytes()
    source = json.loads(payload)
    source_sha = sha256(payload).hexdigest()
    frozen_bytes = args.frozen.read_bytes() if args.frozen else None
    frozen = json.loads(frozen_bytes) if frozen_bytes else None
    frozen_sha = sha256(frozen_bytes).hexdigest() if frozen_bytes else None
    arms = FROZEN_ARMS if frozen else ARMS
    domain = FROZEN_DOMAIN if frozen else DOMAIN
    rules = shapes_and_kicks()
    if args.verify:
        receipt_bytes = args.out.read_bytes()
        receipt = json.loads(receipt_bytes)
        if receipt.get("frozen_sha256") != frozen_sha:
            parser.error("Verify with the exact frozen candidate file used at launch")
        checked = verify(
            source,
            receipt,
            source_sha,
            rules,
            args.reference,
            frozen,
        )
        if frozen:
            checked.update(
                source_sha256=source_sha,
                frozen_sha256=frozen_sha,
                receipt_sha256=sha256(receipt_bytes).hexdigest(),
            )
        print(json.dumps(checked), flush=True)
        return
    roots, selection = (
        frozen_cohort(source, frozen, source_sha, args.horizon, rules)
        if frozen
        else cohort(source, args.horizon, rules)
    )
    roots = [
        entry for entry in roots if args.seed is None or entry[0]["seed"] == args.seed
    ][: args.limit]
    receipt = dict(
        source_sha256=source_sha,
        original_cap=source["cap"],
        horizon=args.horizon,
        tails=args.tails,
        domain=domain,
        selection=selection,
        chosen=[identity(root, frozen) for root, _, _ in roots],
        forks=[],
    )
    if frozen:
        receipt.update(frozen_sha256=frozen_sha, admissions={})
    if args.reference:
        receipt["reference"] = match_reference(
            args.reference,
            roots,
            args.horizon,
            args.tails,
            source_sha,
            domain=domain,
            frozen_sha=frozen_sha,
        )
    if args.cpu_smoke:
        receipt["smoke"] = cpu_smoke(args, roots, rules, arms, domain)
    save(args.out, receipt)
    print(f"{len(roots)} eligible roots selected", flush=True)
    if args.run:
        if not roots:
            raise ValueError("No eligible paired roots in this source snapshot")
        run(args, source, roots, receipt, rules)


if __name__ == "__main__":
    main()
