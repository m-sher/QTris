"""Compare two archived physical actions under the same live hybrid on new bags."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
from math import lcm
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
DOMAIN = "qtris-hybrid-recovery-fork-v1"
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


def advance(state, event, raw, rules):
    if event["pieces_before"] != state.pieces(raw):
        raise ValueError(
            "Key archive disagrees with independently reconstructed preview"
        )
    keys = natural(event["keys"])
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
    if (event["board"], event["effect"], event["pieces_after"]) != (
        list(board),
        [bank, combo, lines, generated, int(dead)],
        after.pieces(raw),
    ):
        raise ValueError(
            "Key archive disagrees with independent geometry, scoring, or survival"
        )
    return after, (piece, tuple(sorted(footprint)), pose[-1], after), keys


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


def summarize(records, horizon):
    deaths, censored, metrics = Counter(), Counter(), Counter()
    for pair in records:
        a, b = (pair["arms"][arm] for arm in ARMS)
        low, high = (side["endpoints"][str(horizon)] for side in (a, b))
        for arm, side in zip(ARMS, (low, high), strict=True):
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
        install_bags(self.game, self.draws, mask)
        self.restore(self.player.fallback, self.game, [self.forced], self.rules)
        self.player.reasons.extend(["archived"] * len(self.prefix) + ["forced_first"])

    @property
    def last_completed_simulations(self):
        return self.player.last_completed_simulations

    def decide(self, observation):
        return self.player.decide(observation)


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


def cpu_smoke(args, roots, rules):
    environment = core()
    witnessed = []
    for root, state, prefix in roots:
        draws = raw_tail(root, 0, args.horizon + 13, DOMAIN)
        for arm in ARMS:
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


def verify(source, receipt, source_sha, rules, reference=None):
    if receipt["source_sha256"] != source_sha:
        raise ValueError("The live receipt does not match the exact source snapshot")
    roots, selection = cohort(source, receipt["horizon"], rules)
    if json.dumps(selection, sort_keys=True) != json.dumps(
        receipt["selection"], sort_keys=True
    ):
        raise ValueError("Root selection drifted")
    indexed = {root["seed"]: (root, state, prefix) for root, state, prefix in roots}
    environment = core()
    counts = Counter()
    for fork in receipt["forks"]:
        root, state, prefix = indexed[fork["seed"]]
        draws = raw_tail(root, fork["trial"], receipt["horizon"] + 13, DOMAIN)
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
            counts["arms"] += 1
    if summarize(receipt["forks"], receipt["horizon"]) != receipt["summary"]:
        raise ValueError("Paired summary drifted")
    verified = dict(
        counts, observed=paired_analysis(receipt["forks"], receipt["horizon"])
    )
    if receipt.get("reference"):
        if reference is None:
            raise ValueError("Verify the extended receipt with its --reference")
        selected = [entry for entry in roots if entry[0]["seed"] in receipt["chosen"]]
        if (
            match_reference(
                reference, selected, receipt["horizon"], receipt["tails"], source_sha
            )
            != receipt["reference"]
        ):
            raise ValueError("The archived shorter reference does not match")
        verified["extension"] = compare_horizons(
            json.loads(reference.read_bytes()), receipt
        )
    return verified


def compare_horizons(reference, extension):
    short, long = str(reference["horizon"]), str(extension["horizon"])
    old = {(f["seed"], f["trial"]): f for f in reference["forks"]}
    count, delta = Counter(), defaultdict(list)
    for fresh in extension["forks"]:
        pair = old[fresh["seed"], fresh["trial"]]
        if fresh["draws"][: len(pair["draws"])] != pair["draws"]:
            raise ValueError("Recorded tapes do not share the archived shorter prefix")
        count["recorded_bag_prefixes"] += 1
        for arm in ARMS:
            longer = fresh["arms"][arm]["trajectory"][: int(short)]
            shorter = pair["arms"][arm]["trajectory"]
            count["same_short_keys"] += [m["keys"] for m in longer] == [
                m["keys"] for m in shorter
            ]
            count["compared_arms"] += 1
        a, b = (fresh["arms"][arm]["endpoints"] for arm in ARMS)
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


def paired_analysis(records, horizon):
    roots = defaultdict(list)
    resolved = defaultdict(list)
    observed = {arm: Counter() for arm in ARMS}
    sources = {arm: Counter() for arm in ARMS}
    next_pc_pairs = Counter()
    for record in records:
        a, b = (record["arms"][arm] for arm in ARMS)
        for arm, branch in zip(ARMS, (a, b), strict=True):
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
            next_pc_pairs["selected_only"] += left and not right
            next_pc_pairs["paired_fit_only"] += right and not left
            next_pc_pairs["both"] += left and right
            next_pc_pairs["neither"] += not left and not right
        lo, hi = (branch["endpoints"][str(horizon)] for branch in (a, b))
        for arm, end in zip(ARMS, (lo, hi), strict=True):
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
        roots[record["seed"]].append((record["trial"], row))

    by_seed = {
        seed: dict(
            tails=len(rows), totals={k: sum(r[k] for _, r in rows) for k in rows[0][1]}
        )
        for seed, rows in roots.items()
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
            [[r["tenths_adjusted"] for _, r in rows] for rows in roots.values()], 10
        ),
    )
    return dict(
        arms=observed,
        pc_source_reasons=sources,
        next_pc_pairs=next_pc_pairs,
        by_seed=by_seed,
        independent_half_signs=indicators,
        mean_seed_intervals=intervals,
    )


def match_reference(path, roots, horizon, tails, source_sha):
    reference = json.loads(path.read_bytes())
    if (
        reference["source_sha256"] != source_sha
        or reference["tails"] != tails
        or reference["horizon"] >= horizon
    ):
        raise ValueError(
            "The extension requires the exact shorter source and tail count"
        )
    indexed = {root["seed"]: root for root, _, _ in roots}
    checked = set()
    for pair in reference["forks"]:
        if pair["seed"] not in indexed:
            raise ValueError("The extension cannot select a different cohort")
        root = indexed[pair["seed"]]
        draws = raw_tail(root, pair["trial"], horizon + 13, DOMAIN)
        if (
            root["lock"] != pair["lock"]
            or list(draws[: len(pair["draws"])]) != pair["draws"]
        ):
            raise ValueError(
                "The extended tape diverges from a recorded shorter prefix"
            )
        checked.add((pair["seed"], pair["trial"]))
    if checked != {(seed, trial) for seed in indexed for trial in range(tails)}:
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

    checkpoint = Path(source["arms"]["selected"])
    hashes = checkpoint_hashes(resolve_checkpoint(checkpoint))
    if hashes != source["fingerprints"]["selected"]:
        raise ValueError("Live checkpoint differs from the selected fresh arm")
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
                draws = raw_tail(root, trial, args.horizon + 13, DOMAIN)
                order = ARMS[::-1] if (i + trial + int(args.reverse)) % 2 else ARMS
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
                receipt["summary"] = summarize(receipt["forks"], args.horizon)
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
    rules = shapes_and_kicks()
    if args.verify:
        print(
            json.dumps(
                verify(
                    source,
                    json.loads(args.out.read_bytes()),
                    sha256(payload).hexdigest(),
                    rules,
                    args.reference,
                )
            ),
            flush=True,
        )
        return
    roots, selection = cohort(source, args.horizon, rules)
    roots = [
        entry for entry in roots if args.seed is None or entry[0]["seed"] == args.seed
    ][: args.limit]
    receipt = dict(
        source_sha256=sha256(payload).hexdigest(),
        original_cap=source["cap"],
        horizon=args.horizon,
        tails=args.tails,
        domain=DOMAIN,
        selection=selection,
        chosen=[root["seed"] for root, _, _ in roots],
        forks=[],
    )
    if args.reference:
        receipt["reference"] = match_reference(
            args.reference, roots, args.horizon, args.tails, receipt["source_sha256"]
        )
    if args.cpu_smoke:
        receipt["smoke"] = cpu_smoke(args, roots, rules)
    save(args.out, receipt)
    print(f"{len(roots)} eligible roots selected", flush=True)
    if args.run:
        if not roots:
            raise ValueError("No eligible paired roots in this source snapshot")
        run(args, source, roots, receipt, rules)


if __name__ == "__main__":
    main()
