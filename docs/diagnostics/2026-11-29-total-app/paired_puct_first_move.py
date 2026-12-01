"""Fork first physical PUCT divergences into one common live continuation."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch


P = Path(__file__).resolve().parent / "pc_patterns"
sys.path.insert(0, str(P))
bootstrap = import_module("paired_seed_bootstrap").bootstrap


HORIZONS = (8, 16, 32)
ARMS = ("puct_15", "puct_30")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def effect(event):
    return event["board"], event["effect"], event["pieces_after"]


def stock(board):
    return sum(row.bit_count() for row in board)


def payable(bank):
    return bank if bank >= 4 else 0


def cohort(source):
    if source["arms"] != dict(zip(ARMS, (1.5, 3.0), strict=True)):
        raise ValueError("Expected the matched prior-weight panel")
    if any([g["seed"] for g in source[a]] != source["seeds"] for a in ARMS):
        raise ValueError("The source arms differ in their reset seeds")
    matched, selection = [], []
    for left, right in zip(*(source[a] for a in ARMS), strict=True):
        paths = [g["trajectory"] for g in (left, right)]
        idx = next(
            (i for i, (a, b) in enumerate(zip(*paths)) if effect(a) != effect(b)),
            None,
        )
        if idx is None:
            selection.append(
                dict(seed=left["seed"], excluded=["no_physical_divergence"])
            )
            continue
        a, b = [p[idx] for p in paths]
        if a["pieces_before"] != b["pieces_before"]:
            raise ValueError("Divergence lacks a common public observation")
        before = paths[0][idx - 1] if idx else None
        bank = before["effect"][0] if before else -1
        cells = stock(before["board"]) if before else 0
        reasons = [a["decision_reason"], b["decision_reason"]]
        excluded = [
            reason
            for reason, invalid in (
                ("nonordinary_action", reasons != ["anytime_mcts"] * 2),
                ("bank_below_four", bank < 4),
                ("empty_root", not cells),
                ("empty_hold", not a["pieces_before"][1]),
                (
                    "less_than_32_archived_locks",
                    min(left["locks"], right["locks"], source["cap"]) - idx
                    < HORIZONS[-1],
                ),
            )
            if invalid
        ]
        target = dict(
            seed=left["seed"],
            lock=idx + 1,
            bank=bank,
            stock=cells,
            initial_pieces=a["pieces_before"],
            reasons=reasons,
            keys={arm: e["keys"] for arm, e in zip(ARMS, (a, b), strict=True)},
            excluded=excluded,
        )
        selection.append(target)
        if not excluded:
            if before["effect"][4] or a["effect"][4] or b["effect"][4]:
                raise ValueError("Expected two surviving first placements")
            matched.append((target, left, (a, b)))
    return matched, selection


def endpoint(route, start_bank, start_stock, h):
    moves = route[:h]
    died = bool(moves and moves[-1]["effect"][4])
    complete = len(moves) == h or died
    generated = sum(s["effect"][3] for s in moves)
    rows = sum(s["effect"][2] for s in moves)
    cells = stock(moves[-1]["board"]) if moves else start_stock
    if cells != start_stock + 4 * len(moves) - 10 * rows:
        raise ValueError("Zero-garbage fork disagrees with material conservation")
    bank = moves[-1]["effect"][0] if moves else start_bank
    terminal = None if not complete else 0 if died else payable(bank)
    delta = terminal - payable(start_bank) if terminal is not None else None
    return dict(
        locks=len(moves),
        died=died,
        censored=not complete,
        generated=generated,
        bank=bank,
        payable=terminal,
        net_payable=delta,
        credit=generated + delta if delta is not None else None,
        rows=rows,
        stock=cells,
    )


def value_summary(gains, scale=1):
    denom = scale * len(gains)
    return dict(
        count=len(gains),
        sum=sum(gains) / scale,
        mean=sum(gains) / denom if gains else None,
        mean_paired_seed95=bootstrap(gains, denom) if gains else None,
    )


def summarize(records):
    results = {}
    for h in HORIZONS:
        seen = Counter()
        differences = {k: [] for k in ("generated", "net_payable", "credit")}
        surviving = {k: [] for k in ("rows", "stock", "credit", "stock_adjusted")}
        for r in records:
            lo, hi = (r["arms"][a]["endpoints"][str(h)] for a in ARMS)
            seen["pairs"] += 1
            for label, end in (("baseline", lo), ("treated", hi)):
                seen[f"{label}_deaths"] += end["died"]
                seen[f"{label}_censored"] += end["censored"]
            if lo["censored"] or hi["censored"]:
                continue
            seen["resolved_pairs"] += 1
            for k in differences:
                differences[k].append(hi[k] - lo[k])
            gain = hi["credit"] - lo["credit"]
            seen["wins"] += gain > 0
            seen["ties"] += gain == 0
            if lo["died"] or hi["died"]:
                continue
            seen["joint_survivors"] += 1
            for k in ("rows", "stock", "credit"):
                surviving[k].append(hi[k] - lo[k])
            surviving["stock_adjusted"].append(
                10 * gain + 3 * (hi["stock"] - lo["stock"])
            )
        results[str(h)] = dict(
            counts=seen,
            resolved={k: value_summary(v) for k, v in differences.items()},
            jointly_surviving={
                k: value_summary(v, 10 if k == "stock_adjusted" else 1)
                for k, v in surviving.items()
            },
        )
    return results


def verify_fork(root, original, expected, result, rules, environment, verify_keys):
    suffix = result["trajectory"]
    if suffix and effect(suffix[0]) != effect(expected):
        raise ValueError("Forced action differs from the archived physical lock")
    if sum(t > 100 for t in result["timings"]) != result["misses"]:
        raise ValueError("Serialized mistakes differ from recorded deadline misses")
    index = root["lock"] - 1
    trajectory = [*original["trajectory"][:index], *suffix]
    combined = dict(
        seed=root["seed"],
        trajectory=trajectory,
        locks=len(trajectory),
        own_death=result["own_death"],
        censored=result["censored"],
        realized_attack=sum(e["effect"][3] for e in trajectory),
        breaks=sum(
            a["effect"][0] >= 0 > b["effect"][0]
            for a, b in zip(trajectory, trajectory[1:])
        ),
        terminal_bank=trajectory[-1]["effect"][0],
        cashable_terminal_surge_potential=result["cashable_terminal_surge_potential"],
    )
    verified = verify_keys(combined, environment, rules)
    if verified != len(trajectory):
        raise ValueError("Incomplete protocol or independent key replay")
    return verified


def verify_receipt(args, roots, selection):
    from chain_audit import shapes_and_kicks
    from full_leaf_live_verify import verify_keys
    from known_book_keycheck import core

    recorded = json.loads(args.out.read_bytes())
    if (
        recorded["source_sha256"] != digest(args.source)
        or recorded["selection"] != selection
    ):
        raise ValueError("Fork panel differs from the original selection")
    rules, environment = shapes_and_kicks(), core()
    checked = 0
    for (root, original, expected), pair in zip(roots, recorded["forks"], strict=True):
        if (root["seed"], root["lock"]) != (pair["seed"], pair["lock"]):
            raise ValueError("Recorded fork uses a different start")
        for name, first in zip(ARMS, expected, strict=True):
            result = pair["arms"][name]
            verified = verify_fork(
                root, original, first, result, rules, environment, verify_keys
            )
            endpoints = {
                str(h): endpoint(result["trajectory"], root["bank"], root["stock"], h)
                for h in HORIZONS
            }
            if (
                verified != result["verified_prefix_and_suffix_locks"]
                or endpoints != result["endpoints"]
            ):
                raise ValueError(
                    "Verified keys and endpoint ledger differ from the receipt"
                )
            checked += verified
    if summarize(recorded["forks"]) != recorded["summary"]:
        raise ValueError("Paired statistics differ from the recorded endpoints")
    print("Verified prefix and suffix locks", checked, flush=True)


def run(args, source, roots, receipt):
    from chosen_survival_fork import FirstPlacement
    from public_mcts import run_episode
    from qtris.survival import live_pc10 as live
    from qtris.survival.game import MatchedEnv, PressureLaw
    from chain_audit import shapes_and_kicks
    from full_leaf_live_verify import verify_keys
    from known_book_keycheck import core
    from mcts_pc_options import lock_keys

    checkpoint = Path(source["checkpoint"])
    hashes = {name: digest(checkpoint / name) for name in source["checkpoint_sha256"]}
    if hashes != source["checkpoint_sha256"]:
        raise ValueError("Live checkpoint differs from the parent trace")
    rules, environment = shapes_and_kicks(), core()
    build = live.native_library

    def library(path, *pos, **kw):
        if path.name == "visible_survival.c":
            return args.guard_library.resolve()
        return build(path, *pos, **kw)

    with (
        patch.object(live, "native_library", library),
        live.open_live_pc10(
            checkpoint,
            cap=source["cap"],
            planner="closed2649",
            known_zero_garbage=True,
            cpuct=1.5,
        ) as player,
    ):
        cfg = player.fallback.searcher.cfg
        if (
            cfg.c_puct != 1.5
            or cfg.gamma != 0.97
            or cfg.num_simulations != 256
            or cfg.leaves_per_round != 16
            or not cfg.total_attack_credit
            or player.fallback.return_scale != 1
            or player.fallback.search_budget != 0.088
            or player.fallback.device != "/GPU:0"
        ):
            raise ValueError("Expected the pinned production GPU continuation")
        receipt["profile"] = dict(
            search=asdict(cfg),
            device=player.fallback.device,
            fallback_budget_ms=1000 * player.fallback.search_budget,
            planner="closed2649",
            guard_library_sha256=digest(args.guard_library),
            checkpoint_sha256=hashes,
            assets={
                name: digest(P / name)
                for name in (
                    "retro_capture192_book.json",
                    "retro_closure_full01.json.gz",
                    "retro_retile_closed2649_01.json.gz",
                    "retro_public_reset5040_01.json.gz",
                )
            },
        )
        for i, (root, original, expected) in enumerate(roots):
            idx, seed = root["lock"] - 1, root["seed"]
            prefix = original["trajectory"][:idx]
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            pair = dict(seed=seed, lock=idx + 1, order=order, arms={})
            for name in order:
                if player.fallback._job is not None:
                    player.fallback._job.result()
                game = MatchedEnv(seed, PressureLaw(), source["cap"])
                fork = FirstPlacement(
                    player, game, prefix, lock_keys(root["keys"][name]), rules
                )
                suffix = []
                result = run_episode(fork, game, HORIZONS[-1], True, suffix)
                result["trajectory"] = suffix
                verified = verify_fork(
                    root,
                    original,
                    expected[ARMS.index(name)],
                    result,
                    rules,
                    environment,
                    verify_keys,
                )
                pair["arms"][name] = dict(
                    **result,
                    verified_prefix_and_suffix_locks=verified,
                    endpoints={
                        str(h): endpoint(suffix, root["bank"], root["stock"], h)
                        for h in HORIZONS
                    },
                )
                print(
                    seed,
                    idx + 1,
                    name,
                    len(suffix),
                    result["own_death"],
                    result["misses"],
                    flush=True,
                )
            receipt["forks"].append(pair)
            receipt["summary"] = summarize(receipt["forks"])
            save(args.out, receipt)


def save(path, result):
    temp = path.with_name(path.name + ".in-progress")
    temp.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--guard-library", type=Path)
    parser.add_argument("--guard-sha256")
    args = parser.parse_args()
    if args.out.exists() and not args.verify:
        parser.error("Choose a fresh report")
    source = json.loads(args.source.read_bytes())
    roots, selection = cohort(source)
    if args.verify:
        verify_receipt(args, roots, selection)
        return
    receipt = dict(
        source_sha256=digest(args.source),
        cap=source["cap"],
        endpoints=HORIZONS,
        selection=selection,
        forks=[],
    )
    if args.plan_only:
        save(args.out, receipt)
        print(f"{len(roots)} of {len(selection)} pairs eligible", flush=True)
        return
    if not args.guard_library or digest(args.guard_library) != args.guard_sha256:
        parser.error("Pin the selected native guard by artifact and SHA-256")
    run(args, source, roots, receipt)


if __name__ == "__main__":
    main()
