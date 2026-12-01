"""Measure native MCTS depth sensitivity on recorded public fallback roots."""

import argparse
from collections import Counter
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

from chain_audit import assert_live, landing, score, shapes_and_kicks
from known_book_keycheck import core
from mcts_pc_options import independent_step, ledger, lock_keys, public_roots
from pc10_early_pc5 import public, replay
from retro_book import payable
from retro_boundary_hold_value import fallback, raw_tail
from retro_reentry import load_rollout


CREDIT_SCALE = 0.006
GAMMA = 0.97
CONSTANT = 0.15
FORK_HORIZON = 32
FORK_TAILS = 8
MODES = {
    "base": (0, 0, 0),
    "coherent": (0, 1, 1),
    "edge_only": (0, 1, 0),
    "leaf_plus": (0.05, 0, 0),
    "leaf_minus": (-0.05, 0, 0),
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def probe(lib):
    fn = c.CDLL(str(lib.resolve())).probe_mcts_depth
    ptr = c.c_void_p
    fn.argtypes = [
        ptr,
        ptr,
        c.c_int,
        c.c_int,
        c.c_int64,
        ptr,
        c.c_int,
        ptr,
        ptr,
        c.c_int,
        c.c_int,
        c.c_float,
        c.c_float,
        c.c_float,
        c.c_int,
        ptr,
        ptr,
    ]
    fn.restype = c.c_int
    return fn


def public_world(board, state):
    _, _, bank, combo, pieces, remainder = state
    serialized = json.dumps([board, bank, combo, pieces, remainder]).encode()
    rng = Random(sha256(b"depth-audit-v1" + serialized).digest())
    pending = [i for i in range(1, 8) if remainder & (1 << (i - 1))]
    rng.shuffle(pending)
    return rng.randrange(1, 2_147_483_647), pending


def candidate(keys, state, rules):
    _, board, bank, combo, pieces, _ = state
    hold = int(keys[0] == 1)
    kind = (pieces[1] or pieces[2]) if hold else pieces[0]
    move, cells = landing(board, kind, keys[hold:], rules)
    after = board.copy()
    for row, col in cells:
        after[row] |= 1 << col
    lines = after.count(1023)
    next_bank, next_combo, attack = score(
        lines, move[-1], all(r in (0, 1023) for r in after), bank, combo
    )[0]
    return [hold, *move], dict(
        keys=keys,
        board=[0] * lines + [r for r in after if r != 1023],
        effect=[next_bank, next_combo, lines, attack, 0],
        hold=pieces[0] if hold else pieces[1],
    )


def gauge(fn, state, row, sims, rules):
    _, board, bank, combo, pieces, _ = state
    cards, pending = public_world(board, state)
    keys, prior = zip(*row["candidates"], strict=True)
    keys = [tuple(v) for v in keys]
    desc, outcomes = zip(*(candidate(k, state, rules) for k in keys), strict=True)
    a_board = np.asarray(board, np.uint16)
    a_pieces, a_pending, a_desc = (
        np.ascontiguousarray(data, np.int32) for data in (pieces, pending, desc)
    )
    a_prior = np.asarray(prior, np.float32)
    cases = {}
    for label, (offset, baseline, center_leaves) in MODES.items():
        output = np.zeros((len(keys), 10), np.float32)
        metadata = np.zeros(6, np.int32)
        status = fn(
            a_board.ctypes.data,
            a_pieces.ctypes.data,
            bank,
            combo,
            cards,
            a_pending.ctypes.data,
            len(a_pending),
            a_desc.ctypes.data,
            a_prior.ctypes.data,
            len(a_prior),
            sims,
            CONSTANT,
            offset,
            baseline,
            center_leaves,
            output.ctypes.data,
            metadata.ctypes.data,
        )
        if status != 1:
            raise RuntimeError(
                f"Native probe failed for {row['seed']}/{row['lock']}: {status}"
            )
        index, completed, max_depth, slots, nonsaturated, terminals = map(int, metadata)
        if completed != sims or not output[index, 0]:
            raise ValueError("Fixed native budget or root winner differs")
        cases[label] = dict(
            winner=index,
            max_depth=max_depth,
            root_slots=slots,
            nonsaturated_live=nonsaturated,
            terminals=terminals,
            values=output.tolist(),
        )
    base, coherent = (np.asarray(cases[m]["values"]) for m in ("base", "coherent"))
    same_visits = bool(np.array_equal(base[:, 0], coherent[:, 0]))
    shift = None
    if same_visits:
        both = base[:, 0] > 0
        shift = float(
            np.max(
                np.abs(
                    base[both, 1:3] - coherent[both, 1:3] - CREDIT_SCALE / (1 - GAMMA)
                )
            )
        )
    return dict(
        seed=row["seed"],
        lock=row["lock"],
        keys=keys,
        effects=[d["effect"][:4] for d in outcomes],
        bank=bank,
        public_world=[cards, pending],
        sims=sims,
        modes=cases,
        same_visits=same_visits,
        coherent_shift_error=shift,
    )


def compare(cases, group):
    checked = Counter()
    depth_gaps, offsets = [], []
    for root in cases:
        if group == "saturated" and root["modes"]["base"]["nonsaturated_live"]:
            continue
        if group == "nonsaturated" and not root["modes"]["base"]["nonsaturated_live"]:
            continue
        checked["roots"] += 1
        checked["same_visits_coherent"] += root["same_visits"]
        base = root["modes"]["base"]
        win = base["winner"]
        values = np.asarray(base["values"])
        seen = values[(values[:, 0] > 0) & (values[:, 9] == 1)]
        depth_gaps.append([float(np.ptp(seen[:, 3])), float(np.ptp(seen[:, 4]))])
        offsets.append(
            [float(np.ptp(seen[:, 5])) * 0.05, float(np.ptp(seen[:, 6])) * 0.05]
        )
        for label, mode in root["modes"].items():
            changed = mode["winner"] != win
            checked[f"{label}_different"] += changed
            if changed:
                new = mode["winner"]
                checked[f"{label}_switch_to_nonclear"] += (
                    root["effects"][win][2] > 0 and root["effects"][new][2] == 0
                )
                checked[f"{label}_switch_to_clear"] += (
                    root["effects"][win][2] == 0 and root["effects"][new][2] > 0
                )
    return dict(
        counts=checked,
        depth_range_median=np.median(depth_gaps, axis=0).tolist() if depth_gaps else [],
        offset_range_median=np.median(offsets, axis=0).tolist() if offsets else [],
    )


def audit_columns():
    return [
        "visits",
        "empirical_q",
        "refreshed_q",
        "empirical_depth",
        "refreshed_depth",
        "empirical_discount_mass",
        "refreshed_discount_mass",
        "empirical_terminal_mass",
        "refreshed_terminal_mass",
        "final_gate",
    ]


def deferred(root):
    base, small = (root["modes"][m]["winner"] for m in ("base", "leaf_minus"))
    if root["effects"][base][2] and not root["effects"][small][2]:
        return tuple(root["keys"][base]), tuple(root["keys"][small])
    return None


def continue_scalar(root, move, raw, engine, rules, environment):
    _, _, hold, bank, combo = root["public"]
    if not hold:
        raise ValueError("The fork needs an occupied hold for one draw per lock")
    start_bank = bank
    board, tail = list(root["board"]), []
    for i in range(FORK_HORIZON):
        visible = raw[i : i + 6]
        if i:
            move = fallback(engine, board, visible, hold, bank, combo)
        if move is None:
            break
        before = bank
        board, bank, combo, hold = independent_step(
            board, visible[0], hold, bank, combo, move, rules
        )
        assert_live(board)
        if hold != move["hold"] or bank < before:
            raise ValueError("Physical witness spends the bank or changes the hold")
        tail.append(move)
    verified = replay(
        environment, root["seed"], root["public"], raw, tail, root["board"], rules
    )
    return {"locks": verified, **ledger(tail, start_bank), "steps": tail}


def holdout(cases, archived, rules):
    engine, environment = load_rollout(), core()
    records = []
    for root, state, keys in cases:
        context = dict(
            seed=root["seed"], lock=root["lock"], public=public(state), board=state[1]
        )
        first = [candidate(k, state, rules)[1] for k in keys]
        tails = []
        for trial in range(FORK_TAILS):
            raw = raw_tail(context, trial, FORK_HORIZON + 8, "mcts-depth-audit-v1")
            base, build = [
                continue_scalar(context, move, raw, engine, rules, environment)
                for move in first
            ]
            tails.append(dict(raw=raw, base=base, build=build))
        attention = []
        if archived:
            rows = {
                (r["trial"], tuple(r["keys"])): r
                for r in archived["rows"]
                if r["seed"] == root["seed"]
                and r["lock"] == root["lock"]
                and r["requested_horizon"] == FORK_HORIZON
            }
            for trial in sorted({t for t, _ in rows}):
                options = [rows.get((trial, k)) for k in keys]
                if not all(options):
                    continue
                a, b = options
                if any(
                    r["locks"] != FORK_HORIZON or r["died"] or r["breaks"]
                    for r in options
                ):
                    raise ValueError(
                        "Archived matched continuations include adverse outcomes"
                    )
                raw_gain = (
                    b["attack"] + payable(b["bank"]) - a["attack"] - payable(a["bank"])
                )
                attention.append(
                    dict(
                        trial=trial,
                        credit_gain=raw_gain,
                        stock_adjusted_gain=raw_gain
                        + 0.3 * (b["occupied"] - a["occupied"]),
                    )
                )
        records.append(
            dict(
                seed=root["seed"],
                lock=root["lock"],
                keys=keys,
                scalar=tails,
                attention=attention,
            )
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "prior", "library", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--archived-forks", type=Path)
    args = parser.parse_args()
    source, priors = map(read, (args.source, args.prior))
    if (
        priors["source_sha256"] != digest(args.source)
        or priors["checkpoint_sha256"] != source["checkpoint_sha256"]
        or source.get("pressure")
        or source["leaves"] != 16
        or not source["total_attack_credit"]
    ):
        raise ValueError("Expected the frozen zero-garbage root logits and source")
    rules = shapes_and_kicks()
    fn = probe(args.library)
    cases = []
    deferred_cases = []
    for game in source["episodes"]:
        roots = {r["lock"]: r for r in priors["rows"] if r["seed"] == game["seed"]}
        for state in public_roots(game, rules):
            i = state[0]
            if i + 1 not in roots:
                continue
            event = game["trajectory"][i]
            if event["decision_reason"] != "anytime_mcts":
                raise ValueError("The matched source lock was not an ordinary fallback")
            sims = game["completed_simulations_by_decision"][i]
            audit = gauge(fn, state, roots[i + 1], sims, rules)
            audit["archived_keys"] = lock_keys(event["keys"])
            audit["archived_effect"] = event["effect"]
            cases.append(audit)
            keys = deferred(audit)
            if keys:
                deferred_cases.append((audit, state, keys))
        print(game["seed"], len(cases), flush=True)
    if len(cases) != len(priors["rows"]):
        raise ValueError("The probe missed an archived prior root")
    summary = {
        group: compare(cases, group) for group in ("all", "saturated", "nonsaturated")
    }
    archives = read(args.archived_forks) if args.archived_forks else None
    if archives and archives["source_sha256"] != digest(args.source):
        raise ValueError("Archived continuation roots differ from the depth probe")
    fingerprints = {k: digest(getattr(args, k)) for k in ("source", "prior", "library")}
    if args.archived_forks:
        fingerprints["archived_forks"] = digest(args.archived_forks)
    result = dict(
        hashes=fingerprints,
        column_order=audit_columns(),
        summary=summary,
        cases=cases,
        forks=holdout(deferred_cases, archives, rules),
    )
    with args.out.open("x") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
