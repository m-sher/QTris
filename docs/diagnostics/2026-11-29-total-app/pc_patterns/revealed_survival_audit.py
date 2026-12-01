"""Check survival across all next public reveals at the observed failure roots."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from chosen_survival_audit import PathQuery
from combo_refill_play import ALL, fixture, load_rollout, native_step, replay
from retro_book import revealed
from visible_survival_audit import core, height, root, shapes_and_kicks


def offers(mask):
    return [piece for piece in range(1, 8) if (mask or ALL) & (1 << (piece - 1))]


def masks(events):
    mask = 0
    hand = 0
    for index, event in enumerate(events):
        current, hold, *visible = event["pieces_before"]
        added = (
            [current, *visible]
            if not index
            else visible[-(1 + int(hold and not hand)) :]
        )
        mask = revealed(mask, added)
        hand = hold
        yield mask


def candidates(engine, board, pieces, bank, combo):
    batch = engine.enumerate([board], [pieces], [bank], [combo])
    seen = set()
    for slot in range(batch.offsets[0], batch.offsets[1]):
        after = native_step(batch, slot)
        signature = tuple(after["board"]), after["hold"], tuple(after["effect"])
        if after["effect"][-1] or signature in seen:
            continue
        seen.add(signature)
        yield after


def suffix(query, move, raw, max_holes, ms, cap):
    return query.run(
        move["board"], raw, move["hold"], *move["effect"][:2], max_holes, 0, ms, cap
    )


def checked_branch(
    environment, rules, game_seed, state, mask, reveals, prefix, outcome
):
    assert outcome["status"] == 0
    board, shown, hold, bank, combo = state
    boards, effects, keys, holds = outcome["route"]
    route = [
        *prefix,
        *(
            dict(board=b, effect=e, keys=k, hold=h)
            for b, e, k, h in zip(boards, effects, keys, holds, strict=True)
        ),
    ]
    raw = [*shown, *reveals]
    mask = revealed(mask, reveals)
    while len(raw) < len(route) + 6:
        draw = offers(mask)[0]
        mask = revealed(mask, [draw])
        raw.append(draw)
    assert replay(
        environment,
        game_seed,
        fixture(raw, hold, bank, combo),
        raw,
        route,
        board,
        rules,
        preserve=False,
    ) == len(route)
    return dict(
        reveals=reveals,
        keys=[step["keys"] for step in route],
        effects=[step["effect"] for step in route],
        heights=[height(step["board"]) for step in route],
        nodes=outcome["nodes"],
    )


def trim(result):
    return {k: v for k, v in result.items() if k != "route"}


def adaptive_eight(query, engine, state, first, mask, ms, cap):
    """Pick the second placement after reveal seven and before reveal eight."""
    _, shown, _, _, _ = state
    for seventh in offers(mask):
        after_mask = revealed(mask, [seventh])
        pieces = shown[1], first["hold"], *shown[2:], seventh
        best = None
        unknown = False
        for second in candidates(engine, first["board"], pieces, *first["effect"][:2]):
            tails = [
                (
                    eighth,
                    suffix(query, second, (*shown[2:], seventh, eighth), 50, ms, cap),
                )
                for eighth in offers(after_mask)
            ]
            if all(result["status"] == 0 for _, result in tails):
                best = second, tails
                break
            if all(result["status"] != 1 for _, result in tails):
                unknown = True
        yield seventh, best, unknown


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--first-lock", type=int, default=140)
    p.add_argument("--last-lock", type=int, default=146)
    p.add_argument("--ms", type=float, default=160)
    p.add_argument("--nodes", type=int, default=250_000)
    args = p.parse_args()
    source = args.trace.read_bytes()
    (game,) = [g for g in json.loads(source)["puct_15"] if g["own_death"]]
    trace = game["trajectory"]
    engine, query = load_rollout(), PathQuery(args.library)
    environment, rules = core(), shapes_and_kicks()
    rows = []
    for i, mask in enumerate(masks(trace)):
        if not args.first_lock <= i + 1 <= args.last_lock:
            continue
        start = perf_counter()
        state = root(game, i)
        board, shown, held, bank, combo = state
        event = trace[i]
        assert (
            held
            and not event["effect"][-1]
            and event["pieces_after"][-1] in offers(mask)
        )
        factual = dict(
            board=event["board"], hold=event["pieces_after"][1], effect=event["effect"]
        )
        checked = []
        for seventh in offers(mask):
            raw = (*shown[1:], seventh)
            rem = revealed(mask, [seventh])
            checked.append(
                dict(
                    seventh=seventh,
                    h7=trim(suffix(query, factual, raw, 400, args.ms, args.nodes)),
                    h8=[
                        dict(
                            eighth=eighth,
                            **trim(
                                suffix(
                                    query,
                                    factual,
                                    (*raw, eighth),
                                    400,
                                    args.ms,
                                    args.nodes,
                                )
                            ),
                        )
                        for eighth in offers(rem)
                    ],
                )
            )
        row = dict(
            lock=i + 1,
            mask=mask,
            actual_reveal=event["pieces_after"][-1],
            factual=checked,
        )
        if any(w["h7"]["status"] == 1 for w in checked):
            alternatives = []
            for first in candidates(engine, board, event["pieces_before"], bank, combo):
                if first["effect"][0] < bank:
                    continue
                outcome = []
                for seventh in offers(mask):
                    result = suffix(
                        query, first, (*shown[1:], seventh), 50, args.ms, args.nodes
                    )
                    outcome.append((seventh, result))
                    if result["status"] != 0:
                        break
                case = dict(
                    first_keys=first["keys"],
                    checked=[dict(seventh=k, **trim(s)) for k, s in outcome],
                )
                if len(outcome) == len(offers(mask)) and all(
                    s["status"] == 0 for _, s in outcome
                ):
                    case["h7_branches"] = [
                        checked_branch(
                            environment,
                            rules,
                            game["seed"],
                            state,
                            mask,
                            (k,),
                            [first],
                            s,
                        )
                        for k, s in outcome
                    ]
                    case["adaptive_h8"] = []
                    for seventh, rec, unknown in adaptive_eight(
                        query, engine, state, first, mask, args.ms, args.nodes
                    ):
                        adaptive = dict(
                            seventh=seventh, status=0 if rec else 3 if unknown else 1
                        )
                        if rec:
                            second, tails = rec
                            adaptive["branches"] = [
                                checked_branch(
                                    environment,
                                    rules,
                                    game["seed"],
                                    state,
                                    mask,
                                    (seventh, k),
                                    [first, second],
                                    s,
                                )
                                for k, s in tails
                            ]
                        case["adaptive_h8"].append(adaptive)
                alternatives.append(case)
            row["preserving_first_actions"] = alternatives
        row["ms"] = 1000 * (perf_counter() - start)
        print(
            i + 1,
            [(w["seventh"], w["h7"]["status"]) for w in checked],
            len(row.get("preserving_first_actions", [])),
            flush=True,
        )
        rows.append(row)
    with args.out.open("x") as out:
        json.dump(
            dict(
                source_sha256=sha256(source).hexdigest(),
                library_sha256=sha256(args.library.read_bytes()).hexdigest(),
                nodes=args.nodes,
                query_ms=args.ms,
                roots=rows,
            ),
            out,
            separators=(",", ":"),
        )
        out.write("\n")


if __name__ == "__main__":
    main()
