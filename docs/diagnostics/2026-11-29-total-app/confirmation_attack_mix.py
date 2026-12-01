"""Account for the change in attack and bank across confirmed clean games."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "pc_patterns"))


def account(game, rules):
    from chain_audit import HEIGHT, payable, score
    from mcts_pc_options import lock_keys
    from public_pressure_verify import move_board

    board = [0] * HEIGHT
    bank = combo = -1
    totals = defaultdict(Counter)
    for e in game["trajectory"]:
        active, hold, preview, *_ = e["pieces_before"]
        after, lines, spin, _ = move_board(
            board, active, hold or preview, lock_keys(e["keys"]), rules
        )
        assert after == e["board"]
        pc = bool(lines and not any(after))
        (new_bank, new_combo, attack), base, difficult = score(
            lines, spin, pc, bank, combo
        )
        assert [new_bank, new_combo, lines, attack, 0] == e["effect"]
        if lines:
            kind = (
                "perfect clear"
                if pc
                else "full T-spin"
                if spin == 2
                else "quad"
                if lines == 4
                else "other spin"
                if spin
                else "ordinary"
            )
            totals[kind].update(
                clears=1,
                rows=lines,
                attack=attack,
                payable=payable(new_bank) - payable(bank),
                combo_bonus=attack - base - (0 if difficult else payable(bank)),
            )
        board, bank, combo = after, new_bank, new_combo
    assert not any(game[k] for k in ("own_death", "censored", "breaks", "misses"))
    assert sum(r["combo_bonus"] for r in totals.values()) == game["combo_uplift"]
    assert sum(r["attack"] for r in totals.values()) == game["realized_attack"]
    assert (
        sum(r["payable"] for r in totals.values())
        == game["cashable_terminal_surge_potential"]
    )
    return dict(
        seed=game["seed"], groups=totals, ending_cells=sum(x.bit_count() for x in board)
    )


def main():
    from chain_audit import shapes_and_kicks

    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    payload = args.source.read_bytes()
    data = json.loads(payload)
    rules = shapes_and_kicks()
    result = dict(source_sha256=sha256(payload).hexdigest())
    for arm in ("selected", "paired_fit"):
        assert [game["seed"] for game in data[arm]] == data["seeds"]
        assert all(
            len(game["trajectory"]) == game["locks"] == data["cap"]
            for game in data[arm]
        )
        games = [account(g, rules) for g in data[arm]]
        totals = defaultdict(Counter)
        for g in games:
            for kind, group in g["groups"].items():
                totals[kind].update(group)
        result[arm] = dict(
            groups=totals,
            games=games,
            ending_cells=sum(g["ending_cells"] for g in games),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
