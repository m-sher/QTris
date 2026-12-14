"""Check scalar Sold surplus cases against the actual QTris scorer."""

from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import numpy as np


def load_scorer():
    package = ModuleType("qtris_scorer_audit")
    package.__path__ = [
        str(Path(__file__).resolve().parents[3] / "tetrisenv" / "TetrisEnv")
    ]
    sys.modules[package.__name__] = package
    return tuple(
        import_module(f"{package.__name__}.{name}")
        for name in ("Pieces", "RotationSystem", "Scorer")
    )


def main():
    pieces, rotation, scoring = load_scorer()
    system = rotation.RotationSystem()
    boards = {
        "build": ("I", 0, (38, 3), (0,), 0, (0, 0)),
        "PC1": ("I", 0, (38, 3), (903,), 0, (0, 0)),
        "quad": ("I", 1, (36, 3), (512, 991, 991, 991, 991), 0, (0, 0)),
        "single": ("I", 1, (36, 3), (991,), 0, (0, 0)),
        "all-mini S1": ("S", 0, (38, 2), (995, 999, 995), 1, (0, 0)),
        "mini T1": ("T", 3, (34, 1), (4, 0, 10, 1017, 8, 4, 0, 0), 1, (0, 0)),
        "full T1": ("T", 3, (34, 1), (4, 0, 10, 1017, 8, 4, 0, 0), 1, (-2, -1)),
    }
    # Last columns are the hand-calculated QTris margin and warm Sold term.
    cases = (
        ("build", 4, 2, 0, 0, 4, -1, 0, 0),
        ("PC1", -1, -1, 1, 5, 0, 0, 3, 4),
        ("PC1", 0, 0, 1, 6, 1, 1, 4, 5),
        ("PC1", 3, 1, 1, 7, 4, 2, 9, 6),
        ("PC1", 4, 2, 1, 9, 5, 3, 8, 8),
        ("quad", 4, 2, 4, 7, 5, 3, 0, 0),
        ("full T1", 4, 2, 1, 4, 5, 3, 3, 3),
        ("mini T1", -1, 2, 1, 1, 0, 3, -1, 0),
        ("all-mini S1", -1, 6, 1, 2, 0, 7, 0, 1),
        ("single", 4, 2, 1, 5, -1, 3, -1, -6),
    )
    print("clear,bank_before,combo_before,generated,bank_after,exact_margin,warm_term")
    for name, bank, combo, rows, attack, bank_after, combo_after, margin, warm in cases:
        kind, orient, loc, masks, rotate, kick = boards[name]
        kind = pieces.PieceType[kind]
        loc = np.array(loc, dtype=np.int32)
        shape = system.orientations[kind][orient]
        piece = pieces.Piece(kind, loc, orient, shape)
        piece.delta_r = rotate
        piece.delta_loc = np.array(kick, dtype=np.int32)
        board = np.zeros((40, 10), dtype=np.int8)
        board[-len(masks) :] = (np.array(masks)[:, None] >> np.arange(10)) & 1
        cells = tuple((shape + loc).T)
        assert not np.any(board[cells])
        marked = board.copy()
        marked[cells] = 1
        complete = marked.all(axis=1)
        assert complete.sum() == rows
        after = np.pad(marked[~complete], ((rows, 0), (0, 0)))
        scorer = scoring.Scorer()
        scorer._b2b, scorer._combo = bank, combo
        generated, _ = scorer.judge(piece, board, after, rows)
        assert (generated, scorer._b2b, scorer._combo) == (
            attack,
            bank_after,
            combo_after,
        )
        delta = (bank_after if bank_after >= 4 else 0) - (bank if bank >= 4 else 0)
        assert generated + delta - 2 * rows == margin
        print(f"{name},{bank},{combo},{int(generated)},{bank_after},{margin},{warm}")


if __name__ == "__main__":
    main()
