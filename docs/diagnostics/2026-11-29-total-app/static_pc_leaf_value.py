"""Credit statically tileable low boards in a public MCTS leaf evaluation."""

import numpy as np
from public_static_pc_native import StaticPCBatch, MAX_LOCKS

_BIT = 1 << np.arange(10, dtype=np.uint16)


class StaticPCValue:
    def __init__(self, library, bonus):
        self.probe = StaticPCBatch(library)
        self.bonus = bonus

    def wrap(self, evaluate):
        def adjusted(boards, pieces, counters, moves, masks):
            logits, values, risks = evaluate(boards, pieces, counters, moves, masks)
            active = (counters[:, 0] >= 4) & (counters[:, 2] == 0) & (pieces[:, 1] > 0)
            low = ~boards[:, :-6, :].any(axis=(1, 2, 3))
            idx = np.flatnonzero(active & low)
            if not len(idx):
                return logits, values, risks
            packed = np.zeros((len(idx), 40), np.uint16)
            packed[:, -6:] = boards[idx, -6:, :, 0].astype(np.uint16) @ _BIT
            # The previously visible supply includes at most five raw pieces here.
            shown = np.ascontiguousarray(
                pieces[idx][:, [0, 2, 3, 4, 5]], dtype=np.uint8
            )
            held = np.ascontiguousarray(pieces[idx, 1], dtype=np.uint8)
            known = np.full(len(idx), MAX_LOCKS, np.uint8)
            status, _ = self.probe.probe((packed, shown, known, held))
            if np.any(status == 1):
                values = values.copy()
                values[idx[status == 1]] += self.bonus
            return logits, values, risks

        return adjusted
