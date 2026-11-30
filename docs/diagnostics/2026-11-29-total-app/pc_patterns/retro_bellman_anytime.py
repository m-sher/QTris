"""Expose complete root-edge evidence from a bounded public Bellman query."""

import ctypes
from time import perf_counter

import numpy as np

from retro_cold import NativePublic
from retro_merge import check_public_queue


def effect(action):
    if action is not None:
        return action.board, action.held, action.consumed, action.lines, action.base
    return None


class NativeAnytime(NativePublic):
    """Release a partial choice only after evaluating every reveal for its edge."""

    def __init__(self, library, packed, cache_bits=19):
        super().__init__(library, packed, cache_bits)
        solve = library.public_bellman_anytime_solve
        arguments = list(library.public_bellman_solve.argtypes)
        arguments.insert(8, ctypes.c_int)
        solve.argtypes = arguments
        solve.restype = ctypes.c_int

    def _edge_hint(self, node, preview, hold, preferred):
        if preferred is None:
            return -1
        active = preview[0]
        offsets = self.packed.arrays[2]
        same_effect = -1
        for swap in range(2):
            if swap and active == hold:
                continue
            piece = (hold or preview[1]) if swap else active
            branch = 14 * node + 2 * (piece - 1) + swap
            for edge in range(offsets[branch], offsets[branch + 1]):
                action = self.packed.action(edge, active, hold)
                if effect(action) == effect(preferred):
                    if action.keys == preferred.keys:
                        return edge
                    same_effect = edge
        return same_effect

    def decide(
        self,
        states,
        preview,
        remainder,
        hold,
        bank,
        combo,
        target,
        *,
        deadline,
        nodes,
        fallback_rate=1.2,
        preferred=None,
    ):
        began = perf_counter()
        if began >= deadline:
            return None, dict(stopped="deadline", partial=False, milliseconds=0.0)
        if not self.handle:
            raise RuntimeError("Native planner is closed")
        check_public_queue(preview, remainder, hold)
        (node,) = states
        queue = sum(int(kind) << (3 * i) for i, kind in enumerate(preview))
        hint = self._edge_hint(node, preview, hold, preferred)
        output = np.zeros(16, dtype=np.int64)
        timeout = max(0, int((deadline - perf_counter()) * 1e9))
        status = self.library.public_bellman_anytime_solve(
            self.handle,
            node,
            queue,
            remainder,
            hold,
            bank,
            combo,
            max(0, target),
            hint,
            timeout,
            nodes,
            output,
        )
        end = perf_counter()
        if status not in (0, 1, 2):
            raise ValueError("Invalid anytime Bellman input or workspace")
        (
            edge,
            mass,
            targets,
            completed,
            credit,
            attempted_credit,
            attempted_locks,
            computed,
            hits,
            rejects,
            actions,
            visited,
            root_edges,
            evaluated,
            dominated,
            preferred_available,
        ) = map(int, output)
        report = dict(
            milliseconds=1000 * (end - began),
            stopped=(None, "deadline", "nodes")[status],
            returned_after_cutoff=end >= deadline,
            partial=status != 0 and edge >= 0,
            computed=computed,
            cache_hits=hits,
            inventory_rejects=rejects,
            actions=actions,
            visited=visited,
            root_edges=root_edges,
            evaluated_root_edges=evaluated,
            dominated_root_edges=dominated,
            preferred_available=bool(preferred_available),
        )
        if status and edge < 0:
            return None, report
        if not 0 <= targets <= completed <= mass or not mass:
            raise RuntimeError("Anytime Bellman returned invalid probability mass")
        if edge >= 0 and (not completed or not evaluated):
            raise RuntimeError("Anytime Bellman released an unevaluated edge")
        action = self.packed.action(edge, preview[0], hold)
        report.update(
            edge=edge,
            evidence_scope="chosen_edge_exact" if action else "root_exact",
            total_future_suffixes=mass,
            target_suffixes=targets,
            completed_suffixes=completed,
            attempted_credit=attempted_credit,
            attempted_locks=attempted_locks,
            target_probability=targets / mass,
            completion_probability=completed / mass,
            failure_probability=1 - completed / mass,
            conditional_credit=credit / completed if completed else None,
            successful_credit=credit,
            expected_attempt_locks=attempted_locks / mass,
            expected_prefix_advantage=(
                attempted_credit - fallback_rate * attempted_locks
            )
            / mass,
            keys=action.keys if action else None,
        )
        return action, report
