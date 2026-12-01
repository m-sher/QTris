# A public fourth placement after the book loses its target

In the first eligible occurrence per seed, the controller had placed three
pieces from a mature empty board and the original graph gave zero chance of
returning empty at twelve credits. The active and next five pieces are
visible; after this placement the final piece of the ten-lock interval
becomes visible. Each independent run chose the first placement before
reading that reveal.

Enumerate every distinct surviving, bank-preserving legal first placement,
including swaps. Group physically identical results by board, held piece
and scored effect. For each result and each possible last reveal, run the
production six-lock repair search against the target still needed.
The first-placement choice maximizes the number of reveals with a certified
route; equal candidates retain the factual first action when possible,
then favor fewer keys. In a real controller the ordinary move would need
to be available at decision time to apply that tie-break. A separate
bounded policy tests ordering and abstention. Each bag possibility has
equal conditional probability. Probabilities below weight roots equally.

| First eligible root per confirmation seed | Selected | Credit-fit |
| --- | ---: | ---: |
| Roots | 16 | 16 |
| Distinct first placements | 801 | 779 |
| Placement × reveal pairs | 3,004 | 2,887 |
| Roots with a twelve-credit route in some world | 6 | 5 |
| Roots with a strict improvement over the factual placement | 4 | 3 |
| Factual first move, mean qualifying chance | 8.33% | 8.33% |
| Best public first move, mean qualifying chance | 19.48% | 12.71% |

The 50 ms per-branch pass left 42 unresolved branches. All 5,891 resolved
on a second pass with a 600 ms per-branch allowance. This is offline work
and measures only the six-lock search's move universe. The receipt stores
every candidate's keys, branch result and qualifying continuation. QTris
replayed qualified routes on the factual reveal from the original reset.
On the actual reveal the optimized choices reached twelve credits at four
selected roots and one credit-fit root. Keeping the factual first placement
and choosing the six-lock follow-up exactly reached one in each arm.
A future where the chosen move lacks a qualifying route requires a
fallback whose later gameplay is outside these statistics.
[Initial receipt](departure_seven_worlds01.json) · [Resolved receipt](departure_seven_worlds02.json)

The conditions use the observable board after placement three, before
observing the final reveal. First eligible roots in paired agents can describe the same
physical state on a shared seed. Each arm is reported separately.
