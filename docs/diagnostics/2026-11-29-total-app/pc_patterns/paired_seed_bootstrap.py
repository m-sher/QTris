"""Compute the discrete exact paired seed-bootstrap interval for total APP."""

from bisect import bisect_left
from collections import Counter
from itertools import accumulate


def bootstrap(deltas, locks):
    if any(delta is None for delta in deltas):
        return None
    hist = Counter({0: 1})
    weights = Counter(deltas)
    for _ in deltas:
        counts = Counter()
        for subtotal, n in hist.items():
            for credit, m in weights.items():
                counts[subtotal + credit] += n * m
        hist = counts
    ordered = sorted(hist)
    cumulative = list(accumulate(hist[score] for score in ordered))
    total = cumulative[-1]
    return [
        ordered[bisect_left(cumulative, (numerator * total + 39) // 40)] / locks
        for numerator in (1, 39)
    ]
