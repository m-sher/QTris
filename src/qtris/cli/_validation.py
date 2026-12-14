import argparse
from collections.abc import Callable
from math import isfinite

FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def integer(minimum: int, maximum: int | None = None) -> Callable[[str], int]:
    def parse(value: str) -> int:
        result = int(value)
        if result < minimum or (maximum is not None and result > maximum):
            bounds = (
                f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
            )
            raise argparse.ArgumentTypeError(f"expected an integer {bounds}")
        return result

    return parse


def number(
    minimum: float,
    maximum: float | None = None,
    *,
    inclusive: bool = True,
    upper_inclusive: bool = True,
) -> Callable[[str], float]:
    def parse(value: str) -> float:
        result = float(value)
        lower_ok = result >= minimum if inclusive else result > minimum
        upper_ok = maximum is None or (
            result <= maximum if upper_inclusive else result < maximum
        )
        if not isfinite(result) or not lower_ok or not upper_ok:
            lower = ">=" if inclusive else ">"
            bounds = f"{lower} {minimum:g}"
            if maximum is not None:
                upper = "<=" if upper_inclusive else "<"
                bounds += f" and {upper} {maximum:g}"
            raise argparse.ArgumentTypeError(f"expected a finite number {bounds}")
        return result

    return parse


positive_int = integer(1)
nonnegative_int = integer(0)
leaves_per_round = integer(1, 16)
probability = number(0, 1)
positive_number = number(0, inclusive=False)
nonnegative_number = number(0)
