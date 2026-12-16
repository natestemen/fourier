"""Check the conditional fused-rectangle recurrence with rational arithmetic.

This does not construct either of the hypothetical rectangle circuits.
Run with python -m experiments.fusion_budget.
"""

from fractions import Fraction as F
from typing import NamedTuple


class Powers(NamedTuple):
    area: F
    crossover: F
    ambient: F
    interval: F
    full: F


def powers(saving=F(1, 4), bands=15, excess=F(1, 25), conversion=F(1, 4)):
    """Return exponents for a local cost sqrt(n) * area**(1-saving)."""
    if not 0 < saving < F(1, 2) or bands < 1 or not 0 < excess < 1:
        raise ValueError("need a power saving, a positive band count and 1 < q < 2")
    a = (1 + F(1, bands)) * (1 - saving)
    if a >= 1:
        raise ValueError("the band overhead consumes the entire proposed saving")
    x = F(1, 2) / (2 - a)
    q = 1 + excess
    alpha = max(conversion, x * (2 - q))
    return Powers(a, x, alpha, q, alpha + q)


def child_bounds(k):
    """Normalized child budgets for 15 bands, M=2**(25*k), ambient factor 2."""
    if k < 1 or not isinstance(k, int):
        raise ValueError("need a positive integer k")
    ell = 15
    panel = 2 * (4 + 2 * ell * (3 * ell + 1))
    grid = 4 * (4 + 2 * ell * (ell + 1))
    c = max(panel, grid, 2)
    gamma = F(1, 50)
    # gamma is a lower bound for 1 - 2**(-1/25), and 2**alpha <= 2.
    if 2 * (1 - gamma)**25 < 1 or powers().ambient >= 1:
        raise ArithmeticError("invalid radical bounds")
    beta = gamma / 8
    d = F(1, 16 * c)
    small_p, small_f = F(1, 2**k), F(1, 2**(11*k))
    return {
        "panel": c * (small_p + small_f / d) / beta**2,
        "gather": 1 - gamma / 2 + beta,
        "action": 1 - gamma / 2 + 2 * beta,
        "whole": 2 * c * d,
        "small": c * (2 * d * small_p + small_f),
    }


def sufficient_split():
    for k in range(1, 100):
        r = child_bounds(k)
        if (r["panel"] <= F(1, 2) and max(r["gather"], r["action"]) < 1
                and max(r["whole"], r["small"]) <= F(1, 8)):
            return k, r
    raise ArithmeticError("no certified split in the search interval")


if __name__ == "__main__":
    k, ratios = sufficient_split()
    print("Hypothetical area saving 1/4, bands 15")
    print(powers())
    print(f"Sufficient M = 2^{25*k}")
    for name, bound in ratios.items():
        print(f"{name} <= {float(bound):.9g} (rounded for display)")
