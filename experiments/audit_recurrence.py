"""Exact six-band gate-recurrence certificate, conditional on the local costs.

Run with `python experiments/audit_recurrence.py`. Every reported fraction is
an upper bound on child costs divided by the corresponding induction budget
in docs/qft/routing/band-routing.md §5. This does not certify any of the local circuits.
"""

from fractions import Fraction
from math import ceil
from typing import NamedTuple


ELL = 6
# Each save and each restore invokes E, E†. Every reseed also invokes E, E†.
# An invocation costs at most one small P and one small F, including inverses.
SAVE_RESTORE = 4
RESEED = 2
WHOLE_ACTIONS = 2  # one final unsort per axis

# With w = floor(b/M) >= 2 we have b/w < 3M/2. For M >= 4, rounding
# each panel up separately gives <= 2M chunks total. Two grid axes have
# <= 4M chunks total. Charge even unchanged orientations, plus a final reset.
# A panel band can participate in at most ell collection stages, ell group
# exchanges and ell reversed collection stages. A grid band meets ell classes.
PANEL_C = 2 * (SAVE_RESTORE + RESEED * ELL * (3 * ELL + 1))
GRID_C = 4 * (SAVE_RESTORE + RESEED * ELL * (ELL + 1))
C = max(PANEL_C, GRID_C, WHOLE_ACTIONS)

GAMMA_LO = Fraction(109, 1000)
SQRT2_HI = Fraction(1415, 1000)
BETA_LO = GAMMA_LO / 8

# Choose M = r^6 to make both M^(1-q) = 1/r and M^(1-p) = 1/r^4 rational.
# For the panel it suffices that r >= 4 C / beta² and r^3 >= 1/delta.
# Round the first requirement up to a power of two and check the second.
MIN_ROOT = ceil(4 * C / BETA_LO**2)
ROOT = 1 << (MIN_ROOT - 1).bit_length()
if ROOT**3 < 8 * C * SQRT2_HI:
    raise ArithmeticError("the smaller-transform term needs a larger root")
M = ROOT**ELL


class Ratios(NamedTuple):
    panel: Fraction
    gather: Fraction
    action: Fraction
    full_whole: Fraction
    full_small: Fraction


def child_ratios(root=ROOT):
    """Bound (4)–(6) with c=2 and the common coefficient C, using rationals."""
    if not isinstance(root, int) or root < 2:
        raise ValueError("M must be a sixth power with integer root at least 2")
    # gamma = 1 - 2^(-1/6). Check the directed bounds by powering.
    if 2 * (1 - GAMMA_LO)**ELL < 1 or SQRT2_HI**2 < 2:
        raise ArithmeticError("incorrect direction of the radical bounds")
    t = Fraction(1, root)
    # Divide the panel recurrence by beta² delta, and use sqrt(b/n) <= 1.
    inverse_delta_hi = 8 * C * SQRT2_HI
    panel = C * (t + inverse_delta_hi * t**4) / BETA_LO**2
    # For either integer split, min(child)/b lies in [1/4, 1/2] for b>=4.
    # Convexity bounds x^q+(1-x)^q by the chord 1-2 gamma x on [0,1/2].
    # The gather adds <= beta, the action <= 2 beta, with beta = gamma/8.
    gather = 1 - 3 * GAMMA_LO / 8
    action = 1 - GAMMA_LO / 4
    # sqrt(2) delta = 1/(8 C). Enlarge the two whole actions to C as in (6).
    whole = Fraction(C, 8 * C)
    small = t / 8 + C * t**4
    return Ratios(panel, gather, action, whole, small)


def full_child_ratio(extra_factor, root=ROOT):
    """Exact normalized F(w) cost for M * extra_factor calls at n = M*w.

    A negative control for a per-pair call or a multiplier at every level.
    All levels use the same L. This term alone can exhaust the entire budget.
    """
    return Fraction(extra_factor, root**4)


def main():
    ratios = child_ratios()
    if not (ratios.panel <= Fraction(1, 2)
            and max(ratios.gather, ratios.action) < 1
            and ratios.full_whole <= Fraction(1, 8)
            and ratios.full_small <= Fraction(1, 8)):
        raise ArithmeticError("insufficient recurrence slack")
    print(f"ell={ELL}, C_panel={PANEL_C}, C_grid={GRID_C}, C={C}")
    print(f"r >= {MIN_ROOT}, use r={ROOT}, M=r^6=2^{M.bit_length()-1}")
    print(f"Whole actions: {WHOLE_ACTIONS} (bounded by {C})")
    for name, ratio in ratios._asdict().items():
        # Round only the display, toward +infinity.
        print(f"{name} <= {ceil(ratio * 10**10)}/10^10")
    print(f"M^2 full children alone would cost {full_child_ratio(M)} budgets")
    print(f"M log2(n) full children exceed one budget for log2(n) > {ROOT**4}")


if __name__ == "__main__":
    main()
