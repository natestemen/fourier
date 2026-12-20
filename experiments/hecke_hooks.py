"""Numerical local rules for the real-parameter Hecke hook recursion.

The recursion itself lives in hook_recursion.py. Work with logarithms of
gaps so that close warped contents need not be subtracted in floating point.
"""

from math import copysign, exp, expm1, fsum, log

import numpy as np


def log_bracket(d, t):
    """Log of |sinh(d*t)/sinh(t)| for a nonzero integer d."""
    d, t = abs(d), abs(t)
    if not t:
        return log(d)
    return (d-1)*t + log(-expm1(-2*d*t)) - log(-expm1(-2*t))


def interlacing(rows, cols, t):
    """Star first, before the signed-strip phase convention is applied."""
    def gap(i, j):
        return -t*(int(i)+int(j)) + log_bracket(int(i)-int(j), t)

    log_alpha = [.5*(fsum(gap(i, j) for j in cols)
                     - fsum(gap(i, j) for j in rows if i != j)) for i in rows]
    log_beta = [.5*(fsum(gap(i, j) for i in rows)
                    - fsum(gap(i, j) for i in cols if i != j)) for j in cols]
    matrix = np.zeros((len(rows), len(rows)))
    for r, i in enumerate(rows):
        matrix[r, 0] = exp(log_alpha[r])
        for c, j in enumerate(cols):
            matrix[r, c+1] = copysign(exp(log_alpha[r]+log_beta[c]-gap(i, j)), i-j)
    return matrix


def skew_weight(contents, sign, t):
    """Recursively delete the final box using the signed q-strip law."""
    phase = 1
    logs = []
    for k, q in enumerate(contents, 1):
        logs.append(-log_bracket(k, t))
        for d in contents[:k-1]:
            if d > q:
                phase *= sign
            logs.append(log_bracket(q-d+sign, t)-log_bracket(q-d, t))
    return phase*exp(.5*fsum(logs))
