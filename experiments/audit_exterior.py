"""Check the two flagged preparations in the audited exterior implementation.

For small instances explicitly allocate the common row/column/term labels,
the rejected rotation branch and the two unmatched sectors. Dense storage,
QR and minors here are diagnostics. In the gate argument a particle stores
a logarithmic-size *index* and obtains tree angles by reversible lookups.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb, pi, prod, sin, sqrt

import numpy as np


def _minor_map(a, degree):
    if degree == 0:
        return np.ones((1, 1))
    return np.array([[np.linalg.det(a[np.ix_(u, v)])
                      for v in combinations(range(a.shape[1]), degree)]
                     for u in combinations(range(a.shape[0]), degree)])


def _weights(x, y):
    star = len(x) == len(y)+1
    if not x or len(x) not in (len(y), len(y)+1):
        raise ValueError("need nonempty square or star lists")
    order = (tuple(z for pair in zip(x, y) for z in pair)+(x[-1],) if star
             else tuple(z for pair in zip(y, x) for z in pair))
    if any(a >= b for a, b in zip(order, order[1:])):
        raise ValueError("cancel coincident nodes before preparing weights")
    alpha = np.array([sqrt(prod(i-j for j in y)/prod(i-j for j in x if j != i)) for i in x])
    beta = np.array([sqrt(-prod(j-i for i in x)/prod(j-i for i in y if j != i)) for j in y])
    if star:
        beta = np.append(beta, 1.)
    return alpha, beta


@dataclass
class Reflections:
    left: np.ndarray
    right: np.ndarray
    rounds: int
    nu: float
    target: np.ndarray
    scalar_max: float

    def scaled_block(self):
        return self.nu*(self.left.T @ self.right)

    def shared_index(self, degree):
        """Wrong circuit. Tie the term choices, then take the exterior action."""
        k = len(self.target)
        j = self.rounds//2
        return sum(_minor_map(j*l.T @ r, degree) for l, r in zip(
            self.left.reshape(j, -1, k), self.right.reshape(j, -1, k)))/j

    def amplify(self, *, reduce=True):
        # The sum of the two prepared ranges is invariant under both
        # reflections. QR only changes coordinates; the full failure
        # component of the prepared state is kept.
        left, right = self.left, self.right
        if reduce:
            q, _ = np.linalg.qr(np.column_stack((left, right)))
            left, right = q.T @ left, q.T @ right
        state = right.copy()
        for _ in range(self.rounds):
            state -= 2*left @ (left.T @ state)
            state = 2*right @ (right.T @ state)-state
        return left, state

    def errors(self, degree):
        """Operator norm on the entire clean-input sector, including leaks."""
        left, state = self.amplify()
        ideal = _minor_map(left @ self.target, degree)
        actual = _minor_map(state, degree)
        projector = _minor_map(left, degree)
        leak = actual-projector @ (projector.T @ actual)
        return np.linalg.norm(actual-ideal, 2), np.linalg.norm(leak, 2)


def preparations(x, y, order, *, bits=None, span=None):
    """W_L and W_R for a common *public* list, including empty terms.

    Optional bits rounds stored weights and signed success amplitudes,
    with each remaining two-outcome rotation normalized. It does not
    simulate gate-set synthesis. All coordinates are increasing, star last.
    """
    if order < 0:
        raise ValueError("negative expansion order")
    alpha, beta = _weights(x, y)
    k = len(x)
    star = k > len(y)
    target = np.empty((k, k))
    for i, u in enumerate(x):
        for j, v in enumerate(y):
            target[i, j] = alpha[i]*beta[j]/(u-v)
    if star:
        target[:, -1] = alpha
    def quantize(v):
        return v if bits is None else np.rint(v*2**bits)/2**bits
    alpha, beta = quantize(alpha), quantize(beta)
    if min(alpha.min(), beta.min()) <= 0:
        raise ValueError("precision lost a positive weight")
    radius = max(map(abs, x+y))
    if span is None:
        span = radius+1
    if span < radius or span < 1:
        raise ValueError("outside public coordinate cap")
    width = 1 << (2*span).bit_length()
    origin = -span
    # Fixed descriptors. Adjacent and separated width-one pairs are exact.
    terms = [(1, j, 0, 0) for j in (-3, -2, -1, 1, 2, 3)]
    for level in range(1, width.bit_length()-1):
        for j in (-3, -2, 2, 3):
            for d in range(order+1):
                terms.extend((1 << level, j, a, d-a) for a in range(d+1))
    terms.append(None)  # reserved star term, also on the square problem
    count = len(terms)
    rounds = 2*count
    nu = 1/sin(pi/(4*rounds+2))
    # Two k*k sectors for the good and bad rotation outcomes, plus
    # separate unmatched sectors retaining the input label.
    left = np.zeros((count, 2*k*k+2*k, k))
    right = np.zeros_like(left)
    largest = 0.
    coverage = np.zeros((k, k), dtype=int)
    for t, desc in enumerate(terms):
        groups = []
        if desc is None:
            if star:
                groups.append((range(k), (k-1,), None))
        else:
            width, j, a, b = desc
            bx = [(u-origin)//width for u in x]
            by = [(v-origin)//width for v in y]
            for key in sorted(set(bx)):
                if abs(key//2-(key-j)//2) > 1:
                    continue
                ix = [i for i, u in enumerate(bx) if u == key]
                iy = [i for i, v in enumerate(by) if v == key-j]
                if iy:
                    groups.append((ix, iy, key))
        for ix, iy, key in groups:
            norm_x = np.linalg.norm(alpha[list(ix)])
            norm_y = np.linalg.norm(beta[list(iy)])
            scale = norm_x*norm_y
            if key is not None:
                scale *= comb(a+b, a)*(-1)**a/((j*width)*(2*j)**(a+b))
            largest = max(largest, abs(scale))
            for i in ix:
                for m in iy:
                    amp = scale
                    if key is not None:
                        u = (2*(x[i]-origin-key*width)+1-width)/width
                        v = (2*(y[m]-origin-(key-j)*width)+1-width)/width
                        amp *= u**a*v**b
                    if key is None or a+b == 0:
                        coverage[i, m] += 1
                    amp = quantize(amp*count/nu)
                    if abs(amp) > 1:
                        raise ArithmeticError("noncontractive rotation")
                    label = k*i+m
                    left[t, label, i] = beta[m]/norm_y
                    right[t, label, m] = alpha[i]/norm_x*amp
                    right[t, label+k*k, m] = alpha[i]/norm_x*sqrt(1-amp*amp)
        for i in range(k):
            if not np.any(left[t, :, i]):
                left[t, 2*k*k+i, i] = 1
            if not np.any(right[t, :, i]):
                right[t, 2*k*k+k+i, i] = 1
    if not np.all(coverage == 1):
        raise AssertionError("missing or repeated interaction")
    return Reflections(left.reshape(-1, k)/sqrt(count), right.reshape(-1, k)/sqrt(count),
                       rounds, nu, target, largest)
