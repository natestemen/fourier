"""Fixed-point reference for the compressed logarithmic multipole tree.

See docs/qft/compiler/compressed-masses.md. This models the arithmetic.
The reversible network cost is analytical. No area promise is used.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import factorial


@dataclass(frozen=True, order=True)
class Box:
    level: int  # width 2**level
    index: int

    @property
    def center2(self):
        return ((2 * self.index + 1) << self.level) - 1


@dataclass
class Tree:
    children: dict[Box, list[Box]]
    pairs: list[tuple[Box, Box]]  # unordered, left first


def geometry(sites, d):
    """Keep only leaves, splits, the root and interaction endpoints."""
    sites = tuple(sites)
    if d < 1 or len(set(sites)) != len(sites) or any(
        not 0 <= t < 1 << d for t in sites
    ):
        raise ValueError("expected distinct unsigned d-bit sites")
    if not sites:
        return Tree({}, [])
    retained = {Box(d, 0)} | {Box(0, t) for t in sites}
    occupied = set(sites)
    pairs = []
    for level in range(d):
        for i in sorted(occupied):
            if i % 2 == 0 and i + 1 in occupied:
                retained.add(Box(level + 1, i // 2))
            for j in (i + 2, i + 3):
                if j in occupied and j // 2 == i // 2 + 1:
                    pair = Box(level, i), Box(level, j)
                    pairs.append(pair)
                    retained.update(pair)
        occupied = {i // 2 for i in occupied}
    children = {node: [] for node in sorted(retained)}
    for node in children:
        for distance in range(1, d - node.level + 1):
            parent = Box(node.level + distance, node.index >> distance)
            if parent in children:
                children[parent].append(node)
                break
    return Tree(children, pairs)


def _convolve(left, right):
    """Signed Kronecker substitution with balanced output digits."""
    bound = min(len(left), len(right)) * max(map(abs, left)) * max(map(abs, right))
    stride = bound.bit_length() + 1
    base = 1 << stride

    def pack(seq):
        return sum(x << (i * stride) for i, x in enumerate(seq))

    product = pack(left) * pack(right)
    result = []
    for _ in range(len(left) + len(right) - 1):
        digit = product & (base - 1)
        if digit >= base // 2:
            digit -= base
        result.append(digit)
        product = (product - digit) >> stride
    return result


@lru_cache(maxsize=16)
def _factorials(p):
    return tuple(factorial(i) for i in range(p + 1))


@lru_cache(maxsize=32)
def _log_constant(j, frac):
    """Natural logarithm for j=2 or 3 via the atanh series."""
    r = frac + (frac + 1).bit_length() + 5
    value = sum(
        ((2 << r) * (j - 1) ** i) // (i * (j + 1) ** i)
        for i in range(1, 2 * r, 2)
    )
    return value >> (r - frac)


def _translate(vector, parent, child, frac, *, down):
    """Binomial translation up on moments, down on local coefficients."""
    p = len(vector) - 1
    f = _factorials(p)
    delta = child.center2 - parent.center2
    scale = 1 << frac
    power = scale
    offsets, ratios = [], []
    for i in range(p + 1):
        offsets.append(power * (f[p] // f[i]))
        ratios.append(scale >> (i * (parent.level - child.level)))
        power = (power * delta) >> parent.level

    if down:
        a = [v * f[i] for i, v in enumerate(vector)]
        product = _convolve(a[::-1], offsets)
        return [
            (product[p - i] * ratios[i]) // (f[i] * f[p] * scale**2)
            for i in range(p + 1)
        ]
    a = [v * ratios[i] * (f[p] // f[i]) for i, v in enumerate(vector)]
    product = _convolve(a, offsets)
    return [(product[i] * f[i]) // (f[p] * scale) ** 2 for i in range(p + 1)]


def _interact(moment, level, offset, frac):
    """Translate to a local polynomial, truncating by total degree."""
    p = len(moment) - 1
    f = _factorials(p)
    c = 2 * offset
    common = f[p] * 12**p
    a = [m * (common // (f[i] * c**i)) for i, m in enumerate(moment)]
    product = _convolve(a[::-1], [0, *f[:-1]])
    coeff = [
        ((-1) ** (i + 1) * product[p + i]) // (common * f[i] * c**i)
        for i in range(p + 1)
    ]
    log_gap = _log_constant(abs(offset), frac) + level * _log_constant(2, frac)
    coeff[0] += (moment[0] * log_gap) >> frac
    return coeff


def _add(target, contribution):
    for i, value in enumerate(contribution):
        target[i] += value


def _exp(z, p, frac):
    """Exponentiate a fixed-point log of magnitude at most p."""
    scale = 1 << frac
    shift = p.bit_length() + 1
    term = scale
    for i in range(p, 0, -1):
        term = scale + (term * z) // (i * (scale << shift))
    for _ in range(shift):
        term = (term * term) >> frac
    return term


def residues(x, y, d, bits, *, capacity=None):
    """Squared weights on X and Y as integers in units 2**-(bits+2*d+2).

    Inputs are strictly interlacing, translated to [0, 2**d). The star,
    when present, is implicit. The public order bound may exceed len(x).
    """
    x, y = tuple(x), tuple(y)
    k = len(x) if capacity is None else capacity
    if d < 1 or bits < 1 or k < len(x) or len(x) - len(y) not in (0, 1):
        raise ValueError("invalid precision, order or capacity")
    if not x:
        return [], []
    sites = sorted(x + y)
    star = len(x) != len(y)
    if tuple(sites[int(not star)::2]) != x or tuple(sites[int(star)::2]) != y:
        raise ValueError("expected sorted interlacing X and Y")
    tree = geometry(sites, d)
    p = bits + 2 * d + (2 * k).bit_length() + 12
    frac = 8 * p
    scale = 1 << frac
    charges = dict.fromkeys(x, -1) | dict.fromkeys(y, 1)
    up, local = {}, {}
    for node, children in tree.children.items():
        moment = [0] * (p + 1)
        if node.level == 0:
            moment[0] = scale * charges[node.index]
        for child in children:
            _add(moment, _translate(up[child], node, child, frac, down=False))
        up[node] = moment
        local[node] = [0] * (p + 1)
    for a, b in tree.pairs:
        for source, target in ((a, b), (b, a)):
            _add(local[target], _interact(
                up[source], source.level, target.index - source.index, frac
            ))
    for node, children in reversed(tree.children.items()):
        for child in children:
            _add(local[child], _translate(local[node], node, child, frac, down=True))

    def mass(t):
        z = -charges[t] * local[Box(0, t)][0]
        return _exp(z, p, frac) >> (frac - bits - 2 * d - 2)

    return [mass(t) for t in x], [mass(t) for t in y]
