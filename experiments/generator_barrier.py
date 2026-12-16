"""Small Young-matrix checks for docs/qft/recoupling/generator-barrier.md.

The two-square calculation holds an arbitrary legal prefix fixed.  The
weighted swaps are also checked on a complete small skew sector.
No group Fourier transform or spectral oracle is needed to build them.
"""

import numpy as np

if __package__:
    from .square_recoupling import generators
    from .strip_exchange import _paths
else:
    from square_recoupling import generators
    from strip_exchange import _paths


def two_squares(s, height):
    """Endpoints whose difference is two incomparable s by s squares."""
    if s < 1 or height < s:
        raise ValueError("need height >= s >= 1")
    return (height,) * s + (s,) * (height - s), (height+s,) * s + (s,) * height


def ramp(length, width):
    if width < 1:
        raise ValueError("positive ramp width required")
    return np.minimum(np.arange(1, length + 1) / width, 1.0)


def star_blocks(base, end, scale):
    """Full stars in a fixed prefix, from conjugation and Markov propagation."""
    ops = generators(base, end)
    terminal = np.array([c[-1] for _, c in _paths(base, end)]) / scale
    stars = [np.diag(terminal)]
    predictions = [terminal]
    for op in reversed(ops):
        stars.append(op @ stars[-1] @ op)
        predictions.append((op**2) @ predictions[-1])
    return np.array(stars[::-1]), np.array(predictions[::-1])


def tail_class(base, end):
    """Independent sum of the tail JM elements by their two-term recurrence."""
    ops = generators(base, end)
    n = len(_paths(base, end))
    jm = np.zeros((n, n))
    result = np.zeros_like(jm)
    for op in ops:
        jm = op @ jm @ op + op
        result += jm
    return result


def transpositions(shape):
    """Matrices indexed by the two positions, both zero based."""
    ops = generators((), shape)
    matrices = {}
    for i, op in enumerate(ops):
        current = op
        matrices[i, i+1] = current
        for j in range(i+2, len(ops)+1):
            current = ops[j-1] @ current @ ops[j-1]
            matrices[i, j] = current
    return matrices


def commutator(a, b):
    return a @ b - b @ a


def layers(shape):
    """All boxes by increasing anti-diagonal, in zero-based coordinates."""
    groups = {}
    for r, width in enumerate(shape):
        for c in range(width):
            groups.setdefault(r+c, []).append((r, c))
    return [groups[h] for h in sorted(groups)]


def hard_cube(k):
    """Construct a square tableau and the freely swappable pairs."""
    if k < 1:
        raise ValueError("expected a positive integer")
    size = 64*k**3
    labels = {}
    pairs = []
    for layer in layers((size,) * size):
        for box in sorted(layer, key=lambda x: (x[0] % (8*k), x[0])):
            labels[box] = len(labels)
        if len(layer) >= size//2:
            for a, b in zip(layer, layer[1:]):
                if 2*k <= a[0] % (8*k) < 6*k and a[0] % 2 == 0:
                    pairs.append((a, b))
    return labels, tuple(pairs)


def separation(labels, pair, k):
    """Minimum gap involving one member and a box in the joint neighborhood."""
    first, second = pair
    p, q = labels[first], labels[second]
    gap = abs(p - q)
    for r, c in pair:
        for dr in range(-2*k, 2*k+1):
            width = 2*k - abs(dr)
            for dc in range(-width, width+1):
                cell = (r+dr, c+dc)
                if cell in labels and cell not in pair:
                    t = labels[cell]
                    gap = min(gap, abs(p-t), abs(q-t))
    return gap


def weight(labels, pair, k):
    return min(1.0, max(0.0, separation(labels, pair, k) / (k*k) - 1))


def weighted_swaps(base, end, pairs, k):
    """Construct the witness in a small skew sector, or a straight shape."""
    paths = _paths(base, end)
    positions = {rows: i for i, (rows, _) in enumerate(paths)}
    result = np.zeros((len(paths), len(paths)))
    for col, (rows, contents) in enumerate(paths):
        labels = {(r-1, r-1+c): i for i, (r, c) in enumerate(zip(rows, contents))}
        for a, b in pairs:
            u, v = labels[a], labels[b]
            moved = list(rows)
            moved[u], moved[v] = rows[v], rows[u]
            row = positions.get(tuple(moved))
            # Row words determine the columns only after testing that
            # neither moved label has crossed another in the same row.
            if row is None:
                continue
            moved_contents = list(contents)
            moved_contents[u], moved_contents[v] = contents[v], contents[u]
            if tuple(moved_contents) == paths[row][1]:
                result[row, col] += weight(labels, (a, b), k)
    return result


def elementary_diamonds(width):
    """Fill the extension of a square by consecutive two-row diamonds."""
    if width < 2 or width % 2:
        raise ValueError("positive even width required")
    labels = {(r, c): r*width+c for r in range(width) for c in range(width)}
    pairs = []
    for r in range(0, width, 2):
        labels[r, width] = len(labels)
        for c in range(width, 2*width-1):
            a, b = (r, c+1), (r+1, c)
            labels[a] = len(labels)
            labels[b] = len(labels)
            pairs.append((a, b))
        labels[r+1, 2*width-1] = len(labels)
    return labels, tuple(pairs)


def is_standard(labels):
    return (set(labels.values()) == set(range(len(labels))) and
            all(labels.get((r-1, c), -1) < t and labels.get((r, c-1), -1) < t
                for (r, c), t in labels.items()))
