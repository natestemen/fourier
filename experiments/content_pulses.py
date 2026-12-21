"""Exact timing records and small spectral checks for the tableau reset.

The timed events specify a Hamiltonian model. They do not simulate that
Hamiltonian by elementary gates.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, log2, pi

import numpy as np

from .tableau_reset import chunks, pair_sum


def duration(length):
    """Normalized duration, rounded up on the dyadic grid."""
    return Fraction(1, 1 << (length.bit_length()-1))


@dataclass(frozen=True)
class Pulse:
    i: int
    j: int
    start: Fraction
    stop: Fraction
    prefix: int
    left: int
    middle: int
    right: int
    last: int

    def cuts(self):
        """The common earlier set, followed by the two possible new chunks."""
        old = tuple(range(self.prefix))+tuple(range(self.middle, self.right))
        return old, tuple(range(self.prefix, self.left)), tuple(range(self.right, self.last))


def timed_rectangle(start, a, b, split):
    if not a or not b:
        return ()
    c = max(j for i, j in a)
    left = chunks(a, lambda z: z[0]-split+c-z[1])
    right = chunks(b, lambda z: split-z[0]+z[1]-c)
    mid = start+len(a)
    out = []
    clock = Fraction(0)
    end = mid
    for i, x in enumerate(reversed(left)):
        begin = mid
        now = clock
        for j, y in enumerate(right):
            dt = min(duration(len(x)), duration(len(y)))
            out.append(Pulse(i, j, now, now+dt, end-len(x), end,
                             mid, begin, begin+len(y)))
            now += duration(len(y))
            begin += len(y)
        end -= len(x)
        clock += duration(len(x))
    return tuple(sorted(out, key=lambda s: s.start))


def phase_parameters(n, gap):
    """M is the phase denominator and L is the length of the time register."""
    m = 1 << (4*n*n).bit_length()
    length = 1 << max(0, ceil(log2(8*m/gap)))
    return m, min(length, m)


def return_amplitude(n, gap, error):
    m, length = phase_parameters(n, gap)
    if not error % m:
        return 1.
    w = 2j*pi*error/m
    return np.expm1(w*length)/(length*np.expm1(w))


def readout_blocks(ops):
    """Fourier readout via simultaneous integer phases, compressed to nonzero rows."""
    n = len(ops)+1
    size = 1 << (2*n).bit_length()
    dimension = len(ops[0])
    blocks = {(): np.eye(dimension)}
    for k in range(1, n):
        j = pair_sum(ops, tuple(range(k+1)))-pair_sum(ops, tuple(range(k)))
        d, v = np.linalg.eigh(j)
        waves = np.exp(2j*pi*np.outer(np.arange(size), d)/size)
        fourier = np.fft.fft(waves, axis=0)/size
        nxt = {}
        for freq, values in enumerate(fourier):
            if np.linalg.norm(values) < 1e-8:
                continue
            projector = (v*values) @ v.T
            c = freq if freq < size//2 else freq-size
            for prefix, block in blocks.items():
                effect = projector @ block
                if np.linalg.norm(effect) > 1e-8:
                    nxt[prefix+(c,)] = effect
        blocks = nxt
    return {(0,)+key: x for key, x in blocks.items()}


def hadamard_majority(p, q, repetitions):
    """Simulate the clean block of the walk and its coherent majority sign."""
    n = len(p)
    eye = np.eye(n)
    zero = np.zeros_like(eye)
    w = np.block([[zero, 2*q-eye], [2*p-eye, zero]])
    mean = (w+w.T)/2
    prob0 = (np.eye(2*n)+mean)/2
    prob1 = np.eye(2*n)-prob0
    # Accumulate the Bernstein polynomial by the convex recursion. Direct
    # binomial factors magnify roundoff on opposite spectral subspaces.
    values = [(1 if 2*k > repetitions else -1)*np.eye(2*n) for k in range(repetitions+1)]
    while len(values) > 1:
        values = [prob1 @ a + prob0 @ b for a, b in zip(values, values[1:])]
    block = values[0]
    plus = np.vstack([eye, eye])/np.sqrt(2)
    return plus.T @ block @ plus


def word_extractor(content):
    """Return carrier x physical word x input, using no Clebsch--Gordan basis."""
    from .tableau_reset import physical_reset, words_and_generators
    from .streaming_induction import tableaux

    _, ops = words_and_generators(content)
    sectors = {}
    for key, projection in readout_blocks(ops).items():
        # Content occurrence rank supplies the cell in northwest order.
        seen = {}
        labels = []
        for c in key:
            seen[c] = seen.get(c, 0)+1
            labels.append(seen[c]+max(0, -c))
        t = tuple(labels)
        shape = tuple(t.count(i) for i in range(1, max(t)+1))
        sectors.setdefault(shape, {})[t] = physical_reset(t, ops) @ projection
    return {s: np.stack([pieces[t] for t in tableaux(s)]) for s, pieces in sectors.items()}
