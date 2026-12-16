"""Small references for simultaneous differences of a radial vacuum response.

The dense trial simulator keeps the shift, successful estimation records
and all control bits. Only the proof uses efficient gate counts.
"""
from math import comb

import numpy as np

if __package__:
    from .blade_weak import decode_syndrome, modulus, recover_h, syndrome, templates, transport
    from .blade_correction import schedule
else:
    from blade_weak import decode_syndrome, modulus, recover_h, syndrome, templates, transport
    from blade_correction import schedule


def count(m, packet=(), x=0):
    """Full integer count after a public word of color swaps."""
    z = [i % 2 for i in range(len(m))]
    for i, (a, b) in enumerate(packet):
        if (x >> i) & 1:
            z[a], z[b] = z[b], z[a]
    return sum(z[i]*z[j] for i, j in enumerate(m) if i < j)


def dummy(r, s):
    assert r % 4 == 0 and 0 <= s <= r//4
    d = list(range(r))
    for i in range(s):
        a = 4*i+1
        d[a], d[a+1] = d[a+1], d[a]
    return tuple(d)


def law(n):
    k = n//2
    return np.array([comb(k, j)*comb(k-j, j)*2**(k-2*j) / comb(n, k)
                     for j in range(k//2+1)])


def settings(k):
    """Zero and the binary coordinates of the field labels and their cubes."""
    bits = (2*k).bit_length()
    poly = modulus(bits)
    words = [sum(((syndrome(i+1, poly) >> b) & 1) << i for i in range(k))
             for b in range(2*bits)]
    return poly, [0, *words]


def integer_readout(m, packet, t):
    b = count(m, packet, t)
    return np.array([abs(b-count(m, packet, t ^ (1 << i)))
                     for i in range(len(packet))])


def supports(m, packet, readout=integer_readout):
    poly, words = settings(len(packet))
    zero, *rows = [readout(m, packet, t) for t in words]
    code = sum((row ^ zero) << bit for bit, row in enumerate(rows))
    return [set(decode_syndrome(int(value), poly)) for value in code]


def decode(h, readout=integer_readout):
    n = len(h)
    out = []
    for template in templates(n):
        m = transport(template, h)
        votes = np.zeros((n, n), dtype=int)
        for packet in schedule(n):
            for (v, w), row in zip(packet, supports(m, packet, readout), strict=True):
                for i in row:
                    for u in packet[i]:
                        votes[v, u] += 1
                        votes[w, u] += 1
        out.append(tuple(map(int, votes.argmax(axis=1))))
    return recover_h(*out)


def shells(width, number):
    a = np.arange(1-width*number, width*number)
    w = np.exp2(-(np.abs(a)//width))
    return w / w.sum()


def filter_records(a, tau):
    """Exact two-estimate registers projected onto the success flag."""
    pairs = list(zip(a[:-1], a[1:], strict=True))
    keys = sorted(set(pairs))
    out = np.zeros((len(pairs), len(keys)))
    for j, pair in enumerate(pairs):
        if abs(pair[1]-pair[0]) >= tau:
            out[j, keys.index(pair)] = 1
    return out


def trial_data(m, packet, records, weights):
    """Each row is the successful vector of shifts and work at word x."""
    data = np.asarray(records).reshape(len(records), -1)
    idx = np.array([count(m, packet, x) for x in range(1 << len(packet))])
    values = data[idx[:, None]+np.arange(len(weights))] * np.sqrt(weights)[None, :, None]
    return values.reshape(len(idx), -1)


def rotate(data, bit, flip, p, inverse=False):
    """Apply one real state preparation or its adjoint, with bit zero least significant."""
    a, b = np.sqrt(1-p), np.sqrt(p)
    rotation = np.array([[a, -b], [b, a]])
    if flip:
        rotation = rotation[::-1]
    matrix = rotation.T if inverse else rotation
    block = data.reshape(-1, 2, (1 << bit)*data.shape[1])
    return (matrix @ block).reshape(data.shape)


def trial(data, t, p):
    """Apply the entire product preparation, successful map, and inverse."""
    k = len(data).bit_length()-1
    amp = np.zeros((len(data), 1))
    amp[0] = 1
    for i in range(k):
        amp = rotate(amp, i, (t >> i) & 1, p)
    amp = amp * data
    for i in reversed(range(k)):
        amp = rotate(amp, i, (t >> i) & 1, p, inverse=True)
    return (abs(amp)**2).sum(axis=1)


def marginals(prob):
    idx = np.arange(len(prob))
    return np.array([prob[(idx & (1 << i)) != 0].sum()
                     for i in range(len(prob).bit_length()-1)])


def forced_differences(data, t, p):
    """Compute each row separately from the two counterfactual records."""
    k = len(data).bit_length()-1
    out = np.zeros(k)
    for i in range(k):
        for x in range(1 << k):
            if x & (1 << i):
                continue
            d = ((x ^ t) & ~(1 << i)).bit_count()
            delta = data[x]-data[x | (1 << i)]
            out[i] += p**(d+1)*(1-p)**(k-d)*np.vdot(delta, delta).real
    return out


def grover_mean(a, steps):
    """Mean success of the randomized part, including the singular endpoints."""
    if a == 0 or a == 1:
        return a
    theta = np.arcsin(np.sqrt(a))
    return .5-np.sin(4*steps*theta)/(4*steps*np.sin(2*theta))


def threshold_count(n, positive):
    """Binary search for the first nonnegative response, with N=2n."""
    left, right = -1, n//4
    while right-left > 1:
        middle = (left+right)//2
        if positive(middle):
            right = middle
        else:
            left = middle
    return n//4-right


def transposition_levels(n):
    """Uniformly normalized radial sums in the transposition walk."""
    k, total = n//2, comb(n, 2)
    j = np.arange(k//2+1)
    up = (k-2*j)*(k-2*j-1)/total
    down = 4*j*j/total
    edge = np.sqrt(up[:-1]*down[1:])
    return np.diag(1-up-down)+np.diag(edge, 1)+np.diag(edge, -1)


def calibrated(data, shifted, t, p):
    """Empirical-threshold rule at exact probabilities, with arbitrary phases."""
    contrast = (data-shifted)/2
    calibration = trial(contrast, t, p).sum()
    freq = marginals(trial(data, t, p))
    return (freq > .3*p*(1-p)*calibration).astype(int), freq, calibration


def corrected_column(read, word, masks):
    """Reversible circuit uses a fresh estimate at each of these two words."""
    columns = [read(v) ^ read(v ^ word) for v in masks]
    return (np.sum(columns, axis=0)*2 > len(columns)).astype(int)
