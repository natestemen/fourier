"""Count transfer on determinant-twisted symmetric powers.

The log-domain FFT implementation illustrates the scaled arithmetic and
the monotone pruning rule in the note. It uses ordinary floating point.
The count_row function enumerates all branches only as a small test.
"""

from math import ceil, isqrt, sqrt

import numpy as np


def log_kernel(n, size):
    """log binom(n+r, r) for r in [0,size)."""
    return np.r_[0., np.cumsum(np.log1p(n/np.arange(1., size)))]


def monotone_argmax(values, kernel, size=None):
    """Maximize values[j]+kernel[k-j] for all k, j <= k."""
    size = len(values) if size is None else size
    pivots = np.empty(size, dtype=int)

    def search(start, stop, lo, hi):
        if start >= stop:
            return
        mid = (start+stop)//2
        indices = np.arange(max(lo, mid-len(kernel)+1), min(hi, mid)+1)
        pivot = indices[np.argmax(values[indices]+kernel[mid-indices])]
        pivots[mid] = pivot
        search(start, mid, lo, pivot)
        search(mid+1, stop, pivot, hi)

    search(0, size, 0, len(values)-1)
    return pivots


def active_tiles(pivots, n, margin, finite_limit=None):
    """Output and input intervals, octave, and monotonicity pruning flag."""
    size = len(pivots)
    limit = size-1 if finite_limit is None else finite_limit
    input_size = size if finite_limit is None else size-n
    for power in range(limit.bit_length()):
        octave = 1 << power
        h = 1
        target = octave*n if finite_limit is not None else octave*(n+octave)
        while h*h*n < target:
            h *= 2
        h = min(h, max(1, octave//4))
        # A Dy by Dj inverted pair loses > margin when Dy,Dj >= span.
        # Small octaves need only the geometric intersection test.
        d = 1 + isqrt(20*(ceil(margin)+1))
        span = d*h
        prune = octave >= 2*span
        for k0 in range(octave, size, h):
            k1 = min(size, k0+h)
            lo = max(0, k0-min(limit, 2*octave-1))
            hi = min(input_size-1, k1-1-octave)
            if prune:
                lo = max(lo, pivots[k0-span]-span)
                if k1-1+span < size:
                    hi = min(hi, pivots[k1-1+span]+span)
            if lo <= hi:
                for j0 in range((lo//h)*h, hi+1, h):
                    yield k0, k1, j0, min(input_size, j0+h), octave, prune


def finite_kernel(n):
    """log binom(n,r) for 0 <= r <= n."""
    return np.r_[0., np.cumsum(np.log(np.arange(n, 0, -1)/np.arange(1, n+1)))]


def log_finite_convolution(values, n, margin=40):
    """Log convolution with binom(n,r), using both ends of the kernel."""
    values = np.asarray(values, dtype=float)
    if n == 0:
        return values.copy()
    size = len(values)+n
    kernel = finite_kernel(n)
    result = np.full(size, -np.inf)
    for x, y, limit in [(values, result, n//2), (values[::-1], result[::-1], (n-1)//2)]:
        y[:len(values)] = np.logaddexp(y[:len(values)], x)
        pivots = monotone_argmax(x, kernel, size)
        _accumulate_tiles(x, y, kernel, n, margin, pivots, limit)
    return result


def log_binomial_convolution(values, n, margin=40):
    """Logarithm of a positive convolution, with local geometric scaling."""
    values = np.asarray(values, dtype=float)
    size = len(values)
    if n == 0:
        return np.logaddexp.accumulate(values)
    kernel = log_kernel(n, size)
    pivots = monotone_argmax(values, kernel)
    result = values.copy()  # r=0
    _accumulate_tiles(values, result, kernel, n, margin, pivots)
    return result


def _accumulate_tiles(values, result, kernel, n, margin, pivots, finite_limit=None):
    for k0, k1, j0, j1, octave, _ in active_tiles(pivots, n, margin, finite_limit):
        first, last = k0-j1+1, k1-1-j0
        center = (first+last)//2
        slope = kernel[center+1]-kernel[center] if first != last else 0.
        x = values[j0:j1] - slope*np.arange(j1-j0)
        offset = np.max(x)
        x = np.exp(x-offset)
        r = np.arange(first, last+1)
        y = np.exp(kernel[r] - kernel[center] - slope*(r-center))
        y[(r < octave) | (r >= 2*octave)] = 0
        if finite_limit is not None:
            y[r > finite_limit] = 0
        if len(x) <= 8:
            z = np.convolve(x, y)
        else:
            width = 1 << (len(x)+len(y)-2).bit_length()
            z = np.fft.irfft(np.fft.rfft(x, width)*np.fft.rfft(y, width), width)
        z = z[j1-j0-1:j1-j0-1+k1-k0]
        correction = offset + kernel[center] + slope*(np.arange(k0, k1)-j0-center)
        with np.errstate(divide='ignore'):
            piece = correction + np.log(np.maximum(z, 0))
        result[k0:k1] = np.logaddexp(result[k0:k1], piece)


def messages(theta, t, d, old):
    """Log suffix masses for each fixed value of the incoming suffix sum."""
    q = len(theta)
    total = abs(t-d)
    if (q < 2 or d < 0 or len(old) != q-1 or min(old) < 0
            or sum(old) != (q-1)*total or (d > t and sum(old) > t)):
        raise ValueError("invalid weight")
    if any(x-y < total for x, y in zip(theta, theta[1:])):
        raise ValueError("the horizontal strip does not exist")
    a = [q-1-i+w-theta[-1] for i, w in enumerate(theta[:-1])]
    rows = [None]*(q-1)
    for i in reversed(range(q-1)):
        if d > t:
            if sum(old[i:]) > (q-i-1)*total:
                raise ValueError("unreachable hole occupation")
            r = np.arange(sum(old[i:]))
            numerator = a[i-1]-r if i else total+r+1
            log_g = np.r_[0., np.cumsum(np.log(numerator/(a[i]-1-r)))]
            child = rows[i+1] if i < q-2 else np.array([0.])
            rows[i] = log_g + log_finite_convolution(child, old[i])
            continue
        b = a[i-1] if i else total
        r = np.arange(total)
        log_g = np.r_[0., np.cumsum(np.log((b-r)/(a[i]-1-r)))]
        if i == q-2:
            rows[i] = log_g + log_kernel(old[i], total+1)
        else:
            rows[i] = log_g + log_binomial_convolution(rows[i+1], old[i])
    return rows


def count_row(theta, t, d, old):
    """Enumerate signed transfer amplitudes by conditional probabilities."""
    rows = messages(theta, t, d, old)
    kernels = [finite_kernel(n) if d > t else log_kernel(n, t-d+1) for n in old]
    amplitudes = {}

    def visit(i, suffix, prefix, amplitude):
        if i+1 == len(rows):
            amplitudes[prefix+(suffix,)] = amplitude if d > t else (-1)**suffix * amplitude
            return
        children = np.arange(max(0, suffix-len(kernels[i])+1), min(suffix+1, len(rows[i+1])))
        logp = kernels[i][suffix-children] + rows[i+1][children]
        probs = np.exp(logp - np.logaddexp.reduce(logp))
        for child, p in zip(children, probs, strict=True):
            r = int(suffix-child)
            sign = 1 if d > t else (-1)**r
            visit(i+1, int(child), prefix+(r,), sign*sqrt(p)*amplitude)

    for suffix, p in enumerate(np.exp(rows[0]-np.logaddexp.reduce(rows[0]))):
        visit(0, suffix, (), sqrt(p))
    return amplitudes
