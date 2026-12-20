"""Two-row spin transform by a single binary carry and local spin rotations.

The dense routines enumerate small basis labels to test the local rule.
The gate construction uses the conditional branches of step, with no
enumeration of tableaux. See docs/qft/spin/two-row-converter.md.
"""
from math import sqrt

import numpy as np

from .mixed_spin import shifted_words, tableaux
from .spin_phase import gamma


def step(a, b, r, i, s, x, y, z):
    """Spin block for incoming carry r, ordinary bit i, outgoing carry s.

    The old shifted shape is (a,b). Bit zero appends to the first row.
    x,y,z are the first diagonal, second diagonal and fresh Majorana.
    The y argument is unused if b=0. Call on legal incoming states only.
    """
    k, d = a+b, a-b
    n, u = k+1, r+i
    t = u-s
    eye = np.eye(len(x))
    if t not in (0, 1) or (t and d == 1):
        return 0*eye
    rot = (eye + (sqrt(k)*eye + (1-2*r)*x @ z)/sqrt(n))/sqrt(2+2*sqrt(k/n))
    if u != 1:
        mix = eye
    elif s == r:
        mix = sqrt((k/n)*(1-1/d**2))*eye
    else:
        mix = x @ (z+(2*sqrt(a*b/n)/d)*y)/sqrt(k)
    h = a if t == 0 else b
    if h == 0:
        final = eye
    else:
        cos = sqrt(n*h/(k*(h+1)))
        sin = (1-2*t)*sqrt((k-h)/(k*(h+1)))
        final = ((1+cos)*eye+sin*z @ y)/sqrt(2+2*cos)
    return final @ mix @ rot


def targets(shape):
    """Strict outputs, in order of their final carry."""
    a, b = (shape+(0,))[:2]
    for r in (0, 1):
        if b >= r and a+r > b-r:
            yield tuple(w for w in (a+r, b-r) if w)


def converter(shape):
    """Small dense transform in the basic difference-lift convention."""
    n = sum(shape)
    if len(shape) not in (1, 2) or n < 2 or n % 2 or n > 10:
        raise ValueError("one or two ordinary rows, even size from 2 through 10")
    axes = gamma(n)
    d = len(axes[0])
    inputs = tableaux(shape)
    outputs = [w for end in targets(shape) for w in shifted_words(end)]
    result = np.zeros((len(outputs), d, len(inputs), d), complex)
    for h, word in enumerate(inputs):
        for l, output in enumerate(outputs):
            u = np.eye(d)
            r, a, b = 0, 1, 0
            for j in range(1, n):
                i, t = word[j]-1, output[j][0]
                s = r+i-t
                if s not in (0, 1):
                    break
                y = axes[output.index((1, 1))] if b else 0*axes[0]
                u = step(a, b, r, i, s, axes[0], y, axes[j]) @ u
                r, a, b = s, a+1-t, b+t
            else:
                result[l, :, h, :] = u
    return result.reshape(len(outputs)*d, len(inputs)*d)


def local_check(a, b, total):
    """Return the local two-step intertwiners and their source/target generators.

    total = input carry + sum of two row bits. Includes all paths of that
    weight so that even vanishing entries are tested. Uses only four axes.
    """
    x, y, z, w = gamma(4)
    if not b:
        y = 0*y
    ident = np.eye(4)
    k, gap = a+b, a-b
    source, target = [], []
    for r in (0, 1):
        for i in (0, 1):
            j = total-r-i
            if j not in (0, 1):
                continue
            if gap >= max(2*r, 2*(r+i)-1, 2*total-2):
                source.append((r, i, j))
            if gap >= 2*total-2 and gap > max(2*i-1, 2*(i+j)-2):
                target.append((r, i, j))
    if not source or len(source) != len(target):
        raise ValueError("incompatible local weights")
    n = 4*len(source)
    f, left, right = (np.zeros((n, n), complex) for _ in range(3))
    v = (w-z)/sqrt(2)
    for row, (s, t, u) in enumerate(target):
        br = slice(4*row, 4*row+4)
        for col, (r, i, j) in enumerate(source):
            bc = slice(4*col, 4*col+4)
            carry = r+i-t
            if carry not in (0, 1):
                continue
            first = step(a, b, r, i, carry, x, y, z)
            old_second = z if b == 0 and t == 1 else y
            second = step(a+1-t, b+t, carry, j, s, x, old_second, w)
            f[br, bc] = second @ first
        u1 = a if t == 0 else b
        u2 = a+1-t if u == 0 else b+t
        h, l = u1*(u1+1)/2, u2*(u2+1)/2
        right[br, br] = (sqrt(l)*w-sqrt(h)*z)/(l-h)
        if t != u and (s, u, t) in target:
            pos = 4*target.index((s, u, t))
            right[br, pos:pos+4] = sqrt(1-(l+h)/(l-h)**2)*v
    for row, (r, i, j) in enumerate(source):
        br = slice(4*row, 4*row+4)
        h = a-r if i == 0 else b+r-1
        l = a-r+1-i if j == 0 else b+r+i-1
        left[br, br] = v/(l-h)
        if i != j and (r, j, i) in source:
            pos = 4*source.index((r, j, i))
            left[br, pos:pos+4] = sqrt(1-1/(l-h)**2)*v
    return f, left, right
