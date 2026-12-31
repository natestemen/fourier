"""Small signed-column checks and reference generation for mixed path closure."""

from collections import defaultdict
from itertools import accumulate

from .collective_reset import _columns, _inverse
from .joint_seed import _paths, highest, hole_path, hole_table


def lower_anchor(shape, template):
    """Round positive template excesses upwards, restoring order from the right."""
    bounds = []
    for i, value in enumerate(template):
        gap = value - (shape[i] if i < len(shape) else 0)
        rounded = 1 << (gap-1).bit_length() if gap > 0 else 0
        bounds.append(max(0, value-rounded))
    return tuple(reversed([v for v in accumulate(reversed(bounds), max) if v]))


def shift(template, offset, rank, limit):
    return tuple(min(limit, x+offset) for x in template+(0,)*(rank-len(template))
                 if x+offset > 0)


def fill(base, target):
    """Known path padding, one box per unfinished row per step."""
    start = base+(0,)*(len(target)-len(base))
    steps = max((b-a for a, b in zip(start, target, strict=True)), default=0)
    return tuple(tuple(min(b, a+i) for a, b in zip(start, target, strict=True) if a+i)
                 for i in range(steps+1))


def _peel(path, template, rank, width):
    """Remove the added positive prefix by contracting over its complete image."""
    base = lower_anchor(path[0], template)
    extra = fill(base, path[0])
    old = _columns(base, width)
    padded = old+extra[1:]+path[1:]
    end = highest(path[-1], rank)
    extended = dict(_inverse(padded, end))
    count = rank*(width+len(extra)-1)
    out = defaultdict(float)
    for h in _paths(path[0], rank):
        weights = dict(_inverse(old+extra[1:], h))
        copy = list(_inverse(_columns(path[0], width), h))
        for mask, amp in extended.items():
            z = amp*weights.get(mask & ((1 << count)-1), 0.)
            if z:
                for low, val in copy:
                    out[low | ((mask >> count) << (rank*width))] += z*val
    return out


def seed(path, template, rank, dense=False):
    """Evaluate the ideal prefix adjoint, optionally on holes."""
    width = max(path[0]+template, default=0)
    if not dense:
        return _peel(path, template, rank, width)
    dual, phase = hole_path(path, width, rank)
    ref = hole_path((template,), width, rank)[0][0]
    state = _peel(dual, ref, rank, width)
    return {hole_table(mask, width, rank, len(path)-1): phase*z
            for mask, z in state.items()}
