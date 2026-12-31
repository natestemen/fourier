"""Sparse reference for a run of normalized square stars on fresh matches.

Indices use zero-based, ordered source and target lists. The functions here
test the data permutations. The quasilinear proof uses batched sorting.
"""


def parity(seq):
    return sum(x > y for i, x in enumerate(seq) for y in seq[i+1:]) % 2


def batch(state, samples, q):
    """Route targets by sorting names together, independently of red partners."""
    (targets, sources), occupied = state
    h = len(occupied)
    k = h+len(samples)
    assert len(targets) == len(sources) == h
    starts = list(occupied)+list(samples)
    records = sorted(range(k), key=lambda j: (starts[j], j))
    prev = {b: a for a, b in zip(records, records[1:]) if starts[a] == starts[b]}
    initial = [i for i in range(h, k) if i not in prev]
    new = [starts[i] for i in initial]
    final = sorted(set(range(k))-set(prev.values()))
    root = {i: i for i in range(k)}
    for i in sorted(prev):
        root[i] = root[prev[i]]
    tx = tuple(targets[root[i]] if root[i] < h else starts[root[i]]//q for i in final)
    sy = tuple(sources)+tuple(z % q for z in new)
    order = list(occupied)+new
    result = ((tx, sy), tuple(sorted(order))), tuple(sorted(prev.items()))
    return result, (-1)**parity(order)


def recover(result, h, k, q):
    """No history tape. Use the actual blue edges to find the chain ends."""
    (((tx, sy), occupied), blue) = result
    prev = dict(blue)
    last = {i: i for i in range(k)}
    for b, a in reversed(blue):
        last[a] = last[b]
    final = sorted(set(range(k))-set(prev.values()))
    target = dict(zip(final, tx, strict=True))
    roots = [i for i in range(k) if i not in prev]
    source = dict(zip(roots, sy, strict=True))
    new = {i: target[last[i]]*q+source[i] for i in roots if i >= h}
    old = tuple(sorted(set(occupied)-set(new.values())))
    bins = dict(enumerate(old)) | new
    for b, a in blue:
        bins[b] = bins[a]
    old_targets = tuple(target[last[i]] for i in range(h))
    return ((old_targets, sy[:h]), old), tuple(bins[i] for i in range(h, k))


def step(state, q):
    """All branches of the physical sum. Choose current targets in sorted order."""
    (((tx, sy), occupied), blue) = state
    i = len(tx)+len(blue)
    active = sorted(set(range(i))-{a for _, a in blue})
    for z in range(q*q):
        if z in occupied:
            j = occupied.index(z)
            u = active[j]
            tx2 = tx[:j]+tx[j+1:]+(tx[j],)
            yield (((tx2, sy), occupied), blue+((i, u),)), 1
        else:
            order = occupied+(z,)
            outer = tx+(z//q,), sy+(z % q,)
            yield ((outer, tuple(sorted(order))), blue), (-1)**parity(order)
