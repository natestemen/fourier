"""A sparse, integer lift of a hit count. Dense checks at small sizes only."""
from fractions import Fraction
from itertools import permutations, product
from math import prod, sqrt

import numpy as np
from scipy.sparse import coo_matrix

from fourier.diagrams import partitions
from .pieri_stream import transpose
from .sign_grid import hook_dimension, sign, words
from .streaming_induction import addable_rows, add_row, removable_rows, remove_row


def turns(shape):
    return tuple((r-1, shape[r-1]-1) for r in removable_rows(shape))


def dual_weights(shape, row):
    """Distribution of the visible row given the final box (zero-based)."""
    tail = Fraction(1)
    values = []
    for i in range(row+1):
        prob = tail / (1 + shape[i]-i - shape[row]+row)
        values.append(prob)
        tail -= prob
    return tuple(values + [Fraction(0)]*(len(shape)-row-1))


def boundary(shape, r, s):
    """One bilinear pairing of a row branch and a column branch."""
    corners = turns(shape)
    p = dual_weights(shape, corners[r][0])
    q = dual_weights(transpose(shape), corners[s][1])
    return sum(p[i]*(q[j] - (q[corners[a-1][1]] if a else 0))
               for a, (i, j) in enumerate(corners))


def records(n):
    return [(shape, a, b) for shape in map(tuple, partitions(n))
            for a, b in product(words(shape), words(transpose(shape)))]


def stamp(shape, g, order):
    """The row and column record for a labeling of the cells by positions."""
    cells = [(i, j) for i, length in enumerate(shape) for j in range(length)]
    a = [0]*len(g)
    b = [0]*len(g)
    for u, v in enumerate(g):
        a[v], b[u] = cells[order[u]]
    phase = prod(sign([a[g[x]] for x in range(len(g)) if b[x] == j])
                 for j in range(shape[0]))
    return (shape, tuple(a), tuple(b)), phase


def code(n):
    """Enumerate the n! entries per shape per permutation."""
    group = list(permutations(range(n)))
    index = {x: i for i, x in enumerate(records(n))}
    rows, cols, vals = [], [], []
    for sh in map(tuple, partitions(n)):
        weight = hook_dimension(sh) / len(group)
        for c, g in enumerate(group):
            for order in group:
                rec, phase = stamp(sh, g, order)
                rows.append(index[rec])
                cols.append(c)
                vals.append(weight*phase)
    return coo_matrix((vals, (rows, cols)), shape=(len(index), len(group))).tocsr()


def moves(rec, v, u, correction=True):
    """All paths deleting entry (v,u) and restoring one new corner."""
    shape, a, b = rec
    i, j = a[v], b[u]
    corners = turns(shape)
    if (i, j) in corners:
        mu = remove_row(shape, i+1)
        for k in addable_rows(mu):
            tau = add_row(mu, k)
            l = tau[k-1]-1
            new_a = a[:v]+(k-1,)+a[v+1:]
            new_b = b[:u]+(l,)+b[u+1:]
            phase = (-1)**(b[u+1:].count(j)+b[u+1:].count(l))
            yield (tau, new_a, new_b), phase
    elif correction and any((i, j) == (z[0], y[1])
                            for y, z in zip(corners, corners[1:])):
        yield rec, -1


def lift(n, values, positions, correction=True):
    index = {x: i for i, x in enumerate(records(n))}
    rows, cols, vals = [], [], []
    for rec, c in index.items():
        for v, u in product(values, positions):
            for nxt, phase in moves(rec, v, u, correction=correction):
                rows.append(index[nxt])
                cols.append(c)
                vals.append(phase)
    return coo_matrix((vals, (rows, cols)), shape=(len(index),)*2).tocsr()


def hit_counts(n, values, positions):
    return np.array([sum(g[u] in values for u in positions)
                     for g in permutations(range(n))])


def hybrid_records(n):
    from .streaming_induction import tableaux
    return [(sh, p, b) for sh in map(tuple, partitions(n))
            for p, b in product(tableaux(sh), words(transpose(sh)))]


def hybrid_code(n):
    """Young first display and the stable alternating-column mask on positions."""
    from .frame_resource import fourier_blocks

    blocks = []
    for sh, f in fourier_blocks(n).items():
        j = visible(sh, column=True)
        blocks.append(np.einsum('aj,ijg->iag', j, f).reshape(-1, f.shape[-1]))
    return np.concatenate(blocks)


def hybrid_last(n, positions):
    """Lift for selected positions and the single target value n."""
    index = {x: i for i, x in enumerate(hybrid_records(n))}
    t = np.zeros((len(index),)*2)
    for (sh, p, b), c in index.items():
        i = p[-1]-1
        j = sh[i]-1
        mu = remove_row(sh, i+1)
        weights = dual_weights(sh, i)
        corners = turns(sh)
        for u in positions:
            for z, (k, l) in enumerate(corners):
                if b[u] == l:
                    t[c, c] += float(weights[k])
                if z and b[u] == corners[z-1][1]:
                    t[c, c] -= float(weights[k])
            if b[u] != j:
                continue
            for r in addable_rows(mu):
                if r == i+1:
                    continue
                tau = add_row(mu, r)
                l = tau[r-1]-1
                sign_b = (-1)**(b[u+1:].count(j)+b[u+1:].count(l))
                rec = tau, p[:-1]+(r,), b[:u]+(l,)+b[u+1:]
                t[index[rec], c] += sign_b*float(weights[i]*dual_weights(tau, r-1)[r-1])**.5
    return t


def hybrid_lift(n, values, positions):
    from .streaming_induction import young_transversal
    from scipy.linalg import block_diag
    last = hybrid_last(n, positions)
    t = np.zeros_like(last)
    for v in values:
        a = block_diag(*(np.kron(young_transversal(sh, n, v+1),
                                 np.eye(len(words(transpose(sh)))))
                         for sh in map(tuple, partitions(n))))
        t += a @ last @ a.T
    return t


def hybrid_charge(n):
    """Diagonal total content minus the signed word transposition sum."""
    index = {x: i for i, x in enumerate(hybrid_records(n))}
    out = np.zeros((len(index),)*2)
    for (sh, p, b), col in index.items():
        out[col, col] = sum(j-i for i, length in enumerate(sh) for j in range(length))
        for s in range(n):
            for t in range(s+1, n):
                z = list(b)
                z[s], z[t] = z[t], z[s]
                phase = -sign(b)*sign(z)
                out[index[sh, p, tuple(z)], col] -= phase
    return out


def resonant(h, charge):
    """Pinch to equal integer eigenvalues of the charge, by dense diagonalization."""
    w, u = np.linalg.eigh(charge)
    np.testing.assert_allclose(w, np.rint(w), atol=1.e-10)
    keep = np.equal.outer(np.rint(w), np.rint(w))
    return u @ ((u.T @ h @ u)*keep) @ u.T


def boundary_map(hist, r, *, column=False, parts=False, cutoff=None):
    """Last-letter branch, with both endpoint corrections, in increasing color order."""
    mu = remove_row(hist, r+1)
    small = {w: i for i, w in enumerate(words(mu))}
    full = words(hist)
    w = dual_weights(hist, r)[r]
    c = [a-i for i, a in enumerate(hist)]
    bare, lower, upper = np.zeros((3, len(small), len(full)))

    if cutoff is None:
        cutoff = len(hist)

    def descend(target, tape, old, end, scale, index, depth=0):
        if depth > cutoff:
            return
        if old == end:
            target[small[tape], index] += scale
            return
        for j in range(old+1, end+1):
            for k, color in enumerate(tape):
                if color == j:
                    den = c[r]-c[old]
                    descend(target, tape[:k]+(old,)+tape[k+1:], j, end, scale/den, index, depth+1)

    # A path r -> ... -> k acts by F_{next,r} ... F_{k,prev}
    # with its rightmost operator first. Each color is used in reverse order.
    def down(tape, k, scale, index, depth=0):
        if depth > cutoff:
            return
        if k == r:
            lower[small[tape], index] += scale
            return
        for j in range(r, k):
            for z, color in enumerate(tape):
                if color == j:
                    down(tape[:z]+(k,)+tape[z+1:], j, scale/(c[r]-c[k]), index, depth+1)

    for t, record in enumerate(full):
        k = record[-1]
        tape = record[:-1]
        if k == r:
            bare[small[tape], t] = 1.
        if k >= r:
            down(tape, k, 1., t)
        if k <= r:
            descend(upper, tape, k, r, 1., t)
    if column:
        phases = np.outer([sign(x) for x in small], [sign(x) for x in full])
        phases *= (-1)**sum(hist[r+1:])
        for mat in (bare, lower, upper):
            mat *= phases
    if parts:
        return bare, lower, upper
    return (lower+float(w)*upper-bare)/sqrt(w)


def visible(sh, column=False):
    from .strip_lift import representation, tableaux
    hist = transpose(sh) if column else sh
    seed = (tuple(i+1 for h in hist for i in range(h)) if column
            else tuple(i+1 for i, w in enumerate(sh) for _ in range(w)))
    q = tableaux(sh).index(seed)
    cols = []
    for word in words(hist):
        perm = tuple(x+1 for x in sorted(range(len(word)), key=word.__getitem__))
        cols.append(representation(sh, perm)[:, q])
    return np.array(cols)*(len(tableaux(sh))/len(cols))**.5


def repaired_hybrid(n, values, positions, cutoff=None):
    """Sum of delete/restore products, with no spectral projections."""
    from scipy.linalg import block_diag
    from .strip_lift import tableaux
    from .streaming_induction import young_transversal
    order = list(map(tuple, partitions(n)))
    records_y = hybrid_records(n)
    tail = {z: row for row, z in enumerate(hybrid_records(n-1))}
    col_index = {z: col for col, z in enumerate(records_y)}
    deletion = np.zeros((len(tail), len(records_y)))
    for sh in order:
        hist = transpose(sh)
        for k in removable_rows(sh):
            mu = remove_row(sh, k)
            d = boundary_map(hist, sh[k-1]-1, column=True, cutoff=cutoff)
            weight = sqrt(hook_dimension(sh)/(n*hook_dimension(mu)))
            for q in tableaux(mu):
                rows = [tail[mu, q, b] for b in words(transpose(mu))]
                cols = [col_index[sh, q+(k,), b] for b in words(hist)]
                deletion[np.ix_(rows, cols)] = weight*d
    total = np.zeros((len(records_y),)*2)
    for u in positions:
        h = np.zeros_like(total)
        # Bring the chosen position to the end, maintaining the other order.
        for i, (sh, p, b) in enumerate(records_y):
            rec = sh, p, b[:u]+b[u+1:]+(b[u],)
            h[col_index[rec], i] = (-1)**b[u+1:].count(b[u])
        drop = deletion @ h
        total += drop.T @ drop
    result = np.zeros_like(total)
    for v in values:
        a = block_diag(*(np.kron(young_transversal(sh, n, v+1),
                                 np.eye(len(words(transpose(sh))))) for sh in order))
        result += a @ total @ a.T
    return result


def clipped_map(hist, r, *, column=False, clip=True, stats=None):
    """Build (9) by matrix recursion, clipping the whole row of each gap shell."""
    c = [a-i for i, a in enumerate(hist)]
    sets = [words(tuple(v-(i==j) for i, v in enumerate(hist)))
            for j in range(len(hist))]
    blocks = {}
    for i, old in enumerate(sets):
        index = {x: z for z, x in enumerate(old)}
        shells = {}
        for j in range(i+1, len(hist)):
            block = np.zeros((len(old), len(sets[j])))
            for z, word in enumerate(sets[j]):
                for k, letter in enumerate(word):
                    if letter == i:
                        block[index[word[:k]+(j,)+word[k+1:]], z] += 1
            blocks[i, j] = block
            shells.setdefault((c[i]-c[j]).bit_length(), []).append(j)
        if not clip:
            continue
        for indices in shells.values():
            row = np.hstack([blocks[i, j] for j in indices])
            cap = sqrt(2*(c[i]-c[indices[-1]]+2))
            u, s, vt = np.linalg.svd(row, full_matrices=False)
            if stats is not None:
                stats.append((float(s[0]), cap))
            if s[0] > cap:
                row = (u*np.minimum(s, cap))@vt
                at = 0
                for j in indices:
                    blocks[i, j] = row[:, at:at+len(sets[j])]
                    at += len(sets[j])

    w = float(dual_weights(hist, r)[r])
    left, right = {r: np.eye(len(sets[r]))}, {r: np.eye(len(sets[r]))}
    for j in range(r+1, len(hist)):
        left[j] = sum(left[i]@blocks[i, j] for i in range(r, j))/(c[r]-c[j])
    for i in reversed(range(r)):
        right[i] = sum(blocks[i, j]@right[j] for j in range(i+1, r+1))/(c[r]-c[i])

    full = words(hist)
    result = np.zeros((len(sets[r]), len(full)))
    ids = {rec: z for z, rec in enumerate(full)}
    for j, tape in enumerate(sets):
        # At r the bare subtraction leaves w times identity.
        m = left[j] if j > r else w*right[j].T
        result[:, [ids[rec+(j,)] for rec in tape]] = m/sqrt(w)
    if column:
        result *= np.outer([sign(x) for x in sets[r]], [sign(x) for x in full])
        result *= (-1)**sum(hist[r+1:])
    return result
