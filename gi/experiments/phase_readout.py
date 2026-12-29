"""Dense gate-model sanity check of hybrid phase readout, not a scalable detector.

The reference *starts* with an effect E.  Synthesizing a useful E at scale
is the open problem; diagonalizing E here must not be charged as one gate.
"""

from itertools import permutations, product
from math import factorial

import numpy as np


def _permmul(a, b):
    return tuple(a[j] for j in b)


def _perminv(a):
    return tuple(a.index(j) for j in range(len(a)))


def _mul(x, y):
    a, b, c = x
    d, e, f = y
    return (_permmul(a, e if c else d), _permmul(b, d if c else e), c ^ f)


def _inv(x):
    a, b, c = x
    a, b = _perminv(a), _perminv(b)
    return (b, a, c) if c else (a, b, c)


def _tensor(factors):
    result = np.ones((1, 1))
    for f in factors:
        result = np.kron(result, f)
    return result


def instance(m, t):
    """Matrices only for very small wreath groups and tensor dimensions."""
    if (type(m) is not int or not 1 <= m <= 3 or type(t) is not int
            or not 1 <= t <= 3 or (2 * factorial(m)**2)**t > 80):
        raise ValueError("dense probe requires small positive degrees and dimension <= 80")
    perms = tuple(permutations(range(m)))
    group = tuple(product(perms, perms, (0, 1)))
    index = {x: i for i, x in enumerate(group)}
    shifts = [index[(s, _perminv(s), 1)] for s in perms]
    d = len(group)
    tau = np.eye(d) / d
    hidden = []
    for h in shifts:
        rows = [index[_mul(x, group[h])] for x in group]
        right = np.zeros((d, d))
        right[rows, np.arange(d)] = 1
        hidden.append((np.eye(d) + right) / d)
    return group, shifts, tau, hidden


def joint_effect(m, t, *, noisy=True):
    """Known-support test for the whole family, computed densely, not assumed cheap."""
    _, _, tau, hidden = instance(m, t)
    delta = sum(_tensor([rho] * t) for rho in hidden) / len(hidden) - _tensor([tau] * t)
    vals, vec = np.linalg.eigh(delta)
    keep = vec[:, vals > 1e-10]
    projector = keep @ keep.conj().T
    return 0.2 * np.eye(len(delta)) + 0.65 * projector if noisy else projector


def _reflection(effect):
    if not np.allclose(effect, effect.conj().T):
        raise ValueError("effect must be Hermitian")
    vals, vec = np.linalg.eigh(effect)
    if np.min(vals) < -1e-10 or np.max(vals) > 1 + 1e-10:
        raise ValueError("not a physical effect")
    vals = np.clip(vals, 0, 1)
    yes = (vec * np.sqrt(vals)) @ vec.conj().T
    no = (vec * np.sqrt(1 - vals)) @ vec.conj().T
    # From ancilla 0, flag 0 accepts with probability Tr(E sigma).
    a = np.block([[yes, -no], [no, yes]])
    z = np.repeat([1., -1.], len(effect))
    return a.conj().T @ (z[:, None] * a)


def readout(m, t, secret, effect, *, null=False, checks=3):
    """Enumerate uniform inserted x, measured y, and physical verification.

    The output sums over BOTH flag values after the phase kick, and all
    other output coordinates. 'secret' selects the comparison h even
    when the optionally all-null experiment is run.
    """
    group, shifts, tau, hidden = instance(m, t)
    d, dim = len(group), len(group)**t
    if (type(secret) is not int or not 0 <= secret < len(hidden)
            or type(checks) is not int or not 1 <= checks <= 100):
        raise ValueError("invalid secret or verification count")
    effect = np.asarray(effect)
    if effect.shape != (dim, dim):
        raise ValueError("incorrect effect dimension")
    idx = {x: j for j, x in enumerate(group)}
    diff = np.array([[idx[_mul(_inv(x), y)] for y in group] for x in group])
    rho = tau if null else hidden[secret]
    u = _reflection(effect)
    columns = u[:, :dim]
    hybrids = [np.trace(effect @ _tensor([rho]*i + [tau]*(t-i))).real
               for i in range(t+1)]
    labels = np.indices((d,)*t).reshape(t, dim)
    distributions = []
    for i in range(t):
        distribution = np.zeros(d)
        for x in range(d):
            ketx = np.zeros((d, d))
            ketx[x, x] = 1
            source = _tensor([rho]*i + [ketx] + [tau]*(t-i-1))
            # diag(U (|0><0| x source) U*) including flag workspace.
            output = np.sum((columns @ source) * columns.conj(), axis=1).real
            group_probs = output.reshape(2, dim).sum(axis=0)
            outcomes = np.bincount(labels[i], weights=group_probs, minlength=d)
            for y in range(d):
                distribution[diff[x, y]] += outcomes[y] / d
        distributions.append(distribution)
    dist = np.mean(distributions, axis=0)
    # Reject immediately unless the difference is a promised cross-half
    # involution. Otherwise project fresh states onto the candidate space.
    verification = np.array([np.trace((d * trial / 2) @ rho).real**checks
                             for trial in hidden])
    return dict(deltas=np.diff(hybrids), gap=hybrids[-1]-hybrids[0],
                success_by_i=np.array(distributions)[:, shifts[secret]],
                distributions=np.array(distributions), verified_by_guess=verification,
                verified_accept=float(dist[shifts] @ verification),
                invalid_mass=float(1-dist[shifts].sum()),
                reflection_error=float(np.linalg.norm(u @ u - np.eye(2*dim))),
                clean_block_error=float(np.linalg.norm(u[:dim, :dim] - (2*effect-np.eye(dim)))))
