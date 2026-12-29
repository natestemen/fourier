"""Joint edge-guessing benchmarks: exact single-copy formula and finite block SDP.

Dense linear algebra is a reference calculation, not a scalable circuit.
Input degrees, copies, and iterations are bounded before constructing blocks.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np

from experiments.alternative_qft_probe import dimension, partitions
from .pgm_probe import compose, hidden_involutions, multiply, tensor_product, wreath_irreps


def _children(shape):
    result = set()
    for i, row in enumerate(shape):
        if i+1 == len(shape) or row > shape[i+1]:
            child = shape[:i] + (row-1,) + shape[i+1:]
            result.add(tuple(x for x in child if x))
    return result


def moment_lower(m,t):
    """Global edge-PGM lower bound (unpinched), exact rational arithmetic."""
    if type(m) is not int or type(t) is not int or not 2 <= m <= 2000 or not 1 <= t <= 100000:
        raise ValueError("unsupported scalar parameter")
    n,k,r = factorial(m),factorial(m-1),2**t-1
    return Fraction((k+r)**2,k*n+(n+2*k-1)*r+r*r)


def exact_one_copy(m):
    """Optimal success when the measurement may choose both endpoints."""
    if type(m) is not int or not 2 <= m <= 25:
        raise ValueError("exact partition sum requires 2 <= m <= 25")
    shapes = partitions(m)
    down = {p: _children(p) for p in shapes}
    degrees = {p: dimension(p) for p in shapes}
    answer = Fraction(0)
    for label, p in enumerate(shapes):
        a = degrees[p]
        if len(down[p]) > 1:
            answer += Fraction(a**4, min(map(dimension, down[p])))
        for q in shapes[label+1:]:
            common = down[p] & down[q]
            if common:
                answer += Fraction(4*(a*degrees[q])**2, min(map(dimension, common)))
    return (1 + answer/(2*factorial(m)**2))/m


def _s_character(shape,p):
    """Integer characters of S2--S4, without diagonalizing Young matrices."""
    m = len(p)
    fixed = sum(x == i for i,x in enumerate(p,1))
    parity = (-1)**sum(a>b for i,a in enumerate(p) for b in p[i+1:])
    if len(shape) == 1:
        return 1
    if shape[0] == 1:
        return parity
    if shape == (m-1,1):
        return fixed-1
    if shape == (2,1,1):
        return parity*(fixed-1)
    if shape == (2,2):
        fixed_pairs = sum({p[i],p[j]} == {i+1,j+1}
                          for i in range(m) for j in range(i))
        return fixed_pairs-fixed
    raise ValueError("unknown small character")


def _w_character(ir,g):
    a,b,flip = g
    if flip:
        return ir.sign*_s_character(ir.left,compose(a,b)) if ir.sign else 0
    first = _s_character(ir.left,a)*_s_character(ir.right,b)
    return first if ir.sign else first+_s_character(ir.left,b)*_s_character(ir.right,a)


def exact_edge_pgm_lower(m,t):
    """Rational blockwise quadratic-over-cubic certificate for the joint edge PGM."""
    if type(m) is not int or type(t) is not int or not 2 <= m <= 4 or not 1 <= t <= 4:
        raise ValueError("exact character certificate requires m=2..4 and t=1..4")
    hs, irreps = hidden_involutions(m), wreath_irreps(m)
    stab = [h for h in hs if h[0][0] == 1]
    identity = (hs[0][0],hs[0][0],0)
    pairs = [(identity,hs[0],u,multiply(hs[0],u)) for u in stab]
    triples = [pair+tuple(multiply(g,v) for g in pair) for pair in pairs for v in hs]
    def traces(words):
        return [[sum(_w_character(ir,g) for g in word) for word in words] for ir in irreps]
    second,third = traces(pairs),traces(triples)
    result = Fraction(0)
    for labels in combinations_with_replacement(range(len(irreps)),t):
        a = sum(map(prod,zip(*(second[j] for j in labels))))
        b = sum(map(prod,zip(*(third[j] for j in labels))))
        if b == 0:
            assert a == 0
            continue
        multiplicity = prod(irreps[x].degree for x in labels)
        orbit = factorial(t)//prod(factorial(v) for v in Counter(labels).values())
        result += Fraction(a*a,b)*multiplicity*orbit
    return result/(2*len(hs)**2)**t


def _sym(a):
    return (a + a.swapaxes(-2,-1))/2


def _block(scores, iterations):
    """Primal and shifted dual values for sum Tr(E_j A_j) on this block."""
    values, basis = np.linalg.eigh(_sym(scores.sum(0)))
    support = values > 1e-11
    if not np.any(support):
        return np.zeros(4)
    v = basis[:,support]
    a = _sym(v.T @ scores @ v)
    iz = 1/np.sqrt(values[support])
    e = a*iz[:,None]*iz[None,:]
    d = len(iz)
    probs = lambda es: float(np.einsum("aij,aji->", a, es))
    first = best = probs(e)
    upper = d*float(np.linalg.eigvalsh(a)[:,-1].max())
    for k in range(iterations+1):
        primal = probs(e)
        best = max(best,primal)
        y = _sym((a@e).sum(0))
        shift = max(0.,float(np.linalg.eigvalsh(a-y)[:,-1].max()))
        upper = min(upper,float(np.trace(y))+d*shift)
        if k == iterations or upper-best < 1e-12:
            break
        # Normalized quadratic refinement on the common support. A small
        # identity component prevents loss of support in finite precision.
        r = _sym(a@e@a) + 1e-12*np.eye(d)
        w,q = np.linalg.eigh(r.sum(0))
        z = (q/np.sqrt(w))@q.T
        e = _sym(z@r@z)
    return np.array([first,best,upper,d*max(np.linalg.eigvalsh(b)[-1] for b in a)])


def edge_benchmark(m,t,iterations=8):
    if (type(m) is not int or type(t) is not int or type(iterations) is not int
            or (m,t) not in {(2,1),(2,2),(2,3),(3,1),(3,2),(3,3),(4,1)}
            or not 0 <= iterations <= 100):
        raise ValueError("degree/copies or iteration count beyond small block guard")
    hs = hidden_involutions(m)
    irr = wreath_irreps(m)
    n = len(hs)
    local = [[np.eye(ir.degree)+ir.matrix(h) for h in hs] for ir in irr]
    scores = np.array([[float(s[0][i] == j+1)/n for s in hs]
                       for i in range(m) for j in range(m)])
    result = np.zeros(4)
    covered, count = 0, 0
    for labels in combinations_with_replacement(range(len(irr)),t):
        multiplicity = prod(irr[x].degree for x in labels)
        orbit = factorial(t)//prod(factorial(c) for c in Counter(labels).values())
        weight = multiplicity*orbit
        states = np.stack([tensor_product(local[x][s] for x in labels) for s in range(n)])
        a = np.einsum("es,sij->eij",scores,states)
        result += weight*_block(a,iterations)
        covered += weight*multiplicity
        count += 1
    ambient = (2*n*n)**t
    assert covered == ambient
    pgm, primal, dual, scalar_bound = result/ambient
    return dict(m=m,copies=t,ambient=ambient,blocks=count,edge_pgm=pgm,
                feasible_success=primal,dual_success=dual,support_scalar_bound=scalar_bound)
