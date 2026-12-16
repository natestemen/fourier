"""Exact finite checks of Plancherel growth by reflected hook walks.

Everything here enumerates partitions, cells or paths. These references
verify distributional identities, independently of a circuit cost bound.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, prod

if __package__:
    from .streaming_induction import add_row, addable_rows, partitions, removable_rows
else:
    from streaming_induction import add_row, addable_rows, partitions, removable_rows


def shapes(m):
    return (tuple(p) for p in partitions(m)) if m else ((),)


@lru_cache(maxsize=None)
def dim(shape):
    """Hook-length formula, independent of the proposal walk."""
    hooks = (w-j+sum(v>j for v in shape[i+1:])
             for i,w in enumerate(shape) for j in range(w))
    return factorial(sum(shape))//prod(hooks)


def addable(shape):
    result = {}
    for r in addable_rows(shape):
        child = add_row(shape,r)
        result[child[r-1]-r] = child
    return result


def removable(shape):
    return tuple(shape[r-1]-r for r in removable_rows(shape))


def growth(shape):
    return {x:F(dim(child),(sum(shape)+1)*dim(shape))
            for x,child in addable(shape).items()}


def complement(shape,side):
    if len(shape)>side or (shape and shape[0]>side):
        raise ValueError("shape exceeds square")
    return tuple(side-w for w in reversed(shape+(0,)*(side-len(shape))) if w<side)


def proposal(shape,side):
    """Propagate hook-walk mass cell by cell and reflect endpoint contents."""
    comp = complement(shape,side)
    if not comp:
        raise ValueError("full square")
    mass = {(i,j):F(1,sum(comp)) for i,w in enumerate(comp) for j in range(w)}
    law = {}
    for (i,j),weight in mass.items():
        # The insertion order is topological, since both coordinates never decrease.
        moves = ([(i,k) for k in range(j+1,comp[i])]
                 +[(k,j) for k in range(i+1,len(comp)) if comp[k]>j])
        if not moves:
            law[i-j] = weight
        for dest in moves:
            mass[dest] += weight/len(moves)
    return law


def acceptance(side,m,x):
    """Extend the prescribed central acceptance by clipping at one."""
    if abs(x)>=side:
        return F(0)
    return min(F(1),F(side**2-m,2*(side**2-x**2)))


def accepted(shape,side):
    return {x:p*acceptance(side,sum(shape),x) for x,p in proposal(shape,side).items()}


def second_moments(m):
    """Compare growth squared with the independent next-level removal event."""
    lhs,rhs = defaultdict(F),defaultdict(F)
    for shape in shapes(m):
        mass = F(dim(shape)**2,factorial(m))
        for x,q in growth(shape).items():
            lhs[x] += mass*q**2
    for shape in shapes(m+1):
        mass = F(dim(shape)**2,factorial(m+1))
        for x in removable(shape):
            rhs[x] += mass/(m+1)
    return lhs,rhs


def regularized(shape,x):
    """Return real and negative imaginary parts at x+i, and product modulus squared."""
    q = growth(shape)
    real = sum(p*(x-a)/(1+(x-a)**2) for a,p in q.items())
    neg_imag = sum(p/(1+(x-a)**2) for a,p in q.items())
    mod_sq = F(prod(1+(x-r)**2 for r in removable(shape)),
               prod(1+(x-a)**2 for a in q))
    return real,neg_imag,mod_sq


@lru_cache(maxsize=None)
def path_probability(word,side):
    """First accepted proposal at every growth step, including retries."""
    if not word:
        return (),F(1)
    shape,prob = path_probability(word[:-1],side)
    row = word[-1]
    child = add_row(shape,row)
    law = accepted(shape,side)
    x = child[row-1]-row
    return child,prob*law.get(x,0)/sum(law.values())


def cauchy(shape,z):
    """Stieltjes transform of the upward probabilities for any starting shape."""
    return sum(p/(z-x) for x,p in growth(shape).items())


def growth_generator(shape,z):
    """Unit-rate Poissonized growth, applied to the resolvent observable."""
    old = cauchy(shape,z)
    weights = growth(shape)
    return sum(weights[x]*(cauchy(child,z)-old) for x,child in addable(shape).items())


def extension_paths(start,steps):
    """Enumerate content paths and probabilities above a prescribed prefix."""
    if not steps:
        yield start,(),F(1)
        return
    weights = growth(start)
    for x,child in addable(start).items():
        for end,path,p in extension_paths(child,steps-1):
            yield end,(x,)+path,weights[x]*p
