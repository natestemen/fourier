"""Dense tests of the binary-tree restriction to identical rectangular factors."""
from itertools import combinations, permutations, product
from math import comb, prod

import numpy as np

def schedule(bits):
    """Each public node is (left alphabet, right alphabet, rows, width)."""
    def visit(k):
        if k == 1:
            return
        a = k//2
        yield from visit(a)
        yield from visit(k-a)
        d1,d2 = 1<<a,1<<(k-a)
        yield d1,d2,d2,8*(d2+(1<<bits)//d1)
    yield from visit(bits)


def occupations(letters,vector,h):
    """Compress a sum of h-fold occupation tests to distinct strings."""
    words = tuple(permutations(letters))
    v = np.asarray(vector)
    block = np.zeros((len(words),len(words)),complex)
    for selected in combinations(range(len(letters)),h):
        for i,a in enumerate(words):
            for j,b in enumerate(words):
                if all(x==y or k in selected for k,(x,y) in enumerate(zip(a,b,strict=True))):
                    block[i,j] += prod(v[a[k]]*v[b[k]].conjugate() for k in selected)
    return block


def central_word(groups,x):
    """Exact central symmetrizers compressed to fixed distinct-letter blocks."""
    words = tuple(sum(w,()) for w in product(*(permutations(g) for g in groups)))
    n = len(words[0])
    m = np.zeros((len(words),len(words)))
    for h in range(n+1):
        for subset in combinations(range(n),h):
            bins = {}
            for i,w in enumerate(words):
                key = tuple(w[k] for k in range(n) if k not in subset)
                bins.setdefault(key,[]).append(i)
            for indices in bins.values():
                take = [words[indices[0]][k] for k in subset]
                count = 1
                for z in set(take):
                    count *= comb(len(take),take.count(z))
                    take = [q for q in take if q != z]
                m[np.ix_(indices,indices)] += x**h/count
    return m


def clipped_product(n,modulus,drop=(True,True)):
    """Split the binary code in two. Optionally remove each trivial type.

    This intentionally uses a much smaller width cutoff than the theorem
    to exercise the polar correction on a genuine nonisometric block.
    """
    group = list(permutations(range(n)))
    strings = np.array([np.argsort(g) for g in group])
    pieces = [strings%modulus,strings//modulus]
    orders = [np.unique(q,axis=0,return_inverse=True) for q in pieces]
    a,b = (len(z[0]) for z in orders)
    e = np.eye(a*b)[:,orders[0][1]*b+orders[1][1]]
    tests = [np.eye(t)-flag*np.ones((t,t))/t for t,flag in zip((a,b),drop,strict=True)]
    k = np.kron(*tests) @ e
    u,s,v = np.linalg.svd(k,full_matrices=False)
    polar = u @ v
    # On the product of position modules use dense, independently chosen
    # complex copy frames. The final inverse-seed decoder sees no copy names.
    gens = []
    for i in range(n-1):
        pair = []
        for words,_ in orders:
            ix = {tuple(w):j for j,w in enumerate(words)}
            swap = words.copy()
            swap[:,[i,i+1]] = swap[:,[i+1,i]]
            pair.append(np.eye(len(ix))[:,[ix[tuple(w)] for w in swap]])
        gens.append(np.kron(*pair))
    return e,k,polar,s,gens
