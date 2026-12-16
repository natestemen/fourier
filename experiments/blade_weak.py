"""Small checks for a single spin weight predicate and quadratic matching queries.

Tuples are zero-based, so the even one-based mask is the set of odd indices.
All one-dimensional Walsh derivatives are computed from the actual shifted
quadratic truth table at basis points. The circuits use a Walsh sandwich.
"""
from functools import lru_cache
from math import comb


def pairs(n):
    return tuple(i ^ 1 for i in range(n))


def templates(n):
    """Three matchings rigidly labelling a single alternating cycle."""
    assert n >= 8 and not n % 2
    base = pairs(n)
    shifted = tuple((base[(i-1) % n]+1) % n for i in range(n))
    return base, shifted, (2,5,0,4,3,1)+base[6:]


def transport(m, h):
    out = [-1]*len(h)
    for i,v in enumerate(h):
        out[v] = h[m[i]]
    return tuple(out)


def weight_phase(m, z):
    return sum(z[i]*z[j] for i,j in enumerate(m) if i < j) % 2


def tests_for_cycle(n):
    """Cover every pair of disjoint cycle edges with O(log n) matchings."""
    k = n//2
    evens, odds = tuple(range(0,n,2)), tuple(range(1,n,2))
    yield evens
    yield odds
    yield evens[1:-1]+(n-1,)
    for bit in range((k-1).bit_length()):
        for value in range(2):
            a = {i for i in evens if (((i//2) ^ (i//4)) >> bit) & 1 == value}
            yield tuple(sorted(a)) + tuple(i for i in odds if
                                           i-1 not in a and (i+1) % n not in a)


def restricted(m, packet, x):
    z = [i % 2 for i in range(len(m))]
    for i,bit in zip(packet,x,strict=True):
        z[i] ^= bit
        z[(i+1) % len(m)] ^= bit
    return weight_phase(m,z)


def derivative(m, packet, u, linear=0):
    """Gradient of q(x+u) + q(x), including a spurious affine phase."""
    def q(x):
        a = sum(y << i for i,y in enumerate(x))
        return restricted(m, packet, x) ^ ((a & linear).bit_count() & 1) ^ 1

    def at(x):
        return q(x) ^ q([s ^ t for s,t in zip(x,u,strict=True)])
    base = at([0]*len(packet))
    return [base ^ at([int(i == j) for j in range(len(packet))])
            for i in range(len(packet))]


def product(a,b,p):
    z = 0
    n = p.bit_length()-1
    while b:
        if b & 1:
            z ^= a
        b >>= 1
        a <<= 1
        if a >> n:
            a ^= p
    return z


@lru_cache(maxsize=None)
def modulus(bits):
    """Brute-force irreducibility check for the small instances only."""
    for p in range((1 << bits)+1,2 << bits,2):
        # Every nonzero multiple of 1,2,...,2^bits-1 must be nonzero.
        if all(product(i,j,p) for i in range(1,1 << bits)
               for j in range(i,1 << bits)):
            return p
    raise AssertionError


def syndrome(a,p):
    return a | (product(product(a,a,p),a,p) << (p.bit_length()-1))


def decode_syndrome(code,p):
    """Check uniqueness by listing roots of the quadratic in the small field."""
    bits = p.bit_length()-1
    s = code & ((1 << bits)-1)
    if not s:
        assert not code
        return ()
    cube = code >> bits
    # a^3+b^3 = (a+b)^3 + ab(a+b)
    sq = product(s,s,p)
    t = cube ^ product(sq,s,p)
    ab = next(z for z in range(1 << bits) if product(s,z,p) == t)
    roots = [z for z in range(1 << bits) if product(z,z ^ s,p) == ab]
    assert len(roots) == 2
    return tuple(z-1 for z in roots if z)


def recover_matching(m, nuisance=0):
    n = len(m)
    bits = n.bit_length()
    p = modulus(bits)
    changes = [set() for _ in range(n)]
    for packet in tests_for_cycle(n):
        codes = [0]*len(packet)
        for bit in range(2*bits):
            probe = [(syndrome(e+1,p) >> bit) & 1 for e in packet]
            output = derivative(m,packet,probe,nuisance)
            for j,v in enumerate(output):
                codes[j] |= v << bit
        for i,c in zip(packet,codes,strict=True):
            changes[i].update(decode_syndrome(c,p))

    support = []
    for i in range(n):
        path = [(i+t) % n for t in range(2,n)]
        y = {path[0]: 0}
        for a,b in zip(path,path[1:]):
            y[b] = y[a] ^ int(a in changes[i])
        flip = 2*sum(y.values()) > n-2
        support.append({j for j,v in y.items() if bool(v) != flip})
    recovered = []
    for i in range(n):
        if not support[i]:
            recovered.append((i+1) % n)
        elif not support[i-1]:
            recovered.append((i-1) % n)
        else:
            partner, = support[i-1] & support[i]
            recovered.append(partner)
    return tuple(recovered)


def recover_h(a,b,c):
    affected = {i for i,p in enumerate(a) if c[i] != p}
    start, = (i for i in affected if b[i] not in affected and c[i] == b[a[i]])
    answer = []
    for _ in range(len(a)//2):
        answer += [start,a[start]]
        start = b[a[start]]
    return tuple(answer)


def spectral_masses(n):
    """Project a balanced-slice wavefunction via a transposition-class operator."""
    import numpy as np
    from itertools import combinations
    k = n//2
    labels = [sum(1 << i for i in t) for t in combinations(range(n),k)]
    idx = {x:i for i,x in enumerate(labels)}
    x = np.array([(-1)**weight_phase(pairs(n),[(z>>j)&1 for j in range(n)])
                  for z in labels])/len(labels)**0.5
    operator = np.zeros((len(labels),len(labels)))
    for i,j in combinations(range(n),2):
        for col,z in enumerate(labels):
            flip = ((z >> i) ^ (z >> j)) & 1
            operator[idx[z ^ ((1 << i | 1 << j)*flip)],col] += 1
    vals,vecs = np.linalg.eigh(operator)
    return np.array([np.linalg.norm(vecs[:,np.isclose(vals,comb(n,2)-j*(n+1-j))].T
                                    @ x)**2 for j in range(k+1)])
