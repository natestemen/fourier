"""Reference checks of the scattering gate on one right copy of each child.

Only this small simulator builds matrices in Young or induction coordinates.
"""
from bisect import bisect_left
from itertools import combinations, permutations, product
from math import factorial, sqrt

import numpy as np

from .frame_geometric import pair_phase
from .frame_tree import collision
from .streaming_induction import shape_of_word, tableau_contents, tableaux, young_generator
from .strip_lift import representation


def columns(s):
    return tuple(sum(w > j for w in s) for j in range(s[0]))


def col_tableau(s):
    return tuple(i+1 for h in columns(s) for i in range(h))


def col_word(p):
    return tuple(sorted(range(len(p)), key=lambda i: (p[:i].count(p[i]), -p[i])))


def rsk(w):
    rows, q = [], []
    for x in w:
        for r in rows:
            i = bisect_left(r,x)
            if i == len(r):
                r.append(x)
                break
            x,r[i] = r[i],x
        else:
            rows.append([x])
        q.append(next(i for i,r in enumerate(rows,1) if x in r))
    p = [0]*len(w)
    for i,r in enumerate(rows,1):
        for x in r:
            p[x] = i
    return tuple(p),tuple(q)


def pair(a,b):
    words, triples = [], []
    n = sum(a)+sum(b)
    for right in combinations(range(n),sum(b)):
        left = tuple(i for i in range(n) if i not in right)
        for p,q in product(tableaux(a),tableaux(b)):
            words.append(tuple(left[i] for i in col_word(p))+tuple(right[i] for i in col_word(q)))
            triples.append((right,p,q))
    return words,triples


def induced(a,b):
    """Ordinary adjacent generators in binary-mask and two-tableau coordinates."""
    words, triples = pair(a,b)
    pos = {t:i for i,t in enumerate(triples)}
    gen = []
    for j in range(len(words[0])-1):
        mat = np.zeros((len(words),)*2)
        for c,(s,p,q) in enumerate(triples):
            if (j in s) != (j+1 in s):
                y = tuple(sorted(set(s) ^ {j,j+1}))
                mat[pos[y,p,q],c] = 1.
                continue
            k = sum(i <= j for i in s)
            sh,rank,word = (b,k,q) if j in s else (a,j+1-k,p)
            tab = tableaux(sh)
            for t,amp in zip(tab,young_generator(sh,rank)[:,tab.index(word)],strict=True):
                out = (s,p,t) if j in s else (s,t,q)
                mat[pos[out],c] = amp
        gen.append(mat)
    return gen


def pairs_actions(words,g):
    """Right recording stays still. Apply insertion-edge phases on the left."""
    data = [rsk(w) for w in words]
    pos = {t:i for i,t in enumerate(data)}
    gen = []
    for i in range(1,len(words[0])):
        mat = np.zeros((len(words),)*2,complex)
        for c,(p,q) in enumerate(data):
            sh = shape_of_word(p)
            tab = tableaux(sh)
            for t,amp in zip(tab,young_generator(sh,i)[:,tab.index(p)],strict=True):
                mat[pos[t,q],c] = amp*pair_phase(p,g)/pair_phase(t,g)
        gen.append(mat)
    return gen


def stages(a,b):
    """All center sums, the child-independent cross terms and displayed tests."""
    _, triples = pair(a,b)
    gen = induced(a,b)
    center = np.zeros((len(triples),)*2)
    for j in range(1,len(gen)+1):
        swap = gen[j-1]
        center += swap
        for k in reversed(range(j-1)):
            swap = gen[k] @ swap @ gen[k]
            center += swap
        p = np.array([j in s for s,_,_ in triples],int)
        within = []
        for s,x,y in triples:
            k = sum(i <= j for i in s)
            within.append(sum(tableau_contents(x)[:j+1-k])+sum(tableau_contents(y)[:k]))
        yield p,center.copy(),center-np.diag(within)


def scatter(a,b,g,central=False):
    words, triples = pair(a,b)
    result = np.eye(len(words),dtype=complex)
    for p,center,cross in stages(a,b):
        result = collision(p,center if central else cross,g) @ result
    phases = np.array([pair_phase(x,g)*pair_phase(y,g) for _,x,y in triples])
    return result*phases


def frame(a,b):
    """Induction space embedded as two copies with fixed right column readings."""
    words, triples = pair(a,b)
    group = tuple(permutations(range(sum(a)+sum(b))))
    mat = np.zeros((len(group),len(words)))
    ca, cb = [tableaux(sh).index(col_tableau(sh)) for sh in (a,b)]
    for r,w in enumerate(group):
        left,right = w[:sum(a)],w[sum(a):]
        lrank,rrank = (tuple(sorted(part).index(i)+1 for i in part) for part in (left,right))
        for c,(s,x,y) in enumerate(triples):
            if tuple(sorted(right)) == s:
                mat[r,c] = representation(a,lrank)[tableaux(a).index(x),ca]*representation(
                    b,rrank)[tableaux(b).index(y),cb]
    return mat*sqrt(len(tableaux(a))*len(tableaux(b))/(factorial(sum(a))*factorial(sum(b))))


def average(matrix, physical, hidden):
    """Exact group average by subgroup chain, for dense numerical checks only."""
    result = matrix.copy()
    for i in range(len(physical)):
        total = result.copy()
        prev = result.copy()
        for j in reversed(range(i+1)):
            prev = physical[j] @ prev @ hidden[j]
            total += prev
        result = total/(i+2)
    return result
