"""Tiny dense checks of the separated-terminal exchange expansion.

A point of "wire" p is an original position, with a public final destination.
No-defect stretches can mix the internal tableaux without changing wire tags.
This is an enumerative verifier, not a gate compiler.
"""
from fractions import Fraction
from itertools import combinations, product
from math import sqrt

import numpy as np

if __package__:
    from .skew_unit import legal_orders
else:
    from skew_unit import legal_orders


def wire_order(dest, time):
    """Order at a boundary of the padded stable left-insertion network."""
    n = len(dest)
    stage, counter = divmod(time, n)
    front = sorted((i for i in range(n) if dest[i] < stage), key=dest.__getitem__)
    if stage == n:
        return tuple(front)
    mobile = dest.index(stage)
    tail = [i for i in range(n) if dest[i] > stage]
    count = sum(i < mobile and i < n-counter for i in tail)
    return tuple(front+tail[:count]+[mobile]+tail[count:])


def crossing(dest, i, j):
    """Return the unique time of this wire pair, or None."""
    a,b = sorted((i,j))
    n = len(dest)
    return dest[b]*n+n-1-a if dest[a] > dest[b] else None


def schedule(dest):
    n = len(dest)
    orders = list(range(n))
    result = []
    for t in range(n*n):
        stage, c = divmod(t,n)
        a, b = n-1-c, dest.index(stage)
        if a < b and dest[a] > stage:
            j = orders.index(a)
            assert orders[j+1] == b
            result.append((t,j))
            orders[j],orders[j+1] = b,a
    assert tuple(orders) == wire_order(dest,n*n)
    return result


def codebook(cells, tags):
    """Independent rank-pair codes. Bit 0 stays physical, bit 1 crosses."""
    ctr = sorted(set(tags))
    xs = {c:[y-x for i,(x,y) in enumerate(cells) if tags[i] == c] for c in ctr}
    codes = {}
    weight = Fraction()
    for a,b in combinations(ctr,2):
        sep = min(xs[b])-max(xs[a])
        assert sep >= 2
        weight += Fraction(len(xs[a])*len(xs[b]),sep)
        e = 1 << (sep.bit_length()-1)
        for u,v,branch in product(range(len(xs[a])),range(len(xs[b])),range(2)):
            codes[a,b,u,v,branch] = Fraction(1,e)
    return weight,codes


def recode(tags, code):
    """Local partial permutation between forward and backward selectors."""
    a,b,u,v,branch = code
    i,j = [s for s,x in enumerate(tags) if x==a][u],[s for s,x in enumerate(tags) if x==b][v]
    out = list(tags)
    if not branch:
        out[i],out[j] = out[j],out[i]
        i,j = j,i
    return tuple(out),(a,b,out[:i].count(a),out[:j].count(b),branch),tuple(sorted((i,j)))


def code_path(dest, tags, codes, reverse=False):
    result,times = [],[]
    for c in codes:
        tags,back,pair = recode(tags,c)
        t = crossing(dest,*pair)
        if t is None or (times and ((t >= times[-1]) if reverse else (t <= times[-1]))):
            return None
        times.append(t)
        result.append(back)
    return tags,tuple(reversed(result)),tuple(times)


def degree_blocks(cells,tags,dest,degree):
    """Directly propagate the coefficients of B+z(D-B) through the network."""
    orders = legal_orders(cells)
    pos = {v:i for i,v in enumerate(orders)}
    xs = [j-i for i,j in cells]
    data = np.zeros((degree+1,len(orders),len(orders)))
    data[0] = np.eye(len(orders))
    for _,j in schedule(dest):
        out = np.zeros_like(data)
        for col,w in enumerate(orders):
            a,b = w[j:j+2]
            val = 1/(xs[b]-xs[a])
            off = sqrt(1-val**2)
            alt = w[:j]+(b,a)+w[j+2:]
            if tags[a] == tags[b]:
                out[:,col] += val*data[:,col]
                if alt in pos:
                    out[:,pos[alt]] += off*data[:,col]
            else:
                out[:,pos[alt]] += data[:,col]
                out[1:,col] += val*data[:-1,col]
                out[1:,pos[alt]] += (off-1)*data[:-1,col]
        data = out
    return data


def coded_blocks(cells, tags, dest, degree):
    """Enumerate the selector history, using its reverse for the exit weight."""
    orders = legal_orders(cells)
    pos = {v:i for i,v in enumerate(orders)}
    xs = [j-i for i,j in cells]
    gates = schedule(dest)
    _,book = codebook(cells,tags)
    out = np.zeros((degree+1,len(orders),len(orders)))
    for col,start in enumerate(orders):
        colors = tuple(tags[x] for x in start)
        for d in range(degree+1):
            for choice in product(book,repeat=d):
                route = code_path(dest,colors,choice)
                if route is None:
                    continue
                target,back,times = route
                assert code_path(dest,target,back,True) == (colors,choice,times[::-1])
                sel = dict(zip(times,choice,strict=True))
                amp = np.prod([sqrt(float(book[x]*book[y])) for x,y in
                               zip(choice,back[::-1],strict=True)])
                state = {start:amp}
                for t,j in gates:
                    next_state = {}
                    def emit(row,v):
                        next_state[row] = next_state.get(row,0.)+v
                    for w,z in state.items():
                        a,b = w[j:j+2]
                        v = 1/(xs[b]-xs[a])
                        c = sqrt(1-v**2)
                        alt = w[:j]+(b,a)+w[j+2:]
                        if t in sel:
                            code = sel[t]
                            assert sorted((tags[a],tags[b])) == list(code[:2])
                            if code[-1]:
                                emit(alt,z*(c-1)/float(book[code]))
                            else:
                                emit(w,z*v/float(book[code]))
                        elif tags[a] == tags[b]:
                            emit(w,z*v)
                            if alt in pos:
                                emit(alt,z*c)
                        else:
                            emit(alt,z)
                    state = next_state
                for end,amp in state.items():
                    assert tuple(tags[end[t]] for t in dest) == target
                    out[d,pos[end],col] += amp
    return out


def shifted_layers(cells,tags,dest,degree,logical):
    """Scaled projected-word coefficients, in either physical or moving frame.

    Compare all internal and mixed shifts, including the final Pin sign.
    """
    if __package__:
        from .mixed_spin import gamma, pair_scalars
    else:
        from mixed_spin import gamma, pair_scalars
    orders = legal_orders(cells)
    pos = {v:i for i,v in enumerate(orders)}
    xs = [j-i for i,j in cells]
    axes = gamma(len(cells))
    d = len(axes[0])
    dim = d*len(orders)
    data = np.zeros((degree+1,len(orders),d,dim),dtype=complex)
    data[0] = np.eye(dim).reshape(len(orders),d,dim)
    lift = np.eye(d,dtype=complex)
    eye = np.eye(d)
    for t,j in schedule(dest):
        u,v = wire_order(dest,t)[j:j+2]
        pin = (axes[j+1]-axes[j])/sqrt(2)
        other = (axes[j+1]+axes[j])/sqrt(2)
        out = np.zeros_like(data)
        for col,w in enumerate(orders):
            a,b = w[j:j+2]
            x,y,z = pair_scalars(xs[a],xs[b])
            first = x*eye+y*axes[v] @ axes[u] if logical else x*pin+y*other
            second = eye if logical else pin
            alt = w[:j]+(b,a)+w[j+2:]
            if tags[a] == tags[b]:
                out[:,col] += first @ data[:,col]
                if alt in pos:
                    out[:,pos[alt]] += z*(second @ data[:,col])
            else:
                out[:,pos[alt]] += second @ data[:,col]
                out[1:,col] += first @ data[:-1,col]
                out[1:,pos[alt]] += (z-1)*(second @ data[:-1,col])
        data = out
        lift = pin @ lift
    if logical:
        data = lift @ data
    return data.reshape(degree+1,dim,dim)


def short_lift(dest):
    """Return sign and at most b-1 reflections for the exact insertion lift."""
    sign = 1
    transpositions = {}
    for t,j in schedule(dest):
        a,b = j,j+1
        for m in reversed(range(1,len(dest))):
            if a > b:
                a,b = b,a
                sign *= -1
            if m not in transpositions:
                if b == m:
                    transpositions[m] = a
                    break
                continue
            i = transpositions[m]
            if b < m:
                transpositions[m] = b if i==a else a if i==b else i
                sign *= -1
            elif a == i:
                del transpositions[m]
                break
            else:
                b = i
                sign *= -1
        else:
            raise AssertionError("unconsumed transposition")
    return sign,[(i,m) for m,i in sorted(transpositions.items(),reverse=True)]


def restricted_schedule(dest, group, start, end):
    """Stage-based compilation on a subset of logical wires."""
    n = len(dest)
    target = sorted(group,key=dest.__getitem__)
    for s,b in enumerate(target):
        predecessors = [a for a in sorted(group) if a < b and dest[a] > dest[b]]
        for j in reversed(range(len(predecessors))):
            a = predecessors[j]
            t = dest[b]*n+n-1-a
            if start <= t < end:
                yield t,s+j
