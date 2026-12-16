"""Exact reference for time-recursive deletion of a sparse tableau.

Products of distances are explicit rational numbers here. The gate
argument compresses their logarithms and batches equal-scale sums.
"""
from collections import Counter
from fractions import Fraction as F
from math import isqrt, prod

if __package__:
    from .tableau_characteristics import rates
else:
    from tableau_characteristics import rates


def candidates(shape):
    """Keys (direction, diagonal index), with row direction -1."""
    p = isqrt(sum(shape))
    return {**{(-1,i):(shape[i-1] if i<=len(shape) else 0)-i for i in range(1,p+1)},
            **{(1,i):i-sum(w>=i for w in shape) for i in range(1,p+1)}}


def active(name,x):
    return (x>=0)==(name[0]==-1)


def charges(shape):
    result = Counter({-len(shape):1})
    for i,w in enumerate(shape,1):
        result[w-i+1] += 1
        result[w-i] -= 1
    return result


def update(events):
    result = Counter()
    for _,y in events:
        result[y] += 2
        result[y-1] -= 1
        result[y+1] -= 1
    return result


def evaluate(source,x):
    return source[x],prod((F(abs(x-z))**c for z,c in source.items() if z!=x),start=F(1))


def replay(shape,tape):
    """Each trial gives (step, name, comparison value already scaled by w).

    Record the proposal rate even for trials following the first success.
    """
    starts = candidates(shape)
    root = charges(shape)
    counts = Counter(key for _,key,_ in tape)
    tables = {key:[(x,*evaluate(root,x)) for j in range(count+1)
                   for x in [starts[key]+j*key[0]]] for key,count in counts.items()}
    log,loads = [],Counter()
    accepted_step = None

    def run(slots,local,depth):
        nonlocal accepted_step
        loads[depth] += sum(map(len,local.values()))
        assert sum(map(len,local.values()))<=2*len(slots)
        if len(slots)==1:
            step,key,value = slots[0]
            x,e,mass = local[key][0]
            rate = mass if e==-1 and active(key,x) else F()
            log.append((step,key,x,rate))
            if accepted_step!=step and value<rate:
                accepted_step = step
                return [(key,x)]
            return []
        mid = len(slots)//2
        left = Counter(key for _,key,_ in slots[:mid])
        right = Counter(key for _,key,_ in slots[mid:])
        old = run(slots[:mid],{k:local[k][:a+1] for k,a in left.items()},depth+1)
        shifts = Counter(k for k,_ in old)
        corrections = update(old)
        child = {}
        for k,size in right.items():
            begin = shifts[k]
            records = local[k][begin:begin+size+1]
            assert len(records)==size+1
            child[k] = [(x,e+d,m*c) for x,e,m in records for d,c in [evaluate(corrections,x)]]
        return old+run(slots[mid:],child,depth+1)

    events = run(tape,tables,0) if tape else []
    return log,events,loads


def direct(shape,tape):
    starts = candidates(shape)
    accepted_step = None
    log,events = [],[]
    for step,key,value in tape:
        x = starts[key]
        law = rates(shape)
        rate = law.get(x,(None,F()))[1] if active(key,x) else F()
        log.append((step,key,x,rate))
        if accepted_step!=step and value<rate:
            accepted_step = step
            events.append((key,x))
            starts[key] += key[0]
            shape = law[x][0]
    return log,events


def attempt_law(shape,weights,total):
    """Joint success mass of each event, with any excess codes dummy."""
    assert total>=sum(weights.values())
    law = rates(shape)
    result = {}
    for key,x in candidates(shape).items():
        if active(key,x) and x in law:
            result[x] = F(weights[key],total)*min(F(1),law[x][1]/weights[key])
    return result
