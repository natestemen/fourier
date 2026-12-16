"""Exact reference for the one-batch tilted proposal and spin-independent filter."""
from fractions import Fraction as F
from math import factorial, prod

if __package__:
    from .plancherel_path import dim, growth
    from .streaming_induction import add_row
    from .young_subgroup_extension import lr_count
else:
    from plancherel_path import dim, growth
    from streaming_induction import add_row
    from young_subgroup_extension import lr_count


def classify(contents, radius):
    """Group consecutive sorted sites with gaps below radius, including duplicates."""
    order = sorted(range(len(contents)),key=contents.__getitem__)
    groups = []
    for i in order:
        if not groups or contents[i]-contents[groups[-1][-1]]>=radius:
            groups.append([])
        groups[-1].append(i)
    follows = set()
    for cluster in groups:
        follows.update(sorted(cluster)[1:])
    return tuple(map(len,groups)),follows


def tilt(mu,word,alpha,orders,b,radius,batch_slots=1):
    """Mass of a single proposal order, filter and target. Includes clipping.

    The filter accounts for the constant attenuation separately. It is valid
    at all starting shapes, including those too small to avoid clipping.
    """
    nu,sites,q = mu,[],[]
    for row in word:
        nxt = add_row(nu,row)
        x = nxt[row-1]-row
        q.append(growth(nu)[x])
        sites.append(x)
        nu = nxt
    r = len(word)
    sizes,followers = classify(sites,radius)
    h = prod(factorial(z) for z in sizes)
    t = F(orders*h,factorial(r))
    assert t.denominator==1
    theta = F(1,16*b*batch_slots)
    code = theta/(b*(2*b*radius+1))
    a = len(followers)
    proposal = prod(code if i in followers else (1-theta)*v for i,v in enumerate(q))
    c = lr_count(mu,alpha,nu)
    local = F(c,dim(alpha))/t
    adjust = F(h,b**a)*prod(min(F(1),b*q[i]*(1-theta)/code) for i in followers)
    clipping = prod(min(F(1),code/(b*q[i]*(1-theta))) for i in followers)
    base = (1-theta)**r
    target = prod(q)*F(factorial(r)*c,dim(alpha)*orders)
    return proposal,local,adjust,base,target,clipping


def grover(x):
    """Singular value after one amplitude amplification round."""
    return 3*x-4*x**3
