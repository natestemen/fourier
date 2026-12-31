"""Compressed scans on four horizontal margins, checked against actual RSK."""

from itertools import product

import numpy as np
import pytest

from experiments import merge_four as mf
from experiments.box_channels import _trim
from experiments.merge_crystal import lr_rows, row_reading
from experiments.hecke_barrier import shapes
from experiments.streaming_induction import shape_of_word


def test_two_simultaneous_repairs_require_a_reflected_row():
    corners = (1,0),(2,1),(2,1),(1,0)
    output = mf.forward(1,*corners)
    assert output == ((4,2,1,1),(2,1,0),(2,1,0),-1)
    assert mf.inverse(1,*output[:3]) == corners


def test_strip_lengths_need_never_be_expanded():
    r = 10**18
    a = (r,r,0)
    b = (r*2,0,0)
    result = mf.forward(r,a,b,b,a)
    assert sum(result.total)==8*r
    assert len(result.recording)==4
    assert mf.inverse(r,*result[:3]) == (a,b,b,a)


def check_grid(r,corners):
    """Check every site by the local rule, using no tableau calculations."""
    a,b,c,d = corners
    p = len(a)
    ext = d+(0,)*p
    grid = np.array([[mf.predicted(r,*corners,u,v) for v in range(p+1)]
                     for u in range(p+1)])
    n,w = grid[:-1,1:],grid[1:,:-1]
    expected = np.maximum(n,w)
    expected[:,:,0] += [[ext[u+v]-ext[u+v+1] for v in range(p)] for u in range(p)]
    expected[:,:,1:] += np.minimum(n,w)[:,:,:-1]-grid[:-1,:-1,:-1]
    assert np.array_equal(grid[1:,1:],expected)


@pytest.mark.parametrize("p,r,s,l,t,w,count", [
    (1,2,2,4,3,1,4), (2,1,2,2,2,2,17), (3,2,4,2,1,3,105),
    (4,2,4,3,2,3,386), (3,3,0,1,4,3,98), (3,2,1,0,0,1,18),
    (3,2,2,2,0,0,21), (4,3,3,3,3,3,2428), (3,2,2,2,2,2,147),
    (5,2,4,4,4,4,1131),
])
def test_every_pieri_copy(p,r,s,l,t,w,count):
    def margin(n):
        return (r+n,)+(r,)*(p-1)

    seen = set()
    for corners,(P,Q) in mf.reference(p,r,s,l,t,w):
        check_grid(r,corners)
        total,ins,rec,sign = mf.forward(r,*corners)
        assert _trim(total)==shape_of_word(P)
        assert mf.decode_path(total,ins,r,w)==P
        assert mf.decode_path(total,rec,r,t)==Q
        assert mf.inverse(r,total,ins,rec)==corners
        assert sign==(-1)**sum(i-1 for shape in corners+(total,) for i in row_reading(shape))
        assert (total,ins,rec) not in seen
        seen.add((total,ins,rec))
    assert len(seen)==count
    if p*r<=8:
        # Independent dimension sum on the outgoing side.
        assert count==sum(len(lr_rows(margin(s),margin(t),shape))*
                          len(lr_rows(margin(l),margin(w),shape))
                          for shape in shapes(2*p*r+s+t) if len(shape)<=2*p)
