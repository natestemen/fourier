"""Crossed crystal map by inverse RSK, compact scans and integer growth."""
from itertools import product

import numpy as np
import pytest

from experiments import box_channels as bc
from experiments import merge_crystal as mc


@pytest.mark.parametrize("p,r", [(1,5),(2,1),(2,3),(3,1),(3,4),(4,3),(4,5),(5,4)])
def test_arrows_by_inverse_rsk(p,r):
    arrows = dict(mc.reference(p,r))
    assert len(arrows)==bc.dimension(p,r)
    assert set(arrows) == set(bc.inputs(p,r))
    for inp,output in arrows.items():
        assert mc.marked(p,r,inp) == output
        assert mc.decode(p,r,output) == inp


@pytest.mark.parametrize("p,r", [(1,3),(2,1),(3,2),(4,4),(5,2),(7,1)])
def test_growth_at_all_intermediate_vertices(p,r):
    for inp in bc.inputs(p,r):
        matrix = mc.radial_matrix(p,r,inp)
        assert np.all(matrix>=0)
        grid = mc.shapes_grid(matrix)
        for u,v in product(range(p+1),repeat=2):
            assert np.array_equal(grid[p+u,p+v,:2*p],mc.predicted_vertex(p,r,inp,u,v))
        for axis in (grid,grid.swapaxes(0,1)):
            assert tuple(axis[p,-1,:p]) == bc.margin(p,r)
        for block in (matrix[p:],matrix[:,p:]):
            # Use ordinary row insertion also for the second halves.
            word = tuple(k for row in block for k,count in enumerate(row) for _ in range(count))
            order = sorted(range(len(word)), key=word.__getitem__)
            assert mc.partition([order.index(i) for i in range(len(word))]) == bc.margin(p,r)


def test_first_mark_collision_and_seam():
    assert mc.marked(2,1, ((),(2,1),(2,1),())) == ((2,2,1,1),2,2)
    assert mc.marked(2,1, ((1,),(2,),(2,),(1,))) == ((2,2,2),3,3)
    pair = ((1,),(1,1),(2,),(1,))
    assert mc.marked(2,1,pair) == ((3,2,1),1,2)
    assert mc.marked(2,1,pair[::-1]) == ((3,2,1),2,1)
