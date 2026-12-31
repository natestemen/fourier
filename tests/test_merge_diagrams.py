"""Test the two triangles against independent permutations and rectification."""
from itertools import product
import numpy as np
import pytest

from experiments import merge_diagrams as md
from experiments.box_channels import _inside, _trim, _dual
from experiments.hecke_barrier import shapes
from experiments.merge_crystal import shapes_grid, radial_matrix, lr_rows, partition


def test_repeating_the_one_mark_count_matrix_selects_wrong_margin():
    corners = ((1,), (2,1), (2,1), (1,))
    assert len(lr_rows(corners[0],corners[1],(3,1))) == 1
    grid = shapes_grid(radial_matrix(2,1,corners))
    assert tuple(grid[2,4,:2]) == (2,2)
    # Change the high word on each axis to 2111, then standardize.
    word = (0,7,4,5,2,3,6,1)
    assert tuple(word[x] for x in word) == tuple(range(8))
    halves = (word[:4],word[4:])
    assert tuple(partition([x for x in half if (x>=4)==k])
                 for half in halves for k in (0,1)) == corners
    assert all(partition(half)==(3,1) for half in halves)
    assert partition(word)==(4,2,1,1)


@pytest.mark.parametrize("p,r,k,count", [(2,2,2,22),(3,3,3,280),(4,2,3,234),
                                         (3,3,4,576),(4,2,4,538)])
def test_all_lr_pair_arrows_and_intermediate_shapes(p,r,k,count):
    marks = [s for s in shapes(k) if len(s)<=p]
    n = 0
    for d in _inside(p,r):
        for a in _inside(p,r+k):
            if sum(a)-sum(d)!=k or any(x>y for x,y in zip(d,a)):
                continue
            options = {s: md.copies(p,d,a,s) for s in marks}
            for eta,theta in product(marks,repeat=2):
                choices = list(product(options[theta],options[eta]))
                if not choices:
                    continue
                expected = {md.formula(p,r,a,d,l,rhs).tobytes() for l,rhs in choices}
                assert len(expected)==len(choices)
                b = _trim(_dual(d,r))
                for corners,grid in md.arrows(p,r,d,a,eta,theta):
                    assert corners == (_trim(a), b, b, _trim(d))
                    expected.remove(grid.tobytes())
                    n += 1
                assert not expected
    assert n == count


def test_two_independent_copy_spaces_at_multiplicity_two():
    a,d = (3,2,1),(2,1,0)
    copies = md.copies(3,d,a,(2,1))
    assert len(copies)==2
    matrices = [md.formula(3,3,a,d,x,y) for x,y in product(copies,repeat=2)]
    assert len({m[-1,:].tobytes() for m in matrices})==2
    assert len({m[:,-1].tobytes() for m in matrices})==2
    assert len({np.diagonal(m,axis1=0,axis2=1).tobytes() for m in matrices})==1
