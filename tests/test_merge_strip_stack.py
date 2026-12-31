"""Small exact checks of a proposed extension beyond the proven strip rule."""
import pytest

from experiments.merge_strip import forward
from experiments.merge_crystal import partition
from experiments.merge_diagrams import formula
from experiments.merge_strip_stack import reference, stacked, unstacked


def test_vertical_pair_cannot_be_collapsed():
    case = next(c for c in reference(2,1,2,(1,1))
                if c.a==c.d==(1,0) and c.dp==(0,-1) and c.top==((1,2),()))
    assert forward(case.a,case.d,case.dp,case.top)[0] == (3,0)
    assert case.total == (3,2,1)
    assert stacked(case.a,case.dp,case.top,case.companion)[0] == (2,1)


def test_right_copy_alone_can_split_total():
    observed = {c.companion:c.total for c in reference(3,2,3,(2,1))
                if c.a==c.d==(2,1,0) and c.dp==(1,0,-1) and c.top[0]==(1,2,3)}
    assert observed == {((1,2),(3,),()):(6,3,3,2,1), ((1,3),(2,),()):(6,4,2,2,1)}


def test_diagonal_can_fail_and_final_edge_recover():
    word = (0,1,11,14,15,8,12,13,6,9,7,10,4,5,2,3)
    B = ((1,1,2),(3,),())
    ideal = formula(3,2,(3,1,1),(1,0,0),B,B)
    actual = partition([x for x in word[:14] if x<14])
    assert actual == (5,3,2,2)
    assert tuple(ideal[2,2]) == (5,3,3,1,0,0)
    for u in range(4):
        assert partition(word[:10+2*u]) == tuple(x for x in ideal[u,3] if x)


@pytest.mark.parametrize("p,r,k,nu,count", [
    (2,1,2,(1,1),4), (3,1,3,(1,1),18), (3,2,4,(1,1),197),
    (3,2,5,(2,1),432), (4,2,5,(2,1),1494), (3,2,5,(2,2),121),
    (4,2,5,(1,1,1),583),
])
def test_stacked_prediction_against_four_lr_couplings(p,r,k,nu,count):
    n = 0
    for case in reference(p,r,k,nu):
        gamma = tuple(x-r for x in case.total[:p])
        assert stacked(case.a,case.dp,case.top,case.companion) == (
            gamma,case.top_out,case.last_steps)
        assert unstacked(gamma,case.d,case.top_out,case.last_steps,nu) == (
            case.a,case.dp,case.top,case.companion)
        # The transposed Burge grid returns the same two boundaries, exchanged.
        other, right_out, top_steps = stacked(case.d,case.dp,case.companion,case.top)
        assert other == gamma
        assert tuple(i for row in right_out for i in reversed(row)) == case.last_steps
        assert tuple(i for row in case.top_out for i in reversed(row)) == top_steps
        n += 1
    assert n==count
