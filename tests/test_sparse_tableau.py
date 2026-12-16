from fractions import Fraction as F
from pathlib import Path
from random import Random
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from sparse_tableau import (active, attempt_law, candidates, charges, direct,  # noqa: E402
                            evaluate, rates, replay, update)
from streaming_induction import partitions  # noqa: E402


@pytest.mark.parametrize("n",range(1,15))
def test_local_tables_and_legal_frobenius_candidates(n):
    for part in partitions(n):
        shape = tuple(part)
        initial = charges(shape)
        down = rates(shape)
        names = candidates(shape)
        valid = [x for k,x in names.items() if active(k,x) and initial[x]==-1]
        assert sorted(valid)==sorted(down)
        for x,(child,rate) in down.items():
            assert evaluate(initial,x)==(-1,rate)
            new = initial.copy()
            new.update(update([(None,x)]))
            assert new==charges(child)
            for k,y in names.items():
                if active(k,y) and y!=x:
                    # A perpendicular deletion cannot move another active site.
                    if k in candidates(child):
                        assert candidates(child)[k]==y


@pytest.mark.parametrize("n",range(1,12))
def test_conditioning_on_the_accepted_cell(n):
    for part in partitions(n):
        shape = tuple(part)
        law = rates(shape)
        weights = {k:2*n+3*k[1] for k in candidates(shape)}
        total = 2*sum(weights.values())
        mass = attempt_law(shape,weights,total)
        p = F(n,total)
        assert sum(mass.values())==p
        for x,(_,rate) in law.items():
            for j in range(4):
                assert (1-p)**j*mass[x] == (1-p)**j*p*rate/n


@pytest.mark.parametrize("shape",[(17,),(1,)*14,(14,2)+(1,)*9,(8,5,5,2,2,1),
                                   (5,4,3,2,1),(4,)*4,(6,4,3,3,2,1),(1,)])
def test_time_recursion_matches_sequential_hook_dimension_ratios(shape):
    rng = Random(sum(shape))
    n = sum(shape)
    keys = tuple(candidates(shape))
    tape = []
    for step in range(n):
        # A mix of ignored trials, genuine rejections and guaranteed progress.
        for _ in range(rng.randrange(5)):
            tape.append((step,rng.choice(keys),F(rng.randrange(4*n),4)))
        tape.extend((step,k,F()) for k in rng.sample(keys,len(keys)))
    log,events,loads = replay(shape,tape)
    assert (log,events)==direct(shape,tape)
    assert len(events)==n
    assert max(loads.values())<=2*len(tape)
    assert sum(loads.values())<=2*len(tape)*(1+(len(tape)-1).bit_length())
