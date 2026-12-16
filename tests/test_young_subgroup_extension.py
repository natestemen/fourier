"""Compare all columns of every consecutive Young subgroup through S_6."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from streaming_induction import partitions, tableaux  # noqa: E402
from strip_lift import extensions  # noqa: E402
from young_subgroup_extension import (  # noqa: E402
    extension, lr_count, matrix_units, restricted_columns, subgroup_fourier, transitions,
)


def compositions(n):
    if not n:
        yield ()
    for b in range(1,n+1):
        for tail in compositions(n-b):
            yield (b,)+tail


@pytest.mark.parametrize("blocks",[b for n in range(1,7) for b in compositions(n)])
def test_all_raw_subgroup_columns(blocks):
    w = extension(blocks)
    np.testing.assert_allclose(w.T @ w,np.eye(w.shape[1]),atol=2e-13,rtol=0)
    np.testing.assert_allclose(w @ subgroup_fourier(blocks),restricted_columns(blocks),
                               atol=2e-13,rtol=0)


@pytest.mark.parametrize("n",range(1,7))
def test_exact_branching_and_local_isometries(n):
    for b in range(1,n+1):
        m = n-b
        for part in (partitions(m) if m else [()]):
            mu = tuple(part)
            for label in partitions(b):
                alpha = tuple(label)
                choices = transitions(mu,alpha)
                assert sum(p for _,p,_,_,_ in choices) == 1
                for _,p,c,words,units in choices:
                    assert 0<p<=1 and c>=1
                    d = len(tableaux(alpha))
                    frame = units.reshape(d*d,len(words)**2)
                    np.testing.assert_allclose(frame @ frame.T,np.eye(d*d),
                                               atol=3e-13,rtol=0)
            for nu in {end for end,_ in extensions(mu,b)}:
                dimension = sum(lr_count(mu,tuple(a),nu)*len(tableaux(tuple(a)))
                                for a in partitions(b))
                assert dimension == sum(end==nu for end,_ in extensions(mu,b))


def test_repeated_lr_uses_a_coherent_sum_of_two_copies():
    mu = alpha = (2,1)
    nu = (3,2,1)
    assert lr_count(mu,alpha,nu) == 2
    _,units = matrix_units(mu,alpha,nu)
    assert np.linalg.matrix_rank(units[0,1],tol=1e-12) == 2
    np.testing.assert_allclose(units[0,1].T,units[1,0],atol=2e-14,rtol=0)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    np.testing.assert_allclose(units[i,j] @ units[k,l],
                                               (j==k)*units[i,l],atol=2e-14,rtol=0)
    # A single copy would have squared Frobenius norm one.
    np.testing.assert_allclose(np.vdot(units[0,1],units[0,1]),2.,atol=2e-14,rtol=0)
