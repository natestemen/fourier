"""Exact-seed and one-sided extraction checks, including opaque multiplicities."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from one_sided import (  # noqa: E402
    balanced_code, decode, fixed_pair, one_sided, pad, seed_column, seeds,
)
from seed_both import reference  # noqa: E402
from streaming_induction import fourier_basis, partitions, tableaux, young_generator  # noqa: E402


@pytest.mark.parametrize("n",range(1,7))
def test_signed_orbit_is_one_exact_young_column(n):
    f = reference(n)
    labels = fourier_basis(n)
    for part in partitions(n):
        shape = tuple(part)
        unit = seed_column(shape)
        assert np.isclose(np.linalg.norm(unit),1)
        np.testing.assert_allclose(unit,f[labels.index((shape,*seeds(shape)))],
                                   atol=4e-14,rtol=0)


def test_balanced_bit_columns_and_unique_recovery():
    for n in range(2,250):
        code = balanced_code(n)
        assert all(len(z) == n//2 for z in code)
        assert len(code) == (n-1).bit_length()
        assert len({tuple(i in col for col in code) for i in range(n)}) == n


@pytest.mark.parametrize("n",range(2,5))
def test_padded_prefix_intertwines_on_all_input_shapes(n):
    a,b = fixed_pair(n)
    for part in partitions(n):
        shape = tuple(part)
        for outer in (a,b) if len(shape)<=2 else (a,):
            rows = [tableaux(outer).index(pad(shape,outer,t)) for t in tableaux(shape)]
            embed = np.eye(len(tableaux(outer)))[:,rows]
            for i in range(1,n):
                np.testing.assert_allclose(young_generator(outer,i) @ embed,
                                           embed @ young_generator(shape,i),atol=1e-15)


@pytest.mark.parametrize("n,padded",[(2,False),(3,False),(4,False),(5,False),
                                      (2,True),(3,True)])
def test_opaque_multiplicity_decoder(n,padded):
    oracle = one_sided(n,padded=padded)
    f = reference(n)
    labels = fourier_basis(n)
    for shape,data in oracle.items():
        # Independently check a common multiplicity isometry for every P.
        block = data @ f.T
        idx = {t:i for i,t in enumerate(tableaux(shape))}
        u = np.stack([block[0,:,labels.index((shape,tableaux(shape)[0],q))]
                      for q in idx],axis=1)
        np.testing.assert_allclose(u.T.conj() @ u,np.eye(len(idx)),atol=3e-12,rtol=0)
        expected = np.zeros_like(block)
        for j,(s,p,q) in enumerate(labels):
            if s == shape:
                expected[idx[p],:,j] = u[:,idx[q]]
        np.testing.assert_allclose(block,expected,atol=3e-12,rtol=0)
    np.testing.assert_allclose(decode(n,oracle),f,atol=4e-12,rtol=0)
