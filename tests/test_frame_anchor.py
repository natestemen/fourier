"""Check calibration and both tableau indices including arbitrary garbage."""
import numpy as np
import pytest

from experiments import frame_anchor as anchor
from experiments.one_sided import decode, seeds
from experiments.seed_both import reference
from experiments.strip_lift import tableaux


@pytest.mark.parametrize("n",[2,3,4])
@pytest.mark.parametrize("skew",[0.,.81])
def test_physical_calibration(n,skew):
    trial = anchor.decoder(n,skew=skew)
    mul, inv = anchor.group_tables(n)
    v = np.concatenate(list(trial.values())).reshape(-1,len(inv))
    np.testing.assert_allclose(v.conj().T @ v,np.eye(len(inv)),atol=2e-14)
    for lam,b in anchor.fourier_blocks(n).items():
        comparison = anchor.comparison(trial,lam,b)
        actual = anchor.calibrate(trial,lam,mul,inv)
        col = tableaux(lam).index(seeds(lam)[1])
        expected = b[:,col].T @ comparison.conj().T
        np.testing.assert_allclose(actual,expected,atol=2e-14)
        frame, singular = anchor.polar(actual)
        assert min(singular) >= .29**2-1e-13
        if not skew:
            np.testing.assert_allclose(frame,b[:,col].T,atol=2e-13)
        elif len(b)>1:
            assert np.linalg.norm(frame-b[:,col].T) > .5


@pytest.mark.parametrize("n",[2,3,4])
def test_amplified_output_including_wrong_shapes(n):
    trial = anchor.decoder(n)
    blocks, singular = anchor.one_sided(n,trial)
    assert min(singular) >= .29**2-1e-13
    np.testing.assert_allclose(decode(n,blocks),reference(n),atol=2e-13)


def test_perfect_classical_readout_can_have_rank_one():
    trial = anchor.decoder(4,copy=True)
    for lam,b in anchor.fourier_blocks(4).items():
        amplitudes = np.einsum('pzg,ijg->pizj',trial[lam],b)
        born = np.linalg.norm(amplitudes,axis=(2,3))**2/len(b)
        np.testing.assert_allclose(born,np.eye(len(b)),atol=2e-14)
        assert np.linalg.matrix_rank(anchor.comparison(trial,lam,b),tol=1.e-10) == 1


@pytest.mark.parametrize("n", [3, 4])
def test_complex_conjugate_mixture_repairs_symmetric_left_rotation(n):
    rng = np.random.default_rng(284)
    sectors = anchor.fourier_blocks(n)
    trial = {}
    width = 1.2
    for lam, b in sectors.items():
        d = len(b)
        basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
        angles = np.linspace(0, width, d) + rng.normal()
        rotation = (basis*np.exp(1j*angles)) @ basis.T
        passive = np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))[0]
        v = np.einsum("pi,zj,ijg->pzg", rotation, passive, b)
        banks = np.zeros((d, 2*max(map(len,sectors.values())), b.shape[-1]), complex)
        banks[:, :d] = v/np.sqrt(2)
        banks[:, d:2*d] = v.conj()/np.sqrt(2)
        trial[lam] = banks
        h = anchor.comparison(trial, lam, b)
        np.testing.assert_allclose(h, h.conj().T, atol=2e-14)
        assert np.linalg.eigvalsh(h)[0] >= np.cos(width)-1.e-13
    result, _ = anchor.one_sided(n, trial)
    np.testing.assert_allclose(decode(n,result), reference(n), atol=3e-13)
