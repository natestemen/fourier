"""Check finite-speed transport without using Fourier matrices in the ODE."""
import numpy as np
import pytest

from experiments import frame_geometric as frame


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 1), (3, 2, 1), (4, 3, 1)])
@pytest.mark.parametrize("g", [.14, .47])
def test_local_channels(shape, g):
    reference = frame.predicted_local(shape, g)
    np.testing.assert_allclose(frame.local(shape, g), reference, rtol=0., atol=2.e-8)
    np.testing.assert_allclose(frame.hypergeometric_local(shape, g), reference,
                               rtol=0., atol=2.e-12)


@pytest.mark.parametrize("n,g", [(2, .71), (3, .23), (4, .31)])
def test_regularized_two_sweeps(n, g):
    np.testing.assert_allclose(frame.scattering(n, g), frame.predicted(n, g),
                               rtol=0., atol=2.e-8)


def test_gamma_phase_uses_only_pair_differences():
    for shape in frame.hecke.shapes(7):
        for path in frame.tableaux(shape):
            for g in (.25, 3.):
                assert abs(frame.path_phase(path, g) - frame.pair_phase(path, g)) < 1.e-12
