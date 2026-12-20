"""Independent generator tests for the streaming mixed spin transform."""
import numpy as np
import pytest
from scipy.linalg import block_diag

from experiments.mixed_spin import shifted_ops, young_generator
from experiments.spin_phase import gamma
from experiments.two_row_converter import converter, local_check, targets


@pytest.mark.parametrize("gap", [1, 2, 3, 4, 5, 13, 97, 10001])
@pytest.mark.parametrize("b", [0, 1, 2, 5, 107, 100000])
def test_all_local_two_step_paths(gap, b):
    for total in range(min(3, (gap+2)//2)+1):
        f, source, target = local_check(b+gap, b, total)
        np.testing.assert_allclose(f.conj().T @ f, np.eye(len(f)), atol=2e-12)
        np.testing.assert_allclose(f @ source, target @ f, atol=2e-12)


@pytest.mark.parametrize("n", [2, 4, 6, 8])
def test_dense_prefix_converter(n):
    axes = gamma(n)
    for b in range(n//2+1):
        shape = (n-b, b) if b else (n,)
        f = converter(shape)
        np.testing.assert_allclose(f.conj().T @ f, np.eye(len(f)), atol=3e-12)
        for i in range(n-1):
            basic = (axes[i+1]-axes[i])/np.sqrt(2)
            source = np.kron(young_generator(shape, i+1), basic)
            target = block_diag(*(shifted_ops(t)[i] for t in targets(shape)))
            np.testing.assert_allclose(f @ source, target @ f, atol=3e-12)
