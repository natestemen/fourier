"""Highest-frame norms, both spin parities and all coherent Bell corrections."""
from math import sqrt

import numpy as np
import pytest

from experiments.higher_carry import Local
from experiments.mixed_spin import shifted_dimension, shifted_words
from experiments.shifted_readout import Highest, dimension_ratio, leading_squared, predecessor
from experiments.spin_phase import gamma


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)


@pytest.mark.parametrize("shape", [(3, 1), (4, 2), (3, 2, 1), (7, 5, 3, 1)])
def test_analytic_leading_amplitude_against_independent_pbw_gram(shape):
    axes = gamma(len(shape)+2)
    for t, x in enumerate(shape):
        old = predecessor(shape, t)
        if t+1 < len(shape) and old[t] <= old[t+1]:
            continue
        top = Local(old, list(axes[:len(shape)]), axes[-1])
        column = top.highest(t)
        element = top.inner({(t, ()): top.eye}, column)
        close(element.conj().T @ element, top.eye*leading_squared(old, t))
        support = tuple(y for y in old if y)
        close(dimension_ratio(shape, t), shifted_dimension(support)/shifted_dimension(shape))


@pytest.mark.parametrize("shape,lower", [
    ((3, 1), False), ((3, 1), True), ((4, 2), True), ((4, 2), False),
])
def test_exact_gauge_on_all_two_row_paths(shape, lower):
    model = Highest(sum(shape))
    paths = shifted_words(shape)
    y = model.isometry(shape, lower)
    dnew = 2**(len(shape)-1)
    for path in paths:
        t = path[-1][0]
        old = predecessor(shape, t)
        dold = 2**(sum(x > 0 for x in old)-1)
        gold = len(shifted_words(tuple(x for x in old if x)))
        expected = sqrt(leading_squared(old, t)*gold*dnew/(2*len(paths)*dold))
        # Selected last-color map is c_t times the rotor with its actual phase.
        f = model.frame(shape, path)
        g = model.frame(old, path[:-1])
        close(model.append(shape, t).conj().T @ f,
              sqrt(leading_squared(old, t))*g @ model.rotor(path))
        # Project on the LEFT in the raw split, remove the final spin bit,
        # and evaluate only after carrying out the old Bell projection.
        terms = model.split(shape, path, y, lower)
        actual = sqrt(gold/dold)*sum(a @ g @ b for a, b in terms)
        close(actual, expected*y @ f)
        # Check the norm in the compact encoding independently of evaluation.
        gram = sum(np.vdot(a, c)*b.conj().T @ d/model.d
                   for a, b in terms for c, d in terms)
        close(gram, expected**2*model.eye)
