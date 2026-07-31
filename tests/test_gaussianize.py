import numpy as np
import pytest
from scipy import stats

from quantgan.gaussianize import LambertWGaussianizer


def test_fit_estimates_mu_and_sigma_from_data():
    rng = np.random.default_rng(42)
    x = rng.normal(loc=2.0, scale=3.0, size=5000)

    gaussianizer = LambertWGaussianizer().fit(x)

    assert gaussianizer.mu == pytest.approx(x.mean())
    assert gaussianizer.sigma == pytest.approx(x.std())
    assert gaussianizer.delta >= 0.0


def test_transform_inverse_transform_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.standard_t(df=3, size=2000)  # heavy-tailed sample

    gaussianizer = LambertWGaussianizer().fit(x)
    transformed = gaussianizer.transform(x)
    reconstructed = gaussianizer.inverse_transform(transformed)

    np.testing.assert_allclose(reconstructed, x, atol=1e-6)


def test_transform_reduces_excess_kurtosis_of_heavy_tailed_data():
    rng = np.random.default_rng(1)
    x = rng.standard_t(df=3, size=5000)  # heavy tails -> high excess kurtosis

    gaussianizer = LambertWGaussianizer().fit(x)
    transformed = gaussianizer.transform(x)

    assert abs(stats.kurtosis(transformed)) < abs(stats.kurtosis(x))


def test_no_transform_is_identity_when_delta_is_zero():
    gaussianizer = LambertWGaussianizer()
    gaussianizer.mu, gaussianizer.sigma, gaussianizer.delta = 0.0, 1.0, 0.0

    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    np.testing.assert_allclose(gaussianizer.transform(x), x)
    np.testing.assert_allclose(gaussianizer.inverse_transform(x), x)
