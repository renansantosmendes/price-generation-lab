"""Lambert W x Gaussian transform for heavy-tailed return data."""

import numpy as np
from scipy import stats


class LambertWGaussianizer:
    """Lambert W x Gaussian transform for heavy-tailed data.

    Removes excess kurtosis from a heavy-tailed variable so that a neural
    network trained on the transformed data effectively "sees" an
    approximately Gaussian input. Generated samples are mapped back to
    heavy-tailed space with `inverse_transform`, restoring realistic fat
    tails in the final synthetic returns.

    This implements the delta (heavy-tail) variant of Goerg's (2011)
    Lambert W x F transform, with `delta` estimated by matching the sample
    excess kurtosis via a simple 1-D grid search (a lightweight stand-in for
    the full IGMM optimization from the original paper).

    Attributes:
        mu: Estimated location parameter (mean of the underlying Gaussian).
        sigma: Estimated scale parameter (std of the underlying Gaussian).
        delta: Estimated tail parameter (0 = no transform / Gaussian already).
    """

    def __init__(self) -> None:
        self.mu: float = 0.0
        self.sigma: float = 1.0
        self.delta: float = 0.0

    @staticmethod
    def _w_delta(z: np.ndarray, delta: float) -> np.ndarray:
        """Forward heavy-tail Lambert W transform: z -> z * exp(delta/2 * z^2)."""
        if delta <= 1e-6:
            return z
        return z * np.exp(0.5 * delta * z ** 2)

    @staticmethod
    def _w_delta_inverse(y: np.ndarray, delta: float) -> np.ndarray:
        """Inverse heavy-tail Lambert W transform via the Lambert W_0 branch."""
        if delta <= 1e-6:
            return y
        from scipy.special import lambertw
        return np.sign(y) * np.sqrt(np.real(lambertw(delta * y ** 2)) / delta)

    def fit(self, x: np.ndarray) -> "LambertWGaussianizer":
        """Estimate mu, sigma, delta from data via a small grid search on delta.

        Args:
            x: 1-D array of observed (heavy-tailed) data, e.g. log-returns.

        Returns:
            self, with `mu`, `sigma`, `delta` populated.
        """
        x = np.asarray(x, dtype=np.float64).flatten()
        target_kurtosis = 0.0  # we want the Gaussianized series to have ~0 excess kurtosis

        best_delta, best_err = 0.0, np.inf
        for delta in np.linspace(0.0, 0.6, 61):
            mu, sigma = x.mean(), x.std()
            z = (x - mu) / sigma
            u = self._w_delta_inverse(z, delta)
            err = abs(stats.kurtosis(u) - target_kurtosis)
            if err < best_err:
                best_err, best_delta = err, delta

        self.mu, self.sigma = float(x.mean()), float(x.std())
        self.delta = float(best_delta)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Map heavy-tailed data to the approximately-Gaussian space."""
        x = np.asarray(x, dtype=np.float64).flatten()
        z = (x - self.mu) / self.sigma
        return self._w_delta_inverse(z, self.delta)

    def inverse_transform(self, u: np.ndarray) -> np.ndarray:
        """Map approximately-Gaussian data back to heavy-tailed space."""
        u = np.asarray(u, dtype=np.float64)
        z = self._w_delta(u, self.delta)
        return z * self.sigma + self.mu
