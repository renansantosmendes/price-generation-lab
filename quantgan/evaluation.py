"""Price reconstruction and stylized-fact evaluation for synthetic returns."""

import logging

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

logger = logging.getLogger(__name__)


def reconstruct_prices(log_returns: np.ndarray, initial_price: float) -> np.ndarray:
    """Reconstruct a price path from a log-return path.

    Args:
        log_returns: 1-D array of log-returns (unscaled, i.e. ln(P_t/P_{t-1})).
        initial_price: Starting price for the reconstructed path.

    Returns:
        1-D array of reconstructed prices, same length as `log_returns`.
    """
    return initial_price * np.exp(np.cumsum(np.asarray(log_returns)))


def evaluate_distribution(returns: np.ndarray, name: str = "") -> dict:
    """Compute descriptive statistics and normality tests for a return series.

    Args:
        returns: 1-D (or flattenable) array of returns.
        name: Label used for the returned row (e.g. 'real', 'synthetic').

    Returns:
        Dictionary with mean, std, skewness, excess kurtosis, and
        Jarque-Bera / Shapiro / KS normality test p-values.
    """
    logger.info("evaluate_distribution(%s): computing stats over %d observations", name, len(returns))
    r = np.asarray(returns).flatten()
    mean, std = float(np.mean(r)), float(np.std(r))
    skewness = float(stats.skew(r))
    excess_kurtosis = float(stats.kurtosis(r))  # Fisher: 0 = Gaussian
    jb_stat, jb_p = stats.jarque_bera(r)
    ks_stat, ks_p = stats.kstest((r - mean) / std, "norm")
    sw_p = stats.shapiro(r)[1] if len(r) < 5000 else np.nan
    return {
        "series": name,
        "n": len(r),
        "mean": mean,
        "std": std,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "jarque_bera_pvalue": float(jb_p),
        "shapiro_pvalue": float(sw_p) if not np.isnan(sw_p) else np.nan,
        "ks_pvalue": float(ks_p),
        "rejects_normality_5pct": bool(jb_p < 0.05),
    }


def test_temporal_dynamics(returns: np.ndarray, lags: int = 10) -> dict:
    """Ljung-Box tests on returns (should be non-significant, i.i.d.-like)
    and on squared returns (should be significant -> volatility clustering).

    Args:
        returns: 1-D (or flattenable) array of returns.
        lags: Number of lags used in the Ljung-Box test.

    Returns:
        Dictionary with p-values and boolean interpretations.
    """
    logger.info("test_temporal_dynamics(): running Ljung-Box tests (lags=%d) over %d observations", lags, len(returns))
    r = np.asarray(returns).flatten()
    lb_levels = acorr_ljungbox(r, lags=[lags], return_df=True)
    lb_squared = acorr_ljungbox(r ** 2, lags=[lags], return_df=True)
    return {
        "lb_levels_pvalue": float(lb_levels["lb_pvalue"].values[0]),
        "lb_squared_pvalue": float(lb_squared["lb_pvalue"].values[0]),
        "has_volatility_clustering": bool(lb_squared["lb_pvalue"].values[0] < 0.05),
        "returns_without_linear_autocorr": bool(lb_levels["lb_pvalue"].values[0] > 0.05),
    }
