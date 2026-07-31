import numpy as np

from quantgan.evaluation import evaluate_distribution, reconstruct_prices
from quantgan.evaluation import test_temporal_dynamics as compute_temporal_dynamics


def test_reconstruct_prices_from_zero_returns_is_flat():
    log_returns = np.zeros(5)

    prices = reconstruct_prices(log_returns, initial_price=100.0)

    np.testing.assert_allclose(prices, [100.0] * 5)


def test_reconstruct_prices_matches_manual_cumulative_product():
    log_returns = np.array([0.01, -0.02, 0.03])
    initial_price = 50.0

    prices = reconstruct_prices(log_returns, initial_price)

    expected = initial_price * np.exp(np.cumsum(log_returns))
    np.testing.assert_allclose(prices, expected)


def test_evaluate_distribution_returns_expected_keys():
    rng = np.random.default_rng(0)
    returns = rng.normal(size=500)

    result = evaluate_distribution(returns, name="sample")

    assert result["series"] == "sample"
    assert result["n"] == 500
    expected_keys = {
        "series", "n", "mean", "std", "skewness", "excess_kurtosis",
        "jarque_bera_pvalue", "shapiro_pvalue", "ks_pvalue", "rejects_normality_5pct",
    }
    assert expected_keys.issubset(result.keys())


def test_evaluate_distribution_does_not_reject_normal_data():
    rng = np.random.default_rng(0)
    returns = rng.normal(size=2000)

    result = evaluate_distribution(returns)

    assert result["rejects_normality_5pct"] is False


def test_temporal_dynamics_detects_volatility_clustering():
    rng = np.random.default_rng(0)
    n = 2000
    vol = np.ones(n)
    for t in range(1, n):
        vol[t] = 0.9 * vol[t - 1] + 0.1 * abs(rng.normal())
    returns = vol * rng.normal(size=n)  # GARCH-like clustered volatility

    result = compute_temporal_dynamics(returns, lags=10)

    assert result["has_volatility_clustering"] is True
    assert set(result.keys()) == {
        "lb_levels_pvalue", "lb_squared_pvalue",
        "has_volatility_clustering", "returns_without_linear_autocorr",
    }
