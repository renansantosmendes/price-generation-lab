import numpy as np
import pandas as pd

from quantgan.plotting import plot_distribution_diagnostics, plot_grid_original_plus_each_synthetic


def test_plot_grid_original_plus_each_synthetic_runs_without_error():
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    prices = pd.Series(np.linspace(100, 110, len(dates)), index=dates)

    future_dates = pd.bdate_range(start=dates[-1], periods=6, freq="B")[1:]
    synthetic_prices = np.tile(np.linspace(110, 120, len(future_dates)), (3, 1))

    plot_grid_original_plus_each_synthetic(prices, synthetic_prices, future_dates, n_cols=2)


def test_plot_distribution_diagnostics_runs_without_error():
    rng = np.random.default_rng(0)
    real_returns = rng.normal(size=200)
    synthetic_returns = rng.normal(size=(4, 200))

    plot_distribution_diagnostics(real_returns, synthetic_returns)
