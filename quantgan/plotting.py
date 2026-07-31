"""Plots for synthetic price paths and distribution diagnostics."""

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

plt.rcParams["figure.figsize"] = (12, 5)
logger = logging.getLogger(__name__)


def plot_grid_original_plus_each_synthetic(
    prices: pd.Series,
    synthetic_prices: np.ndarray,
    future_dates: pd.DatetimeIndex,
    n_cols: int = 4,
    save_prefix: Optional[str] = None,
) -> None:
    """Plot one panel per synthetic path, each showing the original history
    connected to that specific generated continuation.

    Args:
        prices: Original (real) price series.
        synthetic_prices: Array of shape (n_paths, horizon) of synthetic price paths.
        future_dates: Dates corresponding to the synthetic horizon.
        n_cols: Number of columns in the subplot grid.
        save_prefix: If given, also saves each panel individually as
            '{save_prefix}_{i:02d}.png'.
    """
    logger.info(
        "plot_grid_original_plus_each_synthetic(): building grid for %d synthetic paths",
        synthetic_prices.shape[0],
    )
    n_series = synthetic_prices.shape[0]
    n_rows = math.ceil(n_series / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows), squeeze=False)

    for i in range(n_series):
        ax = axes[i // n_cols][i % n_cols]
        ax.plot(prices.index, prices.values, color="black", linewidth=1.2, label="Original")

        x_link = [prices.index[-1], future_dates[0]]
        y_link = [prices.values[-1], synthetic_prices[i, 0]]
        ax.plot(x_link, y_link, color="tab:blue", linewidth=1.2)
        ax.plot(future_dates, synthetic_prices[i], color="tab:blue", linewidth=1.4, label="QuantGAN")

        ax.axvline(prices.index[-1], color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"Synthetic scenario {i + 1}")
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30)

        if save_prefix:
            fig_i, ax_i = plt.subplots(figsize=(9, 4.5))
            ax_i.plot(prices.index, prices.values, color="black", linewidth=1.2, label="Original")
            ax_i.plot(x_link, y_link, color="tab:blue", linewidth=1.2)
            ax_i.plot(future_dates, synthetic_prices[i], color="tab:blue", linewidth=1.4, label="QuantGAN")
            ax_i.axvline(prices.index[-1], color="gray", linestyle="--", linewidth=0.8)
            ax_i.set_title(f"Original + synthetic scenario {i + 1}")
            ax_i.legend()
            plt.tight_layout()
            fig_i.savefig(f"{save_prefix}_{i + 1:02d}.png", dpi=110)
            plt.close(fig_i)

    for j in range(n_series, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    plt.tight_layout()
    logger.info("plot_grid_original_plus_each_synthetic(): calling plt.show() (blocks if a GUI backend is active)")
    plt.show()
    logger.info("plot_grid_original_plus_each_synthetic(): done")


def plot_distribution_diagnostics(real_returns: np.ndarray, synthetic_returns: np.ndarray) -> None:
    """Plot histogram overlay and QQ-plots comparing real vs. synthetic returns."""
    logger.info("plot_distribution_diagnostics(): building histogram + QQ-plots")
    sim_flat = np.asarray(synthetic_returns).flatten()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].hist(real_returns, bins=60, density=True, alpha=0.5, label="Real")
    axes[0].hist(sim_flat, bins=60, density=True, alpha=0.5, label="Synthetic (QuantGAN)")
    axes[0].set_title("Log-return distribution")
    axes[0].legend()

    stats.probplot(real_returns, dist="norm", plot=axes[1])
    axes[1].set_title("QQ-plot: Real vs Normal")

    stats.probplot(sim_flat, dist="norm", plot=axes[2])
    axes[2].set_title("QQ-plot: Synthetic vs Normal")

    plt.tight_layout()
    logger.info("plot_distribution_diagnostics(): calling plt.show() (blocks if a GUI backend is active)")
    plt.show()
    logger.info("plot_distribution_diagnostics(): done")
