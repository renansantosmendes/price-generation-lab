"""Run the full QuantGAN pipeline: load data, train, generate, and evaluate."""

import numpy as np
import pandas as pd

from quantgan import (
    QuantGAN,
    QuantGANConfig,
    compute_log_returns,
    evaluate_distribution,
    load_prices,
    plot_distribution_diagnostics,
    plot_grid_original_plus_each_synthetic,
    reconstruct_prices,
    test_temporal_dynamics,
)


TICKER = "PETR4.SA"
prices = load_prices(TICKER, period="5y", price_col="Close")
log_returns = compute_log_returns(prices)
print(f"Ticker: {TICKER} | prices: {len(prices)} | log-returns: {len(log_returns)}")

config = QuantGANConfig(
    seq_len=127,
    noise_dim=3,
    hidden_channels=32,
    num_layers_gen=7,
    num_layers_disc=6,
    batch_size=32,
    n_critic=5,
    gp_weight=10.0,
    lr=2e-4,
    n_epochs=200,   # increase for real training runs (e.g. 500-2000)
)
quantgan = QuantGAN(config=config)
quantgan.fit(log_returns, verbose_every=20)
quantgan.plot_training_history()

HORIZON = 252
N_PATHS = 20

synthetic_returns = quantgan.generate(n_paths=N_PATHS, horizon=HORIZON)
print(f"Synthetic returns shape: {synthetic_returns.shape}  (n_paths, horizon)")

initial_price = float(prices.iloc[-1])
synthetic_prices = np.array(
    [reconstruct_prices(synthetic_returns[i], initial_price) for i in range(N_PATHS)]
)
future_dates = pd.bdate_range(start=prices.index[-1], periods=HORIZON + 1, freq="B")[1:]

plot_grid_original_plus_each_synthetic(
    prices, synthetic_prices, future_dates, n_cols=4, save_prefix=None
)


evaluation_table = pd.DataFrame(
    [
        evaluate_distribution(log_returns.values, "real"),
        evaluate_distribution(synthetic_returns.flatten(), "synthetic (QuantGAN)"),
    ]
).set_index("series")

print(evaluation_table[
    ["n", "mean", "std", "skewness", "excess_kurtosis", "jarque_bera_pvalue", "rejects_normality_5pct"]
].round(4))

print("\nTemporal dynamics (volatility clustering):")
print("Real:     ", test_temporal_dynamics(log_returns.values))
print("Synthetic:", test_temporal_dynamics(synthetic_returns.flatten()))


plot_distribution_diagnostics(log_returns.values, synthetic_returns)
