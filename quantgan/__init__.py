"""QuantGAN: Deep Generation of Financial Time Series.

PyTorch implementation of a QuantGAN-style generative model for log-return
time series (Wiese et al., 2020 -- "Quant GANs: deep generation of financial
time series"), built as the deep-learning counterpart to the GARCH baseline.

Pipeline:
    1. Load real prices (yfinance) and compute log-returns
    2. Gaussianize returns with a Lambert W x Gaussian transform (handles the
       heavy tails so the network trains on an approximately Gaussian input)
    3. Train a Temporal Convolutional Network (TCN) Generator and Discriminator
       with the WGAN-GP objective (Wasserstein GAN + gradient penalty)
    4. Generate synthetic return paths, invert the Gaussianization, and
       reconstruct synthetic price paths
    5. Evaluate the same stylized facts used for the GARCH baseline
       (skewness, kurtosis, normality tests, volatility clustering) so the
       two models can be compared on equal footing
"""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from .data import load_prices, compute_log_returns
from .gaussianize import LambertWGaussianizer
from .dataset import ReturnWindowDataset
from .tcn import Chomp1d, TemporalBlock, TemporalConvNet
from .models import Generator, Discriminator
from .training import gradient_penalty, QuantGANConfig, QuantGAN
from .evaluation import reconstruct_prices, evaluate_distribution, test_temporal_dynamics
from .plotting import plot_grid_original_plus_each_synthetic, plot_distribution_diagnostics

__all__ = [
    "DEVICE",
    "load_prices",
    "compute_log_returns",
    "LambertWGaussianizer",
    "ReturnWindowDataset",
    "Chomp1d",
    "TemporalBlock",
    "TemporalConvNet",
    "Generator",
    "Discriminator",
    "gradient_penalty",
    "QuantGANConfig",
    "QuantGAN",
    "reconstruct_prices",
    "evaluate_distribution",
    "test_temporal_dynamics",
    "plot_grid_original_plus_each_synthetic",
    "plot_distribution_diagnostics",
]
