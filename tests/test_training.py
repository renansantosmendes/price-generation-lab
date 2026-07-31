import numpy as np
import pandas as pd
import torch

from quantgan.models import Discriminator, Generator
from quantgan.training import QuantGAN, QuantGANConfig, gradient_penalty


def _tiny_config() -> QuantGANConfig:
    return QuantGANConfig(
        seq_len=8,
        noise_dim=2,
        hidden_channels=4,
        num_layers_gen=2,
        num_layers_disc=2,
        batch_size=4,
        n_critic=1,
        gp_weight=10.0,
        lr=1e-3,
        n_epochs=1,
    )


def _fake_log_returns(n: int = 60) -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(scale=0.01, size=n))


def test_gradient_penalty_is_nonnegative_scalar():
    disc = Discriminator(hidden_channels=4, num_layers=2)
    real = torch.randn(4, 8, 1)
    fake = torch.randn(4, 8, 1)

    gp = gradient_penalty(disc, real, fake, device=torch.device("cpu"))

    assert gp.dim() == 0
    assert gp.item() >= 0.0


def test_quantgan_config_defaults():
    config = QuantGANConfig()

    assert config.seq_len == 127
    assert config.noise_dim == 3
    assert config.n_critic == 5


def test_quantgan_fit_updates_history_and_runs_on_cpu():
    gan = QuantGAN(config=_tiny_config(), device=torch.device("cpu"))

    gan.fit(_fake_log_returns(), verbose_every=0)

    assert len(gan.history["d_loss"]) == 1
    assert len(gan.history["g_loss"]) == 1
    assert all(np.isfinite(v) for v in gan.history["d_loss"])
    assert all(np.isfinite(v) for v in gan.history["g_loss"])


def test_quantgan_generate_shape_after_fit():
    gan = QuantGAN(config=_tiny_config(), device=torch.device("cpu"))
    gan.fit(_fake_log_returns(), verbose_every=0)

    paths = gan.generate(n_paths=3, horizon=8)

    assert paths.shape == (3, 8)
