"""WGAN-GP training loop and configuration for the QuantGAN."""

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from .dataset import ReturnWindowDataset
from .gaussianize import LambertWGaussianizer
from .models import Discriminator, Generator

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger = logging.getLogger(__name__)


def gradient_penalty(
    discriminator: Discriminator,
    real: torch.Tensor,
    fake: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute the WGAN-GP gradient penalty term.

    Args:
        discriminator: The critic network.
        real: Real samples, shape (batch, seq_len, 1).
        fake: Generated samples, shape (batch, seq_len, 1).
        device: Torch device.

    Returns:
        Scalar tensor with the gradient penalty.
    """
    batch_size = real.size(0)
    eps = torch.rand(batch_size, 1, 1, device=device)
    interpolated = (eps * real + (1 - eps) * fake).requires_grad_(True)
    scores = discriminator(interpolated)

    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
    )[0]
    grads = grads.view(batch_size, -1)
    penalty = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
    return penalty


@dataclass
class QuantGANConfig:
    """Hyperparameters for training the QuantGAN.

    Attributes:
        seq_len: Length of training windows (and of generated sequences).
        noise_dim: Dimensionality of the per-time-step generator noise.
        hidden_channels: Channel width of the TCN hidden layers.
        num_layers_gen: Number of TCN layers in the generator.
        num_layers_disc: Number of TCN layers in the discriminator.
        kernel_size: Convolution kernel size.
        batch_size: Training batch size.
        n_critic: Discriminator updates per generator update (WGAN-GP default: 5).
        gp_weight: Weight of the gradient-penalty term.
        lr: Learning rate (Adam) for both networks.
        n_epochs: Number of passes over the dataset.
    """

    seq_len: int = 127
    noise_dim: int = 3
    hidden_channels: int = 32
    num_layers_gen: int = 7
    num_layers_disc: int = 6
    kernel_size: int = 4
    batch_size: int = 32
    n_critic: int = 5
    gp_weight: float = 10.0
    lr: float = 2e-4
    n_epochs: int = 200


class QuantGAN:
    """End-to-end QuantGAN wrapper: preprocessing, training, and generation.

    Wraps the Lambert W Gaussianizer, Generator and Discriminator, and the
    WGAN-GP training loop into a single object with a scikit-learn-like
    `fit` / `generate` interface.
    """

    def __init__(self, config: Optional[QuantGANConfig] = None, device: Optional[torch.device] = None) -> None:
        self.config = config or QuantGANConfig()
        self.device = device or DEVICE
        self.gaussianizer = LambertWGaussianizer()

        self.generator = Generator(
            noise_dim=self.config.noise_dim,
            hidden_channels=self.config.hidden_channels,
            num_layers=self.config.num_layers_gen,
            kernel_size=self.config.kernel_size,
        ).to(self.device)

        self.discriminator = Discriminator(
            hidden_channels=self.config.hidden_channels,
            num_layers=self.config.num_layers_disc,
            kernel_size=self.config.kernel_size,
        ).to(self.device)

        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=self.config.lr, betas=(0.5, 0.9))
        self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=self.config.lr, betas=(0.5, 0.9))
        self.history: dict[str, list[float]] = {"d_loss": [], "g_loss": []}

        logger.info("QuantGAN initialized on device=%s | config=%s", self.device, self.config)

    def fit(self, log_returns: pd.Series, verbose_every: int = 20) -> "QuantGAN":
        """Fit the Gaussianizer and train the GAN on a real log-return series.

        Args:
            log_returns: Series of real (unscaled) log-returns.
            verbose_every: Print training progress every N epochs.

        Returns:
            self, with trained `generator` / `discriminator` weights.
        """
        cfg = self.config
        logger.info("fit(): starting Gaussianizer fit on %d log-returns", len(log_returns))
        raw = log_returns.values.astype(np.float64)
        self.gaussianizer.fit(raw)
        logger.info(
            "fit(): Gaussianizer fitted (mu=%.6f, sigma=%.6f, delta=%.4f)",
            self.gaussianizer.mu, self.gaussianizer.sigma, self.gaussianizer.delta,
        )
        gaussianized = self.gaussianizer.transform(raw)

        dataset = ReturnWindowDataset(gaussianized, seq_len=cfg.seq_len)
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
        n_batches = len(loader)
        logger.info(
            "fit(): dataset has %d windows -> %d batches/epoch (batch_size=%d, n_critic=%d) | training on %s for %d epochs",
            len(dataset), n_batches, cfg.batch_size, cfg.n_critic, self.device, cfg.n_epochs,
        )
        if n_batches == 0:
            raise ValueError("DataLoader produced 0 batches; batch_size may be larger than the dataset.")

        train_start = time.perf_counter()
        for epoch in range(cfg.n_epochs):
            epoch_start = time.perf_counter()
            d_losses, g_losses = [], []
            for batch_idx, real_batch in enumerate(loader):
                logger.debug("epoch %d batch %d/%d", epoch + 1, batch_idx + 1, n_batches)
                real_batch = real_batch.to(self.device)
                batch_size = real_batch.size(0)

                # --- discriminator (critic) updates ---
                for _ in range(cfg.n_critic):
                    noise = self.generator.sample_noise(batch_size, cfg.seq_len, self.device)
                    fake_batch = self.generator(noise).detach()

                    d_real = self.discriminator(real_batch)
                    d_fake = self.discriminator(fake_batch)
                    gp = gradient_penalty(self.discriminator, real_batch, fake_batch, self.device)

                    d_loss = d_fake.mean() - d_real.mean() + cfg.gp_weight * gp

                    self.opt_d.zero_grad()
                    d_loss.backward()
                    self.opt_d.step()
                    d_losses.append(d_loss.item())

                # --- generator update ---
                noise = self.generator.sample_noise(batch_size, cfg.seq_len, self.device)
                fake_batch = self.generator(noise)
                g_loss = -self.discriminator(fake_batch).mean()

                self.opt_g.zero_grad()
                g_loss.backward()
                self.opt_g.step()
                g_losses.append(g_loss.item())

            self.history["d_loss"].append(float(np.mean(d_losses)))
            self.history["g_loss"].append(float(np.mean(g_losses)))
            epoch_secs = time.perf_counter() - epoch_start

            if verbose_every and (epoch + 1) % verbose_every == 0:
                logger.info(
                    "[epoch %4d/%d] d_loss=%.4f  g_loss=%.4f  (%.2fs/epoch)",
                    epoch + 1, cfg.n_epochs,
                    self.history["d_loss"][-1], self.history["g_loss"][-1],
                    epoch_secs,
                )
        logger.info("fit(): training finished in %.1fs", time.perf_counter() - train_start)
        return self

    @torch.no_grad()
    def generate(self, n_paths: int, horizon: int) -> np.ndarray:
        """Generate synthetic log-return paths using the trained generator.

        Args:
            n_paths: Number of independent synthetic paths to sample.
            horizon: Length of each generated path (time steps).

        Returns:
            Array of shape (n_paths, horizon) with synthetic log-returns
            (already inverse-Gaussianized, i.e. in the original return scale).
        """
        logger.info("generate(): sampling %d paths of length %d on %s", n_paths, horizon, self.device)
        self.generator.eval()
        noise = self.generator.sample_noise(n_paths, horizon, self.device)
        gaussianized_fake = self.generator(noise).squeeze(-1).cpu().numpy()  # (n_paths, horizon)
        self.generator.train()
        logger.info("generate(): forward pass done, inverting Gaussianization")

        real_scale = np.stack(
            [self.gaussianizer.inverse_transform(gaussianized_fake[i]) for i in range(n_paths)]
        )
        return real_scale

    def plot_training_history(self) -> None:
        """Plot the discriminator/generator loss curves over training."""
        logger.info("plot_training_history(): rendering figure (plt.show() may block if a GUI backend is active)")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(self.history["d_loss"], label="Discriminator (critic) loss")
        ax.plot(self.history["g_loss"], label="Generator loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("QuantGAN training history (WGAN-GP)")
        ax.legend()
        plt.tight_layout()
        plt.show()
        logger.info("plot_training_history(): done")
