"""Generator and Discriminator networks for the QuantGAN (TCN-based)."""

import torch
import torch.nn as nn

from .tcn import TemporalConvNet


class Generator(nn.Module):
    """TCN-based generator: maps a noise sequence to a synthetic return sequence.

    Input noise has one value per time step (not a single latent vector),
    following Quant GANs: causal convolutions ensure that the return
    generated at time t only depends on noise up to time t, preserving a
    valid temporal (non-anticipative) generative process.
    """

    def __init__(
        self,
        noise_dim: int = 3,
        hidden_channels: int = 32,
        num_layers: int = 6,
        kernel_size: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        channels = [hidden_channels] * (num_layers - 1) + [1]
        self.tcn = TemporalConvNet(noise_dim, channels, kernel_size=kernel_size, dropout=dropout)

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        """
        Args:
            noise: Tensor of shape (batch, seq_len, noise_dim).

        Returns:
            Tensor of shape (batch, seq_len, 1) of synthetic (Gaussianized) returns.
        """
        x = noise.transpose(1, 2)          # (batch, noise_dim, seq_len)
        out = self.tcn(x)                  # (batch, 1, seq_len)
        return out.transpose(1, 2)         # (batch, seq_len, 1)

    def sample_noise(self, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        """Draw i.i.d. standard normal noise, one vector per time step.

        Args:
            batch_size: Number of sequences to sample.
            seq_len: Sequence length.
            device: Torch device to place the tensor on.

        Returns:
            Tensor of shape (batch_size, seq_len, noise_dim).
        """
        return torch.randn(batch_size, seq_len, self.noise_dim, device=device)


class Discriminator(nn.Module):
    """TCN-based critic (WGAN discriminator, no sigmoid) for return sequences."""

    def __init__(
        self,
        hidden_channels: int = 32,
        num_layers: int = 6,
        kernel_size: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        channels = [hidden_channels] * num_layers
        self.tcn = TemporalConvNet(1, channels, kernel_size=kernel_size, dropout=dropout)
        self.head = nn.Linear(channels[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, seq_len, 1) -- real or generated returns.

        Returns:
            Tensor of shape (batch,) with the (unbounded) critic score per sequence.
        """
        h = self.tcn(x.transpose(1, 2))     # (batch, hidden_channels, seq_len)
        h_last = h[:, :, -1]                # pool the last time step (causal net -> sees full history)
        return self.head(h_last).squeeze(-1)
