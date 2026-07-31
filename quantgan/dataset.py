"""Sliding-window dataset over a Gaussianized return series."""

import numpy as np
import torch
from torch.utils.data import Dataset


class ReturnWindowDataset(Dataset):
    """Sliding-window dataset over a 1-D return series.

    Each item is a contiguous window of length `seq_len`, shaped
    (seq_len, 1), used as real samples for the discriminator.
    """

    def __init__(self, series: np.ndarray, seq_len: int) -> None:
        """
        Args:
            series: 1-D array of (Gaussianized) returns.
            seq_len: Length of each training window.
        """
        self.series = np.asarray(series, dtype=np.float32).flatten()
        self.seq_len = seq_len
        self.n_windows = max(len(self.series) - seq_len + 1, 0)
        if self.n_windows == 0:
            raise ValueError("Series shorter than seq_len; reduce seq_len or provide more data.")

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> torch.Tensor:
        window = self.series[idx: idx + self.seq_len]
        return torch.from_numpy(window).unsqueeze(-1)  # (seq_len, 1)
