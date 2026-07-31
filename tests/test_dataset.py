import numpy as np
import pytest
import torch

from quantgan.dataset import ReturnWindowDataset


def test_number_of_windows():
    series = np.arange(10, dtype=np.float32)
    dataset = ReturnWindowDataset(series, seq_len=4)

    assert len(dataset) == 10 - 4 + 1


def test_getitem_returns_contiguous_window_with_shape():
    series = np.arange(10, dtype=np.float32)
    dataset = ReturnWindowDataset(series, seq_len=4)

    window = dataset[2]

    assert isinstance(window, torch.Tensor)
    assert window.shape == (4, 1)
    np.testing.assert_allclose(window.squeeze(-1).numpy(), [2.0, 3.0, 4.0, 5.0])


def test_raises_when_series_shorter_than_seq_len():
    series = np.arange(3, dtype=np.float32)

    with pytest.raises(ValueError, match="shorter than seq_len"):
        ReturnWindowDataset(series, seq_len=10)
