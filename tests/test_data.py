import numpy as np
import pandas as pd
import pytest

from quantgan.data import compute_log_returns, load_prices


def test_compute_log_returns_matches_manual_formula():
    prices = pd.Series([100.0, 110.0, 99.0, 99.0], index=pd.date_range("2024-01-01", periods=4))

    log_returns = compute_log_returns(prices)

    expected = np.log(prices / prices.shift(1)).dropna()
    assert list(log_returns.index) == list(expected.index)
    np.testing.assert_allclose(log_returns.values, expected.values)


def test_compute_log_returns_drops_first_value():
    prices = pd.Series([100.0, 105.0, 110.0], index=pd.date_range("2024-01-01", periods=3))

    log_returns = compute_log_returns(prices)

    assert len(log_returns) == len(prices) - 1


def test_load_prices_raises_on_empty_download(mocker):
    mocker.patch("quantgan.data.yf.download", return_value=pd.DataFrame())

    with pytest.raises(ValueError, match="No data returned"):
        load_prices("FAKE.SA")


def test_load_prices_flattens_multiindex_columns(mocker):
    dates = pd.date_range("2024-01-01", periods=3)
    columns = pd.MultiIndex.from_product([["Close", "Open"], ["FAKE.SA"]])
    df = pd.DataFrame(
        [[10.0, 9.0], [11.0, 10.0], [12.0, 11.0]],
        index=dates,
        columns=columns,
    )
    mocker.patch("quantgan.data.yf.download", return_value=df)

    prices = load_prices("FAKE.SA", price_col="Close")

    assert prices.name == "price"
    assert prices.index.name == "date"
    np.testing.assert_allclose(prices.values, [10.0, 11.0, 12.0])
