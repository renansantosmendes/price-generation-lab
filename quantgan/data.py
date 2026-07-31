"""Loading real price series and computing log-returns."""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def load_prices(
    ticker: str = "PETR4.SA",
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
    price_col: str = "Close",
) -> pd.Series:
    """Download a real price series from Yahoo Finance.

    Args:
        ticker: Asset ticker (e.g. 'PETR4.SA', 'AAPL', 'BTC-USD').
        period: Lookback window used when `start`/`end` are not given
            (e.g. '1y', '5y', 'max').
        start: Start date 'YYYY-MM-DD'. Overrides `period` if provided.
        end: End date 'YYYY-MM-DD'.
        price_col: Which price column to use ('Close' or 'Adj Close').

    Returns:
        A pandas Series of prices indexed by date.

    Raises:
        ValueError: If yfinance returns no data for the given ticker.
    """
    logger.info(
        "load_prices(): downloading ticker=%s start=%s end=%s period=%s from yfinance...",
        ticker, start, end, period,
    )
    if start is not None or end is not None:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    else:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    prices = df[price_col].dropna()
    prices.name = "price"
    prices.index.name = "date"
    logger.info(
        "load_prices(): got %d rows for %s (%s -> %s)",
        len(prices), ticker, prices.index[0].date(), prices.index[-1].date(),
    )
    return prices


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute simple (unscaled) log-returns: r_t = ln(P_t / P_{t-1}).

    Args:
        prices: Series of prices.

    Returns:
        Series of log-returns (same units as ln, i.e. NOT multiplied by 100).
    """
    log_ret = np.log(prices / prices.shift(1)).dropna()
    log_ret.name = "log_return"
    logger.info("compute_log_returns(): computed %d log-returns", len(log_ret))
    return log_ret
