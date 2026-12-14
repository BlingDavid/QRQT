"""Abstract market data provider interface and concrete implementations.

Designed so researchers can start with free Yahoo Finance daily + intraday data
cached locally in Parquet, and swap in Polygon.io or Databento higher-frequency
bars/quotes without changing downstream signals or backtesting code.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MarketDataProvider(ABC):
    """Abstract base class for pluggable OHLCV and event data providers."""

    @abstractmethod
    def fetch_daily_bars(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Return dict[ticker, DataFrame] with columns:
        ['open', 'high', 'low', 'close', 'adj_close', 'volume'].
        Index is timezone-naive midnight DatetimeIndex sorted ascending.
        """

    @abstractmethod
    def fetch_intraday_bars(
        self,
        tickers: list[str],
        interval: str = "15m",
        period: str = "60d",
    ) -> dict[str, pd.DataFrame]:
        """Return dict[ticker, DataFrame] of intraday OHLCV bars."""

    def fetch_earnings_dates(
        self,
        tickers: list[str],
        limit: int = 40,
    ) -> dict[str, list[pd.Timestamp]]:
        """Return historical earnings announcement dates per ticker (optional)."""
        return {t: [] for t in tickers}


class YFinanceProvider(MarketDataProvider):
    """Free Yahoo Finance provider preserving both raw and split/div-adjusted prices."""

    def fetch_daily_bars(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        import yfinance as yf

        logger.info("Fetching daily bars for %d tickers via yfinance...", len(tickers))
        raw = yf.download(
            tickers=tickers,
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=False,
            actions=True,
            group_by="ticker",
            threads=False,
            progress=False,
        )

        result: dict[str, pd.DataFrame] = {}

        def _parse_daily(df_in: pd.DataFrame) -> pd.DataFrame | None:
            df = df_in.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(-1)
            df = df.rename(
                columns={
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Adj Close": "adj_close",
                    "Volume": "volume",
                    "Stock Splits": "stock_splits",
                }
            )
            required = ["open", "high", "low", "close", "volume"]
            if not all(c in df.columns for c in required):
                return None
            if "adj_close" not in df.columns:
                df["adj_close"] = df["close"]
            if "stock_splits" not in df.columns:
                df["stock_splits"] = 0.0

            df = df[
                ["open", "high", "low", "close", "adj_close", "volume", "stock_splits"]
            ].dropna(subset=["close", "adj_close"])
            if df.empty:
                return None
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_convert("America/New_York").tz_localize(None)
            df.index = idx.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df.astype(float)

            # Yahoo Finance's `Close` is already split-adjusted even with auto_adjust=False.
            # Reconstruct true unadjusted historical tape close (`raw_close`) by multiplying
            # by the product of all strictly future stock splits (> t).
            splits = df["stock_splits"].replace(0.0, 1.0).fillna(1.0)
            future_split_mult = splits.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
            df["raw_close"] = df["close"] * future_split_mult
            return df

        if not raw.empty:
            single = len(tickers) == 1 and not isinstance(raw.columns, pd.MultiIndex)
            for ticker in tickers:
                try:
                    sub = raw if single else raw[ticker]
                except KeyError:
                    continue
                parsed = _parse_daily(sub)
                if parsed is not None:
                    result[ticker] = parsed

        # Retry any missing tickers individually
        for ticker in tickers:
            if ticker in result:
                continue
            logger.info("Retrying daily download individually for %s...", ticker)
            sub = yf.download(
                tickers=ticker,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                actions=True,
                threads=False,
                progress=False,
            )
            if not sub.empty:
                parsed = _parse_daily(sub)
                if parsed is not None:
                    result[ticker] = parsed

        return result

    def fetch_intraday_bars(
        self,
        tickers: list[str],
        interval: str = "15m",
        period: str = "60d",
    ) -> dict[str, pd.DataFrame]:
        import yfinance as yf

        logger.info(
            "Fetching %s intraday bars (%s) for %d tickers via yfinance...",
            interval,
            period,
            len(tickers),
        )
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval=interval,
            auto_adjust=True,
            prepost=False,
            group_by="ticker",
            threads=False,
            progress=False,
        )

        result: dict[str, pd.DataFrame] = {}

        def _parse_intraday(df_in: pd.DataFrame) -> pd.DataFrame | None:
            df = df_in.copy()
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(-1)
            df = df.rename(
                columns={
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            if "close" not in df.columns:
                return None
            cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df = df[cols].dropna(subset=["close"])
            if df.empty:
                return None
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_convert("America/New_York").tz_localize(None)
            df.index = idx
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df.astype(float)

        if not raw.empty:
            single = len(tickers) == 1 and not isinstance(raw.columns, pd.MultiIndex)
            for ticker in tickers:
                try:
                    sub = raw if single else raw[ticker]
                except KeyError:
                    continue
                parsed = _parse_intraday(sub)
                if parsed is not None:
                    result[ticker] = parsed

        for ticker in tickers:
            if ticker in result:
                continue
            logger.info("Retrying %s intraday download individually for %s...", interval, ticker)
            sub = yf.download(
                tickers=ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                prepost=False,
                threads=False,
                progress=False,
            )
            if not sub.empty:
                parsed = _parse_intraday(sub)
                if parsed is not None:
                    result[ticker] = parsed

        return result

    def fetch_earnings_dates(
        self,
        tickers: list[str],
        limit: int = 40,
    ) -> dict[str, list[pd.Timestamp]]:
        import yfinance as yf

        out: dict[str, list[pd.Timestamp]] = {}
        for ticker in tickers:
            if ticker.startswith("^") or ticker in {"SMH", "QQQ"}:
                out[ticker] = []
                continue
            try:
                tkr = yf.Ticker(ticker)
                edf = tkr.get_earnings_dates(limit=limit)
                if edf is None or edf.empty:
                    out[ticker] = []
                    continue
                idx = pd.DatetimeIndex(edf.index)
                if idx.tz is not None:
                    idx = idx.tz_convert("America/New_York").tz_localize(None)
                dates = sorted({ts.normalize() for ts in idx})
                out[ticker] = dates
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not fetch earnings dates for %s: %s", ticker, exc)
                out[ticker] = []
        return out


class ParquetCacheStore:
    """Local Parquet cache layer for reproducible, fast offline research runs."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.daily_dir = self.cache_dir / "daily"
        self.intraday_dir = self.cache_dir / "intraday"
        self.meta_dir = self.cache_dir / "meta"
        for d in (self.daily_dir, self.intraday_dir, self.meta_dir):
            d.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(ticker: str) -> str:
        return ticker.replace("^", "IDX_").replace("/", "_")

    def save_daily(self, bars: dict[str, pd.DataFrame]) -> None:
        for ticker, df in bars.items():
            df.to_parquet(self.daily_dir / f"{self._safe_name(ticker)}.parquet")

    def load_daily(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            p = self.daily_dir / f"{self._safe_name(ticker)}.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                df.index = pd.DatetimeIndex(df.index)
                out[ticker] = df.sort_index()
        return out

    def save_intraday(self, bars: dict[str, pd.DataFrame], interval: str) -> None:
        subdir = self.intraday_dir / interval
        subdir.mkdir(parents=True, exist_ok=True)
        for ticker, df in bars.items():
            df.to_parquet(subdir / f"{self._safe_name(ticker)}.parquet")

    def load_intraday(self, tickers: list[str], interval: str) -> dict[str, pd.DataFrame]:
        subdir = self.intraday_dir / interval
        out: dict[str, pd.DataFrame] = {}
        if not subdir.exists():
            return out
        for ticker in tickers:
            p = subdir / f"{self._safe_name(ticker)}.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                df.index = pd.DatetimeIndex(df.index)
                out[ticker] = df.sort_index()
        return out

    def save_earnings(self, earnings: dict[str, list[pd.Timestamp]]) -> None:
        rows = [
            {"ticker": t, "earnings_date": pd.Timestamp(d)}
            for t, dates in earnings.items()
            for d in dates
        ]
        df = pd.DataFrame(rows, columns=["ticker", "earnings_date"])
        df.to_parquet(self.meta_dir / "earnings_dates.parquet", index=False)

    def load_earnings(self) -> dict[str, list[pd.Timestamp]]:
        p = self.meta_dir / "earnings_dates.parquet"
        if not p.exists():
            return {}
        df = pd.read_parquet(p)
        if df.empty:
            return {}
        out: dict[str, list[pd.Timestamp]] = {}
        for t, grp in df.groupby("ticker"):
            out[str(t)] = sorted(pd.DatetimeIndex(grp["earnings_date"]).tolist())
        return out


class PolygonProvider(MarketDataProvider):
    """Drop-in Polygon.io REST adapter (requires POLYGON_API_KEY env var).

    Supports multi-year 1-minute / 5-minute SIP bars for higher-frequency research.
    """

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError(
                "PolygonProvider requires POLYGON_API_KEY environment variable or api_key argument."
            )

    def fetch_daily_bars(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        import requests

        end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        result: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            if ticker.startswith("^"):
                continue
            url = (
                f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/"
                f"{start_date}/{end}"
            )
            resp = requests.get(
                url,
                params={"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": self.api_key},
                timeout=30,
            )
            resp.raise_for_status()
            rows = resp.json().get("results", [])
            if not rows:
                continue
            df = pd.DataFrame(rows)
            idx = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert("America/New_York")
            df.index = idx.dt.tz_localize(None).dt.normalize()
            df = df.rename(
                columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
            )
            df["adj_close"] = df["close"]
            result[ticker] = df[["open", "high", "low", "close", "adj_close", "volume"]].astype(
                float
            )
        return result

    def fetch_intraday_bars(
        self,
        tickers: list[str],
        interval: str = "5m",
        period: str = "60d",
    ) -> dict[str, pd.DataFrame]:
        raise NotImplementedError(
            "Configure paginated Polygon minute aggregates with your Polygon tier limits."
        )


class DatabentoProvider(MarketDataProvider):
    """Drop-in Databento adapter stub for institutional MBP-1/TBBO/OHLCV-1m datasets."""

    def __init__(self, api_key: str | None = None, dataset: str = "XNAS.ITCH") -> None:
        self.api_key = api_key or os.environ.get("DATABENTO_API_KEY")
        self.dataset = dataset
        if not self.api_key:
            raise ValueError("DatabentoProvider requires DATABENTO_API_KEY environment variable.")

    def fetch_daily_bars(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        raise NotImplementedError("Install `databento` package to pull OHLCV-1d from Databento.")

    def fetch_intraday_bars(
        self,
        tickers: list[str],
        interval: str = "1m",
        period: str = "60d",
    ) -> dict[str, pd.DataFrame]:
        raise NotImplementedError(
            "Install `databento` package to pull OHLCV-1m / TBBO from Databento."
        )


def build_provider(name: str, **kwargs: Any) -> MarketDataProvider:
    """Factory returning the configured market data provider."""
    key = name.lower().strip()
    if key == "yfinance":
        return YFinanceProvider()
    if key == "polygon":
        return PolygonProvider(**kwargs)
    if key == "databento":
        return DatabentoProvider(**kwargs)
    raise ValueError(f"Unsupported provider: {name}")


def adjust_ohlc_with_factor(df: pd.DataFrame) -> pd.DataFrame:
    """Apply split/dividend adjustment ratio (adj_close / close) to O/H/L consistently.

    Raw close and volume are kept separately for nominal price & ADV dollar-volume filters.
    """
    out = df.copy()
    ratio = (out["adj_close"] / out["close"].replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    ratio = ratio.fillna(1.0)
    out["adj_open"] = out["open"] * ratio
    out["adj_high"] = out["high"] * ratio
    out["adj_low"] = out["low"] * ratio
    out["dollar_volume"] = out["close"] * out["volume"]
    return out
