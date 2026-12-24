"""Abstract market data provider interface and concrete implementations.

Supports free Yahoo Finance daily + intraday data cached in local Parquet, and
drop-in Polygon.io or Databento adapters without changing downstream code.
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

_YF_COL_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Stock Splits": "stock_splits",
}


def _to_ny_naive_index(idx: pd.Index, normalize: bool = False) -> pd.DatetimeIndex:
    dt = pd.DatetimeIndex(idx)
    if dt.tz is not None:
        dt = dt.tz_convert("America/New_York").tz_localize(None)
    return dt.normalize() if normalize else dt


class MarketDataProvider(ABC):
    """Abstract base class for pluggable OHLCV and event data providers."""

    @abstractmethod
    def fetch_daily_bars(
        self, tickers: list[str], start_date: str, end_date: str | None = None
    ) -> dict[str, pd.DataFrame]:
        """Return dict[ticker, DataFrame] with OHLCV + adj_close indexed by naive midnight dates."""

    @abstractmethod
    def fetch_intraday_bars(
        self, tickers: list[str], interval: str = "15m", period: str = "60d"
    ) -> dict[str, pd.DataFrame]:
        """Return dict[ticker, DataFrame] of intraday OHLCV bars."""

    def fetch_earnings_dates(
        self, tickers: list[str], limit: int = 40
    ) -> dict[str, list[pd.Timestamp]]:
        """Return historical earnings announcement dates per ticker (optional)."""
        return {t: [] for t in tickers}


class YFinanceProvider(MarketDataProvider):
    """Free Yahoo Finance provider preserving both raw and split/div-adjusted prices."""

    def _download_bars(
        self,
        tickers: list[str],
        dl_kwargs: dict[str, Any],
        is_daily: bool,
    ) -> dict[str, pd.DataFrame]:
        import yfinance as yf

        def _parse(df_in: pd.DataFrame) -> pd.DataFrame | None:
            df = df_in.copy()
            if isinstance(df.columns, pd.MultiIndex):
                lvl = 0 if any(c in _YF_COL_MAP for c in df.columns.get_level_values(0)) else -1
                df.columns = df.columns.get_level_values(lvl)
            df = df.rename(columns=_YF_COL_MAP)
            if is_daily:
                if not all(c in df.columns for c in ("open", "high", "low", "close", "volume")):
                    return None
                df["adj_close"] = df.get("adj_close", df["close"])
                df["stock_splits"] = df.get("stock_splits", 0.0)
                cols = ["open", "high", "low", "close", "adj_close", "volume", "stock_splits"]
                df = df[cols].dropna(subset=["close", "adj_close"])
            else:
                if "close" not in df.columns:
                    return None
                cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
                df = df[cols].dropna(subset=["close"])
            if df.empty:
                return None
            df.index = _to_ny_naive_index(df.index, normalize=is_daily)
            df = df[~df.index.duplicated(keep="last")].sort_index().astype(float)
            if is_daily:
                # Reconstruct true unadjusted tape close via strictly future stock splits (> t)
                splits = df["stock_splits"].where(df["stock_splits"] > 0.0, 1.0).fillna(1.0)
                fut_mult = splits.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
                df["raw_close"] = df["close"] * fut_mult
            return df

        common = {"group_by": "ticker", "threads": False, "progress": False, **dl_kwargs}
        raw = yf.download(tickers=tickers, **common)
        result: dict[str, pd.DataFrame] = {}

        if not raw.empty:
            single = len(tickers) == 1 and not isinstance(raw.columns, pd.MultiIndex)
            for ticker in tickers:
                t_key = ticker if ticker in raw else ticker.upper()
                if not single and t_key not in raw:
                    continue
                parsed = _parse(raw if single else raw[t_key])
                if parsed is not None:
                    result[ticker] = parsed

        for ticker in tickers:
            if ticker in result:
                continue
            logger.info("Retrying %s download individually for %s...", dl_kwargs.get("interval"), ticker)
            sub = yf.download(tickers=ticker, **common)
            if not sub.empty:
                parsed = _parse(sub)
                if parsed is not None:
                    result[ticker] = parsed
        return result

    def fetch_daily_bars(
        self, tickers: list[str], start_date: str, end_date: str | None = None
    ) -> dict[str, pd.DataFrame]:
        logger.info("Fetching daily bars for %d tickers via yfinance...", len(tickers))
        return self._download_bars(
            tickers,
            {"start": start_date, "end": end_date, "interval": "1d", "auto_adjust": False, "actions": True},
            is_daily=True,
        )

    def fetch_intraday_bars(
        self, tickers: list[str], interval: str = "15m", period: str = "60d"
    ) -> dict[str, pd.DataFrame]:
        logger.info("Fetching %s intraday bars (%s) for %d tickers via yfinance...", interval, period, len(tickers))
        return self._download_bars(
            tickers,
            {"period": period, "interval": interval, "auto_adjust": True, "prepost": False},
            is_daily=False,
        )

    def fetch_earnings_dates(
        self, tickers: list[str], limit: int = 40
    ) -> dict[str, list[pd.Timestamp]]:
        import yfinance as yf

        out: dict[str, list[pd.Timestamp]] = {}
        for ticker in tickers:
            if ticker.startswith("^") or ticker in {"SMH", "QQQ"}:
                out[ticker] = []
                continue
            try:
                edf = yf.Ticker(ticker).get_earnings_dates(limit=limit)
                if edf is None or edf.empty:
                    out[ticker] = []
                else:
                    idx = _to_ny_naive_index(edf.index, normalize=True)
                    out[ticker] = sorted(set(idx))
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

    def _save_frames(self, directory: Path, bars: dict[str, pd.DataFrame]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for ticker, df in bars.items():
            df.to_parquet(directory / f"{self._safe_name(ticker)}.parquet")

    def _load_frames(self, directory: Path, tickers: list[str]) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        if not directory.exists():
            return out
        for ticker in tickers:
            p = directory / f"{self._safe_name(ticker)}.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                df.index = pd.DatetimeIndex(df.index)
                out[ticker] = df.sort_index()
        return out

    def save_daily(self, bars: dict[str, pd.DataFrame]) -> None:
        self._save_frames(self.daily_dir, bars)

    def load_daily(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        return self._load_frames(self.daily_dir, tickers)

    def save_intraday(self, bars: dict[str, pd.DataFrame], interval: str) -> None:
        self._save_frames(self.intraday_dir / interval, bars)

    def load_intraday(self, tickers: list[str], interval: str) -> dict[str, pd.DataFrame]:
        return self._load_frames(self.intraday_dir / interval, tickers)

    def save_earnings(self, earnings: dict[str, list[pd.Timestamp]]) -> None:
        rows = [{"ticker": t, "earnings_date": pd.Timestamp(d)} for t, ds in earnings.items() for d in ds]
        pd.DataFrame(rows, columns=["ticker", "earnings_date"]).to_parquet(
            self.meta_dir / "earnings_dates.parquet", index=False
        )

    def load_earnings(self) -> dict[str, list[pd.Timestamp]]:
        p = self.meta_dir / "earnings_dates.parquet"
        if not p.exists():
            return {}
        df = pd.read_parquet(p)
        if df.empty:
            return {}
        return {
            str(t): sorted(pd.DatetimeIndex(grp["earnings_date"]).tolist())
            for t, grp in df.groupby("ticker")
        }


class PolygonProvider(MarketDataProvider):
    """Drop-in Polygon.io REST adapter (requires POLYGON_API_KEY env var)."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError("PolygonProvider requires POLYGON_API_KEY environment variable or api_key argument.")

    def fetch_daily_bars(
        self, tickers: list[str], start_date: str, end_date: str | None = None
    ) -> dict[str, pd.DataFrame]:
        import requests

        end = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        result: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            if ticker.startswith("^"):
                continue
            url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start_date}/{end}"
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
            df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
            df["adj_close"] = df["close"]
            result[ticker] = df[["open", "high", "low", "close", "adj_close", "volume"]].astype(float)
        return result

    def fetch_intraday_bars(
        self, tickers: list[str], interval: str = "5m", period: str = "60d"
    ) -> dict[str, pd.DataFrame]:
        raise NotImplementedError("Configure paginated Polygon minute aggregates with your Polygon tier limits.")


class DatabentoProvider(MarketDataProvider):
    """Drop-in Databento adapter stub for institutional MBP-1/TBBO/OHLCV-1m datasets."""

    def __init__(self, api_key: str | None = None, dataset: str = "XNAS.ITCH") -> None:
        self.api_key = api_key or os.environ.get("DATABENTO_API_KEY")
        self.dataset = dataset
        if not self.api_key:
            raise ValueError("DatabentoProvider requires DATABENTO_API_KEY environment variable.")

    def fetch_daily_bars(
        self, tickers: list[str], start_date: str, end_date: str | None = None
    ) -> dict[str, pd.DataFrame]:
        raise NotImplementedError("Install `databento` package to pull OHLCV-1d from Databento.")

    def fetch_intraday_bars(
        self, tickers: list[str], interval: str = "1m", period: str = "60d"
    ) -> dict[str, pd.DataFrame]:
        raise NotImplementedError("Install `databento` package to pull OHLCV-1m / TBBO from Databento.")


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
    """Apply split/dividend adjustment ratio (adj_close / close) to O/H/L consistently."""
    out = df.copy()
    ratio = (out["adj_close"] / out["close"].replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    for col in ("open", "high", "low"):
        out[f"adj_{col}"] = out[col] * ratio
    out["dollar_volume"] = out["close"] * out["volume"]
    return out
