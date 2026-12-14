"""Aligned multi-asset market dataset container with PIT masks and catalyst matrices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qrqt.config import ExperimentConfig, UniverseConfig
from qrqt.data.providers import (
    MarketDataProvider,
    ParquetCacheStore,
    adjust_ohlc_with_factor,
    build_provider,
)
from qrqt.data.universe import SupplyChainUniverse


@dataclass
class MarketDataset:
    """Aligned wide panels for daily research, backtesting, and intraday lead-lag."""

    universe: SupplyChainUniverse
    adj_open: pd.DataFrame
    adj_high: pd.DataFrame
    adj_low: pd.DataFrame
    adj_close: pd.DataFrame
    raw_close: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame
    returns: pd.DataFrame
    overnight_returns: pd.DataFrame
    intraday_returns: pd.DataFrame
    pit_mask: pd.DataFrame
    vix: pd.Series
    earnings_dates: dict[str, list[pd.Timestamp]] = field(default_factory=dict)
    intraday_close: pd.DataFrame | None = None
    intraday_volume: pd.DataFrame | None = None
    intraday_interval: str = "15m"

    def build_earnings_window_mask(
        self, tickers: list[str], days_before: int = 1, days_after: int = 1
    ) -> pd.DataFrame:
        """Boolean matrix True within [E - days_before, E + days_after] trading days of earnings E."""
        idx = self.adj_close.index
        mask = pd.DataFrame(False, index=idx, columns=tickers, dtype=bool)
        if idx.empty:
            return mask

        for ticker in tickers:
            col_loc = mask.columns.get_loc(ticker)
            for edate in self.earnings_dates.get(ticker, []):
                ed = pd.Timestamp(edate).normalize()
                pos = int(idx.searchsorted(ed))
                if pos >= len(idx) or abs((idx[pos] - ed).days) > 4:
                    continue
                mask.iloc[max(0, pos - days_before) : min(len(idx) - 1, pos + days_after) + 1, col_loc] = True
        return mask

    def slice_up_to(self, cutoff: pd.Timestamp) -> MarketDataset:
        """Return a strict point-in-time truncated view containing only dates <= cutoff."""
        c = pd.Timestamp(cutoff)
        sl = lambda obj: obj.loc[:c].copy() if obj is not None else None  # noqa: E731
        return MarketDataset(
            universe=self.universe,
            adj_open=self.adj_open.loc[:c].copy(),
            adj_high=self.adj_high.loc[:c].copy(),
            adj_low=self.adj_low.loc[:c].copy(),
            adj_close=self.adj_close.loc[:c].copy(),
            raw_close=self.raw_close.loc[:c].copy(),
            volume=self.volume.loc[:c].copy(),
            dollar_volume=self.dollar_volume.loc[:c].copy(),
            returns=self.returns.loc[:c].copy(),
            overnight_returns=self.overnight_returns.loc[:c].copy(),
            intraday_returns=self.intraday_returns.loc[:c].copy(),
            pit_mask=self.pit_mask.loc[:c].copy(),
            vix=self.vix.loc[:c].copy(),
            earnings_dates=self.earnings_dates,
            intraday_close=sl(self.intraday_close),
            intraday_volume=sl(self.intraday_volume),
            intraday_interval=self.intraday_interval,
        )


def build_dataset_from_bars(
    universe: SupplyChainUniverse,
    daily_bars: dict[str, pd.DataFrame],
    intraday_bars: dict[str, pd.DataFrame] | None = None,
    earnings_dates: dict[str, list[pd.Timestamp]] | None = None,
    intraday_interval: str = "15m",
) -> MarketDataset:
    """Assemble aligned wide DataFrames from raw per-ticker OHLCV dictionaries."""
    if not daily_bars:
        raise ValueError("daily_bars dictionary is empty.")

    if "QQQ" in daily_bars:
        calendar = daily_bars["QQQ"].index
    elif "SMH" in daily_bars:
        calendar = daily_bars["SMH"].index
    else:
        calendar = pd.DatetimeIndex(sorted({ts for df in daily_bars.values() for ts in df.index}))

    adjusted = {t: adjust_ohlc_with_factor(df).reindex(calendar) for t, df in daily_bars.items()}
    panel = lambda col, fb=None: pd.DataFrame(  # noqa: E731
        {t: df[col] if col in df.columns else df[fb] for t, df in adjusted.items()}, index=calendar
    )

    adj_open, adj_high, adj_low, adj_close = (
        panel("adj_open"),
        panel("adj_high"),
        panel("adj_low"),
        panel("adj_close"),
    )
    raw_close, volume, dollar_volume = panel("raw_close", "close"), panel("volume"), panel("dollar_volume")

    # Never forward-fill pre-IPO prices; strip inf from bad zero prints
    returns = adj_close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    overnight_returns = ((adj_open / adj_close.shift(1)) - 1.0).replace([np.inf, -np.inf], np.nan)
    intraday_returns = ((adj_close / adj_open) - 1.0).replace([np.inf, -np.inf], np.nan)

    pit_mask = universe.build_pit_eligibility_mask(adj_close, raw_close, dollar_volume)
    vix = adj_close["^VIX"].ffill() if "^VIX" in adj_close.columns else pd.Series(np.nan, index=calendar, name="^VIX")

    intraday_close = intraday_volume = None
    if intraday_bars:
        ic = {t: df["close"] for t, df in intraday_bars.items() if "close" in df.columns}
        iv = {t: df["volume"] for t, df in intraday_bars.items() if "volume" in df.columns}
        intraday_close = pd.DataFrame(ic).sort_index() if ic else None
        intraday_volume = pd.DataFrame(iv).sort_index() if iv else None

    return MarketDataset(
        universe=universe,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        raw_close=raw_close,
        volume=volume,
        dollar_volume=dollar_volume,
        returns=returns,
        overnight_returns=overnight_returns,
        intraday_returns=intraday_returns,
        pit_mask=pit_mask,
        vix=vix,
        earnings_dates=earnings_dates or {},
        intraday_close=intraday_close,
        intraday_volume=intraday_volume,
        intraday_interval=intraday_interval,
    )


def fetch_or_load_dataset(
    universe_cfg: UniverseConfig,
    exp_cfg: ExperimentConfig,
    force_refresh: bool = False,
) -> MarketDataset:
    """Load dataset from local Parquet cache or fetch from configured provider."""
    universe = SupplyChainUniverse(universe_cfg)
    store = ParquetCacheStore(exp_cfg.data.cache_dir)
    tickers = universe.all_tickers
    interval = exp_cfg.data.intraday_interval

    daily_bars = {} if force_refresh else store.load_daily(tickers)
    intraday_bars = {} if force_refresh else store.load_intraday(tickers, interval=interval)
    earnings = {} if force_refresh else store.load_earnings()

    provider: MarketDataProvider | None = None

    def _provider() -> MarketDataProvider:
        nonlocal provider
        if provider is None:
            provider = build_provider(exp_cfg.data.provider)
        return provider

    missing_daily = [t for t in tickers if t not in daily_bars]
    if missing_daily or force_refresh:
        fetched = _provider().fetch_daily_bars(
            tickers=tickers if force_refresh else missing_daily,
            start_date=exp_cfg.data.start_date,
            end_date=exp_cfg.data.end_date,
        )
        store.save_daily(fetched)
        daily_bars.update(fetched)

    if not intraday_bars or force_refresh:
        fetched_intra = _provider().fetch_intraday_bars(
            tickers=[t for t in tickers if not t.startswith("^")],
            interval=interval,
            period=exp_cfg.data.intraday_period,
        )
        if fetched_intra:
            store.save_intraday(fetched_intra, interval=interval)
            intraday_bars.update(fetched_intra)

    if not earnings or force_refresh:
        fetched_earn = _provider().fetch_earnings_dates(tickers=tickers, limit=40)
        if any(fetched_earn.values()):
            store.save_earnings(fetched_earn)
            earnings.update(fetched_earn)

    return build_dataset_from_bars(
        universe=universe,
        daily_bars=daily_bars,
        intraday_bars=intraday_bars,
        earnings_dates=earnings,
        intraday_interval=interval,
    )
