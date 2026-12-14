"""Aligned multi-asset market dataset container with PIT masks and catalyst matrices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qrqt.config import ExperimentConfig, UniverseConfig
from qrqt.data.providers import (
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
        self,
        tickers: list[str],
        days_before: int = 1,
        days_after: int = 1,
    ) -> pd.DataFrame:
        """Boolean matrix True when date t falls within [E - days_before, E + days_after]
        of a scheduled earnings announcement date E (measured in trading days).
        """
        idx = self.adj_close.index
        mask = pd.DataFrame(False, index=idx, columns=tickers, dtype=bool)
        if idx.empty:
            return mask

        for ticker in tickers:
            dates = self.earnings_dates.get(ticker, [])
            for edate in dates:
                ed = pd.Timestamp(edate).normalize()
                pos = int(idx.searchsorted(ed))
                if pos >= len(idx):
                    continue
                # Map weekend/holiday announcements to next trading day if within 3 cal days
                if abs((idx[pos] - ed).days) > 4:
                    continue
                lo = max(0, pos - days_before)
                hi = min(len(idx) - 1, pos + days_after)
                mask.iloc[lo : hi + 1, mask.columns.get_loc(ticker)] = True
        return mask

    def slice_up_to(self, cutoff: pd.Timestamp) -> MarketDataset:
        """Return a strict point-in-time truncated view containing only dates <= cutoff."""
        c = pd.Timestamp(cutoff)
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
            intraday_close=(
                self.intraday_close.loc[:c].copy() if self.intraday_close is not None else None
            ),
            intraday_volume=(
                self.intraday_volume.loc[:c].copy() if self.intraday_volume is not None else None
            ),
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

    # Use QQQ or SMH as the master US equities trading calendar if present
    if "QQQ" in daily_bars:
        calendar = daily_bars["QQQ"].index
    elif "SMH" in daily_bars:
        calendar = daily_bars["SMH"].index
    else:
        calendar = pd.DatetimeIndex(
            sorted({ts for df in daily_bars.values() for ts in df.index})
        )

    adj_open_d, adj_high_d, adj_low_d, adj_close_d = {}, {}, {}, {}
    raw_close_d, volume_d, dollar_vol_d = {}, {}, {}

    for ticker, raw_df in daily_bars.items():
        df = adjust_ohlc_with_factor(raw_df).reindex(calendar)
        adj_open_d[ticker] = df["adj_open"]
        adj_high_d[ticker] = df["adj_high"]
        adj_low_d[ticker] = df["adj_low"]
        adj_close_d[ticker] = df["adj_close"]
        raw_close_d[ticker] = df["raw_close"] if "raw_close" in df.columns else df["close"]
        volume_d[ticker] = df["volume"]
        dollar_vol_d[ticker] = df["dollar_volume"]

    adj_open = pd.DataFrame(adj_open_d, index=calendar)
    adj_high = pd.DataFrame(adj_high_d, index=calendar)
    adj_low = pd.DataFrame(adj_low_d, index=calendar)
    adj_close = pd.DataFrame(adj_close_d, index=calendar)
    raw_close = pd.DataFrame(raw_close_d, index=calendar)
    volume = pd.DataFrame(volume_d, index=calendar)
    dollar_volume = pd.DataFrame(dollar_vol_d, index=calendar)

    # Close-to-close simple returns (never forward-fill missing pre-IPO prices!)
    returns = adj_close.pct_change(fill_method=None)
    # Overnight return: close[t-1] -> open[t]
    overnight_returns = (adj_open / adj_close.shift(1)) - 1.0
    # Intraday regular-hours return: open[t] -> close[t]
    intraday_returns = (adj_close / adj_open) - 1.0

    # Replace inf values caused by bad zero prints with NaN
    for frame in (returns, overnight_returns, intraday_returns):
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    pit_mask = universe.build_pit_eligibility_mask(
        adj_close=adj_close,
        raw_close=raw_close,
        dollar_volume=dollar_volume,
    )

    if "^VIX" in adj_close.columns:
        vix = adj_close["^VIX"].ffill()
    else:
        vix = pd.Series(np.nan, index=calendar, name="^VIX")

    intraday_close = None
    intraday_volume = None
    if intraday_bars:
        ic = {}
        iv = {}
        for ticker, idf in intraday_bars.items():
            if "close" in idf.columns:
                ic[ticker] = idf["close"]
            if "volume" in idf.columns:
                iv[ticker] = idf["volume"]
        if ic:
            intraday_close = pd.DataFrame(ic).sort_index()
        if iv:
            intraday_volume = pd.DataFrame(iv).sort_index()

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

    daily_bars = {} if force_refresh else store.load_daily(tickers)
    intraday_bars = (
        {}
        if force_refresh
        else store.load_intraday(tickers, interval=exp_cfg.data.intraday_interval)
    )
    earnings = {} if force_refresh else store.load_earnings()

    missing_daily = [t for t in tickers if t not in daily_bars]
    if missing_daily or force_refresh:
        provider = build_provider(exp_cfg.data.provider)
        fetched_daily = provider.fetch_daily_bars(
            tickers=tickers if force_refresh else missing_daily,
            start_date=exp_cfg.data.start_date,
            end_date=exp_cfg.data.end_date,
        )
        store.save_daily(fetched_daily)
        daily_bars.update(fetched_daily)

    intraday_tickers = [t for t in tickers if not t.startswith("^")]
    if (not intraday_bars) or force_refresh:
        provider = build_provider(exp_cfg.data.provider)
        fetched_intra = provider.fetch_intraday_bars(
            tickers=intraday_tickers,
            interval=exp_cfg.data.intraday_interval,
            period=exp_cfg.data.intraday_period,
        )
        if fetched_intra:
            store.save_intraday(fetched_intra, interval=exp_cfg.data.intraday_interval)
            intraday_bars.update(fetched_intra)

    if not earnings or force_refresh:
        provider = build_provider(exp_cfg.data.provider)
        fetched_earn = provider.fetch_earnings_dates(tickers=tickers, limit=40)
        if any(fetched_earn.values()):
            store.save_earnings(fetched_earn)
            earnings.update(fetched_earn)

    return build_dataset_from_bars(
        universe=universe,
        daily_bars=daily_bars,
        intraday_bars=intraday_bars,
        earnings_dates=earnings,
        intraday_interval=exp_cfg.data.intraday_interval,
    )
