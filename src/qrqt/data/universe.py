"""Point-in-time universe management for the AI optical interconnect stack."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrqt.config import AssetSpec, UniverseConfig


class SupplyChainUniverse:
    """Manages supply-chain tier mappings, cost metadata, and strict PIT eligibility."""

    def __init__(self, config: UniverseConfig) -> None:
        self.config = config
        self._assets: dict[str, AssetSpec] = config.asset_map()

    @property
    def tradable_tickers(self) -> list[str]:
        return self.config.tradable_tickers

    @property
    def all_tickers(self) -> list[str]:
        return self.config.all_tickers

    @property
    def anchor_tickers(self) -> list[str]:
        return self.config.anchor_tickers

    @property
    def hedge_tickers(self) -> list[str]:
        return self.config.hedge_tickers

    @property
    def catalyst_tickers(self) -> list[str]:
        return self.config.catalyst_tickers

    def tier_of(self, ticker: str) -> str:
        return self._assets[ticker].tier

    def tickers_by_tier(self, tradable_only: bool = True) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for asset in self.config.assets:
            if not tradable_only or asset.is_tradable:
                grouped.setdefault(asset.tier, []).append(asset.ticker)
        return grouped

    def borrow_rate_annual(self, ticker: str) -> float:
        spec = self._assets.get(ticker)
        tier = spec.borrow_tier if spec else "gc"
        return self.config.borrow_rates_annual.get(tier, 0.0050 if spec else 0.0035)

    def spread_floor_bps(self, ticker: str) -> float:
        spec = self._assets.get(ticker)
        tier = spec.liquidity_tier if spec else "large_cap"
        return self.config.spread_floor_bps.get(tier, 8.0 if spec else 5.0)

    def build_pit_eligibility_mask(
        self,
        adj_close: pd.DataFrame,
        raw_close: pd.DataFrame,
        dollar_volume: pd.DataFrame,
        adv_window: int = 20,
    ) -> pd.DataFrame:
        """Build strictly causal boolean eligibility matrix (IPO + warmup + ADV + nominal price)."""
        tradable = [t for t in self.tradable_tickers if t in adj_close.columns]
        index = adj_close.index
        mask = pd.DataFrame(False, index=index, columns=tradable, dtype=bool)
        cfg = self.config

        for ticker in tradable:
            pit_start = pd.Timestamp(self._assets[ticker].pit_start_date)
            if index.tz is not None and pit_start.tz is None:
                pit_start = pit_start.tz_localize(index.tz)

            px_adj = adj_close[ticker]
            px_raw = raw_close[ticker] if ticker in raw_close.columns else px_adj
            dv = dollar_volume[ticker] if ticker in dollar_volume.columns else pd.Series(np.nan, index=index)

            valid_px = px_adj.notna() & np.isfinite(px_adj) & (px_adj > 0.0)
            after_ipo = pd.Series(index >= pit_start, index=index)
            warmed_up = (valid_px & after_ipo).cumsum() >= cfg.min_warmup_trading_days
            liquid = dv.rolling(window=adv_window, min_periods=adv_window).median() >= cfg.min_trailing_adv_usd
            mask[ticker] = (valid_px & after_ipo & warmed_up & liquid & (px_raw >= cfg.min_nominal_price_usd)).fillna(False)

        return mask

    def summary_table(
        self, adj_close: pd.DataFrame, dollar_volume: pd.DataFrame, pit_mask: pd.DataFrame
    ) -> pd.DataFrame:
        """Create a diagnostic summary table of PIT entry dates and liquidity."""
        fmt_dt = lambda d: d.strftime("%Y-%m-%d") if pd.notna(d) else "N/A"  # noqa: E731
        rows = []
        for asset in self.config.assets:
            t = asset.ticker
            if t not in adj_close.columns:
                continue
            valid = adj_close[t].dropna()
            elig = pit_mask[t] if t in pit_mask.columns else pd.Series(False, index=adj_close.index)
            elig_days = int(elig.sum())
            dv = dollar_volume[t].dropna() if t in dollar_volume.columns else pd.Series(dtype=float)
            med_adv = float(dv.median() / 1e6) if not dv.empty else np.nan
            rec_adv = float(dv.tail(63).median() / 1e6) if not dv.empty else np.nan
            rows.append(
                {
                    "ticker": t,
                    "name": asset.name,
                    "tier": asset.tier,
                    "role": asset.role,
                    "pit_start_cfg": asset.pit_start_date,
                    "first_bar": fmt_dt(valid.index.min() if not valid.empty else pd.NaT),
                    "first_eligible": fmt_dt(elig[elig].index.min() if elig_days > 0 else pd.NaT),
                    "last_bar": fmt_dt(valid.index.max() if not valid.empty else pd.NaT),
                    "eligible_days": elig_days,
                    "median_adv_usd_m": round(med_adv, 1) if np.isfinite(med_adv) else np.nan,
                    "recent_63d_adv_usd_m": round(rec_adv, 1) if np.isfinite(rec_adv) else np.nan,
                    "borrow_bps_yr": round(self.borrow_rate_annual(t) * 10_000, 0),
                    "spread_floor_bps": self.spread_floor_bps(t),
                }
            )
        return pd.DataFrame(rows)
