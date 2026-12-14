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
            if tradable_only and not asset.is_tradable:
                continue
            grouped.setdefault(asset.tier, []).append(asset.ticker)
        return grouped

    def borrow_rate_annual(self, ticker: str) -> float:
        spec = self._assets.get(ticker)
        if spec is None:
            return self.config.borrow_rates_annual.get("gc", 0.0035)
        return self.config.borrow_rates_annual.get(spec.borrow_tier, 0.0050)

    def spread_floor_bps(self, ticker: str) -> float:
        spec = self._assets.get(ticker)
        if spec is None:
            return self.config.spread_floor_bps.get("large_cap", 5.0)
        return self.config.spread_floor_bps.get(spec.liquidity_tier, 8.0)

    def build_pit_eligibility_mask(
        self,
        adj_close: pd.DataFrame,
        raw_close: pd.DataFrame,
        dollar_volume: pd.DataFrame,
        adv_window: int = 20,
    ) -> pd.DataFrame:
        """Build a strictly causal boolean eligibility matrix for tradable tickers.

        An asset i is eligible at close of date t iff:
          1. t >= pit_start_date(i)
          2. Asset has at least `min_warmup_trading_days` non-null adjusted closes up to t
          3. Trailing `adv_window`-day median dollar volume through t >= min_trailing_adv_usd
          4. Unadjusted close price at t >= min_nominal_price_usd
          5. Adjusted close at t is finite and positive

        Every criterion depends strictly on data at timestamps <= t (zero lookahead).
        """
        tradable = [t for t in self.tradable_tickers if t in adj_close.columns]
        index = adj_close.index
        mask = pd.DataFrame(False, index=index, columns=tradable, dtype=bool)

        warmup = self.config.min_warmup_trading_days
        min_adv = self.config.min_trailing_adv_usd
        min_px = self.config.min_nominal_price_usd

        for ticker in tradable:
            spec = self._assets[ticker]
            pit_start = pd.Timestamp(spec.pit_start_date)
            if index.tz is not None and pit_start.tz is None:
                pit_start = pit_start.tz_localize(index.tz)

            px_adj = adj_close[ticker]
            px_raw = raw_close[ticker] if ticker in raw_close.columns else px_adj
            dv = dollar_volume[ticker] if ticker in dollar_volume.columns else pd.Series(
                np.nan, index=index
            )

            valid_px = px_adj.notna() & np.isfinite(px_adj) & (px_adj > 0.0)
            after_ipo = pd.Series(index >= pit_start, index=index)
            obs_count = (valid_px & after_ipo).cumsum()
            warmed_up = obs_count >= warmup

            trailing_adv = dv.rolling(window=adv_window, min_periods=adv_window).median()
            liquid = trailing_adv >= min_adv
            price_ok = px_raw >= min_px

            mask[ticker] = (valid_px & after_ipo & warmed_up & liquid & price_ok).fillna(False)

        return mask

    def summary_table(
        self,
        adj_close: pd.DataFrame,
        dollar_volume: pd.DataFrame,
        pit_mask: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create a diagnostic summary table of PIT entry dates and liquidity."""
        rows = []
        for asset in self.config.assets:
            t = asset.ticker
            if t not in adj_close.columns:
                continue
            valid = adj_close[t].dropna()
            first_obs = valid.index.min() if not valid.empty else pd.NaT
            last_obs = valid.index.max() if not valid.empty else pd.NaT
            first_eligible = pd.NaT
            eligible_days = 0
            if t in pit_mask.columns:
                elig = pit_mask[t]
                eligible_days = int(elig.sum())
                if eligible_days > 0:
                    first_eligible = elig[elig].index.min()
            med_adv_m = (
                float(dollar_volume[t].dropna().median() / 1e6)
                if t in dollar_volume.columns and not dollar_volume[t].dropna().empty
                else np.nan
            )
            recent_adv_m = (
                float(dollar_volume[t].dropna().tail(63).median() / 1e6)
                if t in dollar_volume.columns and not dollar_volume[t].dropna().empty
                else np.nan
            )
            rows.append(
                {
                    "ticker": t,
                    "name": asset.name,
                    "tier": asset.tier,
                    "role": asset.role,
                    "pit_start_cfg": asset.pit_start_date,
                    "first_bar": first_obs.strftime("%Y-%m-%d") if pd.notna(first_obs) else "N/A",
                    "first_eligible": (
                        first_eligible.strftime("%Y-%m-%d") if pd.notna(first_eligible) else "N/A"
                    ),
                    "last_bar": last_obs.strftime("%Y-%m-%d") if pd.notna(last_obs) else "N/A",
                    "eligible_days": eligible_days,
                    "median_adv_usd_m": round(med_adv_m, 1) if np.isfinite(med_adv_m) else np.nan,
                    "recent_63d_adv_usd_m": (
                        round(recent_adv_m, 1) if np.isfinite(recent_adv_m) else np.nan
                    ),
                    "borrow_bps_yr": round(self.borrow_rate_annual(t) * 10_000, 0),
                    "spread_floor_bps": self.spread_floor_bps(t),
                }
            )
        return pd.DataFrame(rows)
