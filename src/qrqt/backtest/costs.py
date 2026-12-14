"""Realistic equity microstructure transaction cost & short-borrow models.

Models: Corwin-Schultz (2012) high-low half-spread, Almgren-Chriss sqrt(Q/ADV)
impact inputs, clearing commission, and tiered short-borrow accrual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrqt.config import ExecutionConfig
from qrqt.data.dataset import MarketDataset


def estimate_corwin_schultz_half_spread_bps(
    adj_high: pd.DataFrame, adj_low: pd.DataFrame, window: int = 21
) -> pd.DataFrame:
    """Strictly causal Corwin-Schultz (2012) effective half-spread estimator in bps."""
    hl_sq = np.log((adj_high / adj_low.replace(0.0, np.nan)).clip(lower=1.0)) ** 2
    beta = hl_sq + hl_sq.shift(1)
    h2, l2 = np.maximum(adj_high, adj_high.shift(1)), np.minimum(adj_low, adj_low.shift(1))
    gamma = np.log((h2 / l2.replace(0.0, np.nan)).clip(lower=1.0)) ** 2

    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = ((np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)).clip(0.0, 0.25)
    exp_a = np.exp(alpha)
    half_spread_bps = ((exp_a - 1.0) / (1.0 + exp_a)) * 10_000.0
    return half_spread_bps.rolling(window=window, min_periods=max(5, window // 3)).mean()


def build_causal_cost_inputs(
    dataset: MarketDataset, assets: list[str], cfg: ExecutionConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Precompute strictly causal (half_spread_bps, daily_vol, trailing_adv, borrow_daily)."""
    dates = dataset.adj_close.index
    floors = pd.Series({a: dataset.universe.spread_floor_bps(a) for a in assets}, dtype=float)

    if cfg.use_corwin_schultz_spread:
        cs_raw = estimate_corwin_schultz_half_spread_bps(
            dataset.adj_high[assets], dataset.adj_low[assets], window=cfg.corwin_schultz_window
        )
        # Scale CS gently so daily trend ranges don't over-penalize liquid names while rising in vol spikes
        cs_scaled = (0.20 * cs_raw).clip(lower=0.0, upper=45.0)
        half_spread = cs_scaled.fillna(floors).clip(lower=floors, axis=1)
    else:
        half_spread = pd.DataFrame(np.tile(floors.to_numpy(), (len(dates), 1)), index=dates, columns=assets)

    daily_vol = dataset.returns[assets].rolling(21, min_periods=10).std().clip(0.005, 0.15).fillna(0.025)
    trailing_adv = dataset.dollar_volume[assets].rolling(20, min_periods=10).median().clip(lower=1e6).fillna(25e6)
    borrow_daily = pd.Series({a: dataset.universe.borrow_rate_annual(a) / 252.0 for a in assets}, dtype=float)
    return half_spread, daily_vol, trailing_adv, borrow_daily
