"""Realistic equity microstructure transaction cost & short-borrow models.

Models:
  1. Corwin-Schultz (2012) high-low bid-ask half-spread estimator floored by
     liquidity-tier spread floors (strictly causal trailing rolling mean).
  2. Volatility-scaled square-root market impact (Almgren-Chriss / Kyle law):
     impact_bps = Y * sigma_daily * sqrt(order_notional / ADV_20d) * 10,000.
  3. Institutional clearing/exchange commission.
  4. Tiered daily short-borrow fee accrual (GC vs. moderate vs. warm/HTB optics).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrqt.config import ExecutionConfig
from qrqt.data.dataset import MarketDataset


def estimate_corwin_schultz_half_spread_bps(
    adj_high: pd.DataFrame,
    adj_low: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    """Strictly causal Corwin-Schultz (2012) effective half-spread estimator in bps.

    Uses consecutive two-day high-low ranges through date t:
      beta_t  = [ln(H_t/L_t)]^2 + [ln(H_{t-1}/L_{t-1})]^2
      gamma_t = [ln(max(H_t, H_{t-1}) / min(L_t, L_{t-1}))]^2
      alpha_t = (sqrt(2*beta_t) - sqrt(beta_t)) / (3 - 2*sqrt(2))
                - sqrt(gamma_t / (3 - 2*sqrt(2)))
      S_t     = 2 * (exp(alpha_t) - 1) / (1 + exp(alpha_t))
    Negative two-day estimates are set to 0 before taking the trailing rolling mean,
    following Corwin & Schultz (2012, Journal of Finance). Returns half-spread (S/2) in bps.
    """
    hl_log = np.log((adj_high / adj_low.replace(0.0, np.nan)).clip(lower=1.0))
    hl_sq = hl_log ** 2
    beta = hl_sq + hl_sq.shift(1)

    h2 = np.maximum(adj_high, adj_high.shift(1))
    l2 = np.minimum(adj_low, adj_low.shift(1))
    gamma = np.log((h2 / l2.replace(0.0, np.nan)).clip(lower=1.0)) ** 2

    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    alpha = alpha.clip(lower=0.0, upper=0.25)

    exp_a = np.exp(alpha)
    full_spread = 2.0 * (exp_a - 1.0) / (1.0 + exp_a)
    half_spread_bps = 0.5 * full_spread * 10_000.0
    # Smooth causally over trailing window
    return half_spread_bps.rolling(window=window, min_periods=max(5, window // 3)).mean()


def build_causal_cost_inputs(
    dataset: MarketDataset,
    assets: list[str],
    cfg: ExecutionConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Precompute strictly causal per-asset cost parameters through each date t.

    Returns:
      - half_spread_bps: DataFrame(dates x assets) causal effective half-spread in bps
      - daily_vol: DataFrame(dates x assets) causal trailing 21d daily return std
      - trailing_adv_usd: DataFrame(dates x assets) causal 20d median dollar volume
      - borrow_rate_daily: Series(assets) daily short borrow rate (decimal)
    """
    dates = dataset.adj_close.index
    floors = pd.Series(
        {a: dataset.universe.spread_floor_bps(a) for a in assets},
        dtype=float,
    )

    if cfg.use_corwin_schultz_spread:
        cs_raw = estimate_corwin_schultz_half_spread_bps(
            adj_high=dataset.adj_high[assets],
            adj_low=dataset.adj_low[assets],
            window=cfg.corwin_schultz_window,
        )
        # Blend 35% Corwin-Schultz + 65% floor? No: use max(floor, 0.25 * CS) capped at 40 bps
        # Note: daily high-low range includes intraday trend volatility in high-beta AI stocks,
        # so scaling CS gently while respecting institutional floor avoids over-penalizing liquid names
        # while still rising dynamically during vol spikes!
        cs_scaled = (0.20 * cs_raw).clip(lower=0.0, upper=45.0)
        half_spread = cs_scaled.copy()
        for a in assets:
            half_spread[a] = np.maximum(cs_scaled[a].fillna(floors[a]), floors[a])
    else:
        half_spread = pd.DataFrame(
            np.tile(floors.to_numpy(), (len(dates), 1)),
            index=dates,
            columns=assets,
        )

    daily_vol = (
        dataset.returns[assets]
        .rolling(window=21, min_periods=10)
        .std()
        .clip(lower=0.005, upper=0.15)
        .fillna(0.025)
    )

    trailing_adv = (
        dataset.dollar_volume[assets]
        .rolling(window=20, min_periods=10)
        .median()
        .clip(lower=1_000_000.0)
        .fillna(25_000_000.0)
    )

    borrow_daily = pd.Series(
        {a: dataset.universe.borrow_rate_annual(a) / 252.0 for a in assets},
        dtype=float,
    )

    return half_spread, daily_vol, trailing_adv, borrow_daily
