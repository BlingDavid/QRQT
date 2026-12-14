"""Volatility regime, earnings adverse-selection filter, and optional IV overlay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrqt.config import RegimeOverlayConfig
from qrqt.data.dataset import MarketDataset


@dataclass
class OverlayResult:
    """Filtered signals plus causal scaling diagnostics."""

    filtered_signal: pd.DataFrame
    vix_scale: pd.Series
    earnings_mask: pd.DataFrame
    combined_scale: pd.DataFrame


def apply_regime_and_event_overlay(
    raw_signal: pd.DataFrame,
    dataset: MarketDataset,
    cfg: RegimeOverlayConfig,
    implied_move: pd.DataFrame | None = None,
) -> OverlayResult:
    """Apply strictly causal volatility-regime and earnings adverse-selection scaling.

    1. Volatility Regime Scale:
       Uses VIX_t (known at close of t) to scale down mean-reversion exposure during
       systemic stress regimes where correlation spikes and spreads trend violently.
    2. Earnings Blackout / Adverse-Selection Filter:
       Scales down (or zeroes) positions when day t+1 falls inside [E - before, E + after]
       around a stock's own pre-scheduled earnings release, preventing single-name
       overnight gap jumps from dominating stat-arb PnL.
    3. Optional Options Implied-Move Hook:
       If historical options implied-move data is provided (e.g., from OptionMetrics /
       Polygon Options), further scales position size inversely with normalized
       implied-move / realized-vol ratio around catalysts.
    """
    dates = raw_signal.index
    tickers = list(raw_signal.columns)

    if not cfg.enabled:
        ones_s = pd.Series(1.0, index=dates)
        ones_df = pd.DataFrame(1.0, index=dates, columns=tickers)
        false_df = pd.DataFrame(False, index=dates, columns=tickers)
        return OverlayResult(
            filtered_signal=raw_signal.copy(),
            vix_scale=ones_s,
            earnings_mask=false_df,
            combined_scale=ones_df,
        )

    # 1. Smooth VIX stress throttle (strictly causal: depends only on VIX_t)
    vix = dataset.vix.reindex(dates).ffill().fillna(18.0)
    # Linear ramp from 1.0 at (threshold - 6) down to vix_high_scale at threshold
    ramp_lo = max(cfg.vix_high_threshold - 6.0, 12.0)
    ramp = np.clip(
        (vix - ramp_lo) / max(cfg.vix_high_threshold - ramp_lo, 1.0),
        0.0,
        1.0,
    )
    vix_scale = pd.Series(1.0 - ramp * (1.0 - cfg.vix_high_scale), index=dates, name="vix_scale")

    # 2. Scheduled earnings adverse-selection mask
    # Under strict t -> t+1 open execution lag, a signal computed at close(t) controls
    # holdings from open(t+1) through open(t+2). To guarantee 0 weight entering earnings
    # day E (protecting against Before-Market-Open overnight gaps E-1 -> E as well as
    # After-Market-Close gaps E -> E+1), zero the signal starting at close(E - before - 1).
    earn_mask = dataset.build_earnings_window_mask(
        tickers=tickers,
        days_before=cfg.earnings_blackout_before + 1,
        days_after=max(0, cfg.earnings_blackout_after - 1),
    ).reindex(index=dates, columns=tickers).fillna(False)

    earn_scale = pd.DataFrame(
        np.where(earn_mask, cfg.earnings_scale, 1.0),
        index=dates,
        columns=tickers,
    )

    combined = earn_scale.mul(vix_scale, axis=0)

    # 3. Optional options implied-move overlay hook (strictly causal at date t)
    if implied_move is not None:
        im = implied_move.reindex(index=dates, columns=tickers)
        rv_21 = dataset.returns.reindex(index=dates, columns=tickers).rolling(21).std()
        iv_rv_ratio = (im / rv_21.replace(0.0, np.nan)).clip(0.5, 3.0).fillna(1.0)
        iv_scale = (1.0 / np.maximum(iv_rv_ratio, 1.0)).clip(0.35, 1.0)
        combined = combined * iv_scale

    filtered = raw_signal * combined

    # Re-demean cross-sectionally over active non-zero names so blackout doesn't create net bias
    pit = dataset.pit_mask.reindex(index=dates, columns=tickers).fillna(False)
    active = pit & (combined > 0.0)
    active_count = active.sum(axis=1)
    cs_mean = filtered.where(active).mean(axis=1).fillna(0.0)
    filtered = filtered.sub(cs_mean, axis=0).where(
        active & (active_count >= 2).to_numpy()[:, None], 0.0
    )

    return OverlayResult(
        filtered_signal=filtered,
        vix_scale=vix_scale,
        earnings_mask=earn_mask,
        combined_scale=combined,
    )
