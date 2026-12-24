"""Volatility regime, earnings adverse-selection filter, and optional IV overlay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrqt.config import RegimeOverlayConfig
from qrqt.data.dataset import MarketDataset
from qrqt.signals.factor_model import cs_demean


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
    """Apply strictly causal VIX throttle, BMO/AMC earnings blackout, and optional IV hook."""
    dates, tickers = raw_signal.index, list(raw_signal.columns)
    if not cfg.enabled:
        return OverlayResult(
            filtered_signal=raw_signal.copy(),
            vix_scale=pd.Series(1.0, index=dates),
            earnings_mask=pd.DataFrame(False, index=dates, columns=tickers),
            combined_scale=pd.DataFrame(1.0, index=dates, columns=tickers),
        )

    # 1. Smooth causal VIX stress throttle (applied at portfolio vol-target level so it isn't normalized away)
    vix = dataset.vix.reindex(dates).ffill().fillna(18.0)
    ramp_lo = max(cfg.vix_high_threshold - 6.0, 12.0)
    ramp = np.clip((vix - ramp_lo) / max(cfg.vix_high_threshold - ramp_lo, 1.0), 0.0, 1.0)
    vix_scale = pd.Series(1.0 - ramp * (1.0 - cfg.vix_high_scale), index=dates, name="vix_scale")

    # 2. Scheduled earnings blackout aligned to t -> t+1 open lag (covers both BMO and AMC gaps)
    earn_mask = (
        dataset.build_earnings_window_mask(
            tickers=tickers,
            days_before=cfg.earnings_blackout_before + 1,
            days_after=max(0, cfg.earnings_blackout_after - 1),
        )
        .reindex(index=dates, columns=tickers)
        .fillna(False)
    )
    asset_scale = pd.DataFrame(np.where(earn_mask, cfg.earnings_scale, 1.0), index=dates, columns=tickers)

    # 3. Optional options implied-move overlay hook (per-asset scaling)
    if implied_move is not None:
        im = implied_move.reindex(index=dates, columns=tickers)
        rv_21 = dataset.returns.reindex(index=dates, columns=tickers).rolling(21).std()
        iv_rv = (im / rv_21.replace(0.0, np.nan)).clip(0.5, 3.0).fillna(1.0)
        asset_scale = asset_scale * (1.0 / np.maximum(iv_rv, 1.0)).clip(0.35, 1.0)

    combined = asset_scale.mul(vix_scale, axis=0)
    pit = dataset.pit_mask.reindex(index=dates, columns=tickers).fillna(False)
    filtered = cs_demean(raw_signal * asset_scale, pit & (asset_scale > 0.0))

    return OverlayResult(
        filtered_signal=filtered, vix_scale=vix_scale, earnings_mask=earn_mask, combined_scale=combined
    )
