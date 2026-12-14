"""Signal pipeline orchestrator combining factor model, RV, lead-lag, PCA, and overlays."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from qrqt.config import ExperimentConfig
from qrqt.data.dataset import MarketDataset
from qrqt.signals.factor_model import (
    FactorModelResult,
    estimate_kalman_betas,
    estimate_rolling_ols_betas,
    l1_normalize,
)
from qrqt.signals.lead_lag import compute_lead_lag_signal
from qrqt.signals.regime_overlay import OverlayResult, apply_regime_and_event_overlay
from qrqt.signals.relative_value import (
    RelativeValueOutput,
    compute_economic_rv_signal,
    compute_pca_stat_arb_signal,
)


@dataclass
class SignalSuite:
    """Complete set of causal signals and intermediate diagnostics."""

    factor_model: FactorModelResult
    rv_output: RelativeValueOutput
    lead_lag_signal: pd.DataFrame
    pca_signal: pd.DataFrame
    blended_raw_signal: pd.DataFrame
    overlay: OverlayResult
    final_signal: pd.DataFrame


def generate_signal_suite(dataset: MarketDataset, cfg: ExperimentConfig) -> SignalSuite:
    """Run the full strictly causal alpha generation pipeline."""
    tradable = [t for t in dataset.universe.tradable_tickers if t in dataset.returns.columns]
    factors = [f for f in cfg.signals.factor_model.factors if f in dataset.returns.columns]
    asset_ret, factor_ret = dataset.returns[tradable], dataset.returns[factors]
    fm_cfg = cfg.signals.factor_model

    fm = (
        estimate_kalman_betas(asset_ret, factor_ret, fm_cfg.kalman_process_noise, fm_cfg.kalman_obs_noise)
        if fm_cfg.method == "kalman"
        else estimate_rolling_ols_betas(asset_ret, factor_ret, window=fm_cfg.ols_window)
    )

    rv_out = compute_economic_rv_signal(dataset, fm.residuals, cfg.signals.relative_value)
    ll_sig = compute_lead_lag_signal(dataset, fm.residuals, cfg.signals.lead_lag)
    pca_sig = compute_pca_stat_arb_signal(dataset, cfg.signals.pca_benchmark)

    bw = cfg.signals.blend_weights
    blended = bw.relative_value * l1_normalize(rv_out.signal) + bw.lead_lag * l1_normalize(ll_sig)
    overlay = apply_regime_and_event_overlay(blended, dataset, cfg.signals.regime_overlay)

    return SignalSuite(
        factor_model=fm,
        rv_output=rv_out,
        lead_lag_signal=ll_sig,
        pca_signal=pca_sig,
        blended_raw_signal=blended,
        overlay=overlay,
        final_signal=overlay.filtered_signal,
    )
