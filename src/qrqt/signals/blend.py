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


def generate_signal_suite(
    dataset: MarketDataset,
    cfg: ExperimentConfig,
) -> SignalSuite:
    """Run the full strictly causal alpha generation pipeline."""
    tradable = [t for t in dataset.universe.tradable_tickers if t in dataset.returns.columns]
    factors = [f for f in cfg.signals.factor_model.factors if f in dataset.returns.columns]

    asset_ret = dataset.returns[tradable]
    factor_ret = dataset.returns[factors]

    if cfg.signals.factor_model.method == "kalman":
        fm = estimate_kalman_betas(
            asset_returns=asset_ret,
            factor_returns=factor_ret,
            process_noise=cfg.signals.factor_model.kalman_process_noise,
            obs_noise=cfg.signals.factor_model.kalman_obs_noise,
        )
    else:
        fm = estimate_rolling_ols_betas(
            asset_returns=asset_ret,
            factor_returns=factor_ret,
            window=cfg.signals.factor_model.ols_window,
        )

    rv_out = compute_economic_rv_signal(
        dataset=dataset,
        factor_residuals=fm.residuals,
        cfg=cfg.signals.relative_value,
    )
    ll_sig = compute_lead_lag_signal(
        dataset=dataset,
        factor_residuals=fm.residuals,
        cfg=cfg.signals.lead_lag,
    )
    pca_sig = compute_pca_stat_arb_signal(
        dataset=dataset,
        cfg=cfg.signals.pca_benchmark,
    )

    # Normalize each signal cross-sectionally by its L1 norm before blending so
    # blend weights represent true risk/signal budget shares.
    def _l1_norm(df: pd.DataFrame) -> pd.DataFrame:
        denom = df.abs().sum(axis=1).replace(0.0, float("nan"))
        return df.div(denom, axis=0).fillna(0.0)

    w_rv = cfg.signals.blend_weights.relative_value
    w_ll = cfg.signals.blend_weights.lead_lag
    blended = w_rv * _l1_norm(rv_out.signal) + w_ll * _l1_norm(ll_sig)

    overlay = apply_regime_and_event_overlay(
        raw_signal=blended,
        dataset=dataset,
        cfg=cfg.signals.regime_overlay,
    )

    return SignalSuite(
        factor_model=fm,
        rv_output=rv_out,
        lead_lag_signal=ll_sig,
        pca_signal=pca_sig,
        blended_raw_signal=blended,
        overlay=overlay,
        final_signal=overlay.filtered_signal,
    )
