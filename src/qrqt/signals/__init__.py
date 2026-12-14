"""Causal alpha signals, factor models, and empirical lead-lag/RV diagnostics."""

from qrqt.signals.blend import SignalSuite, generate_signal_suite
from qrqt.signals.factor_model import (
    FactorModelResult,
    estimate_kalman_betas,
    estimate_kalman_pair_spread,
    estimate_rolling_ols_betas,
)
from qrqt.signals.lead_lag import (
    analyze_catalyst_event_study,
    analyze_daily_lead_lag,
    analyze_intraday_lead_lag,
    compute_anchor_shock_series,
    compute_lead_lag_signal,
)
from qrqt.signals.regime_overlay import OverlayResult, apply_regime_and_event_overlay
from qrqt.signals.relative_value import (
    RelativeValueOutput,
    analyze_supply_chain_pairs,
    compute_economic_rv_signal,
    compute_pca_stat_arb_signal,
    rolling_ou_halflife,
)

__all__ = [
    "FactorModelResult",
    "OverlayResult",
    "RelativeValueOutput",
    "SignalSuite",
    "analyze_catalyst_event_study",
    "analyze_daily_lead_lag",
    "analyze_intraday_lead_lag",
    "analyze_supply_chain_pairs",
    "apply_regime_and_event_overlay",
    "compute_anchor_shock_series",
    "compute_economic_rv_signal",
    "compute_lead_lag_signal",
    "compute_pca_stat_arb_signal",
    "estimate_kalman_betas",
    "estimate_kalman_pair_spread",
    "estimate_rolling_ols_betas",
    "generate_signal_suite",
    "rolling_ou_halflife",
]
