"""Performance metrics, PnL attribution, regime splits, and publication charts."""

from qrqt.analytics.metrics import (
    compute_performance_metrics,
    compute_pnl_attribution,
    compute_regime_and_catalyst_splits,
)
from qrqt.analytics.plotting import (
    plot_backtest_execution_comparison,
    plot_capacity_and_sensitivity,
    plot_cointegration_and_rv_comparison,
    plot_lead_lag_analysis,
    plot_pnl_attribution_and_regimes,
    plot_universe_timeline_and_adv,
)

__all__ = [
    "compute_performance_metrics",
    "compute_pnl_attribution",
    "compute_regime_and_catalyst_splits",
    "plot_backtest_execution_comparison",
    "plot_capacity_and_sensitivity",
    "plot_cointegration_and_rv_comparison",
    "plot_lead_lag_analysis",
    "plot_pnl_attribution_and_regimes",
    "plot_universe_timeline_and_adv",
]
