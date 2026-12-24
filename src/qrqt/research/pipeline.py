"""End-to-end reproducible research & backtesting pipeline orchestrator."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from qrqt.analytics import (
    compute_performance_metrics,
    compute_pnl_attribution,
    compute_regime_and_catalyst_splits,
    plot_backtest_execution_comparison,
    plot_capacity_and_sensitivity,
    plot_cointegration_and_rv_comparison,
    plot_lead_lag_analysis,
    plot_pnl_attribution_and_regimes,
    plot_universe_timeline_and_adv,
)
from qrqt.backtest import BacktestResult, run_backtest, run_closed_loop_backtest
from qrqt.config import (
    ExperimentConfig,
    UniverseConfig,
    load_experiment_config,
    load_universe_config,
)
from qrqt.data import MarketDataset, fetch_or_load_dataset
from qrqt.portfolio import construct_portfolio_weights
from qrqt.signals import (
    analyze_catalyst_event_study,
    analyze_daily_lead_lag,
    analyze_intraday_lead_lag,
    analyze_supply_chain_pairs,
    apply_regime_and_event_overlay,
    generate_signal_suite,
)
from qrqt.signals.factor_model import l1_normalize
from qrqt.signals.relative_value import compute_economic_rv_signal

logger = logging.getLogger(__name__)

ECONOMIC_PAIRS: list[tuple[str, str, str]] = [
    ("COHR", "LITE", "Optical Transceivers & EML Lasers"),
    ("FN", "COHR", "Contract Mfg <-> Transceiver Customer"),
    ("FN", "LITE", "Contract Mfg <-> Optical Peer"),
    ("CRDO", "MRVL", "Optical DSP / SerDes Peers"),
    ("CRDO", "ALAB", "AI Rack High-Speed Interconnects"),
    ("ANET", "CIEN", "AI Ethernet Switching <-> Coherent Optical"),
    ("COHR", "SMH", "Transceivers <-> Semi Benchmark"),
    ("FN", "SMH", "Contract Mfg <-> Semi Benchmark"),
]


def _run_variant(
    signal: pd.DataFrame,
    dataset: MarketDataset,
    factor_betas: dict[str, pd.DataFrame],
    cfg: ExperimentConfig,
    risk_scale: pd.Series | None = None,
) -> BacktestResult:
    return run_closed_loop_backtest(
        signals=signal,
        dataset=dataset,
        factor_betas=factor_betas,
        port_cfg=cfg.portfolio,
        exec_cfg=cfg.execution,
        risk_scale=risk_scale,
    )


def run_capacity_sweep(
    target_weights: pd.DataFrame,
    dataset: MarketDataset,
    cfg: ExperimentConfig,
    navs_m: list[float] | None = None,
) -> pd.DataFrame:
    """Measure net Sharpe and square-root impact drag across portfolio NAV scales."""
    oos_start = pd.Timestamp(cfg.data.in_sample_end) + pd.Timedelta(days=1)
    rows = []
    for nav_m in navs_m or [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0]:
        pc = cfg.portfolio.model_copy(deep=True, update={"nav_usd": nav_m * 1e6})
        bt = run_backtest(target_weights, dataset, pc, cfg.execution)
        m_full, m_oos = compute_performance_metrics(bt), compute_performance_metrics(bt, start_date=oos_start)
        rows.append(
            {
                "nav_usd_m": nav_m,
                "net_sharpe": round(m_full["net_sharpe"], 3),
                "oos_net_sharpe": round(m_oos.get("net_sharpe", 0.0), 3),
                "net_ann_ret_pct": round(m_full["net_ann_return"] * 100.0, 2),
                "ann_impact_bps": round(m_full["ann_impact_cost_bps"], 1),
                "ann_total_cost_bps": round(m_full["ann_total_cost_bps"], 1),
            }
        )
    return pd.DataFrame(rows)


def compute_horizon_ic_table(
    dataset: MarketDataset, factor_residuals: pd.DataFrame, in_sample_end: str
) -> pd.DataFrame:
    """Measure overnight vs. intraday vs. multi-day cross-sectional IC of trailing residuals."""
    trad = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    resid = factor_residuals[trad].where(dataset.pit_mask[trad])
    is_cut = pd.Timestamp(in_sample_end)
    fwds = {
        "overnight_ic": dataset.overnight_returns[trad].shift(-1),
        "intraday_ic": dataset.intraday_returns[trad].shift(-1),
        "fwd_10d_ic": dataset.returns[trad].rolling(10).sum().shift(-10),
        "fwd_21d_ic": dataset.returns[trad].rolling(21).sum().shift(-21),
    }

    rows = []
    for sample_lbl, mask in (("IS (<=2022)", resid.index <= is_cut), ("OOS (2023+)", resid.index > is_cut)):
        r_s = resid.loc[mask]
        for lb in (1, 3, 5, 10, 21, 42, 63, 126):
            feat = r_s.rolling(lb, min_periods=max(1, lb // 2)).sum()
            feat = feat.sub(feat.mean(axis=1), axis=0)
            rows.append(
                {
                    "sample": sample_lbl,
                    "lookback_d": lb,
                    **{k: round(float(feat.corrwith(f.loc[mask], axis=1).mean()), 4) for k, f in fwds.items()},
                }
            )
    return pd.DataFrame(rows)


def run_parameter_sensitivity(
    dataset: MarketDataset,
    cfg: ExperimentConfig,
    precomputed_fm: object | None = None,
    precomputed_ll: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Evaluate walk-forward stability across residual lookback and z-score windows."""
    oos_start = pd.Timestamp(cfg.data.in_sample_end) + pd.Timedelta(days=1)
    if precomputed_fm is None or precomputed_ll is None:
        base_suite = generate_signal_suite(dataset, cfg)
        fm, ll_sig = base_suite.factor_model, base_suite.lead_lag_signal
    else:
        fm, ll_sig = precomputed_fm, precomputed_ll  # type: ignore[assignment]

    ll_norm = l1_normalize(ll_sig)
    bw = cfg.signals.blend_weights
    rows = []
    for lb in (15, 21, 30, 42, 63):
        for zw in (30, 42, 63, 84):
            c = cfg.model_copy(deep=True)
            c.signals.relative_value.residual_lookback = lb
            c.signals.relative_value.zscore_window = zw
            rv_out = compute_economic_rv_signal(dataset, fm.residuals, c.signals.relative_value)
            blended = bw.relative_value * l1_normalize(rv_out.signal) + bw.lead_lag * ll_norm
            ov = apply_regime_and_event_overlay(blended, dataset, c.signals.regime_overlay)
            bt = _run_variant(ov.filtered_signal, dataset, fm.betas, c, risk_scale=ov.vix_scale)
            m_full, m_oos = compute_performance_metrics(bt), compute_performance_metrics(bt, start_date=oos_start)
            rows.append(
                {
                    "residual_lookback": lb,
                    "zscore_window": zw,
                    "gross_sharpe": round(m_full["gross_sharpe"], 3),
                    "net_sharpe": round(m_full["net_sharpe"], 3),
                    "oos_net_sharpe": round(m_oos.get("net_sharpe", 0.0), 3),
                    "net_max_dd_pct": round(m_full["net_max_dd"] * 100.0, 2),
                }
            )
    return pd.DataFrame(rows)


def run_full_research_pipeline(
    universe_cfg: UniverseConfig | None = None,
    exp_cfg: ExperimentConfig | None = None,
    reports_dir: str | Path = "reports",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run data ingestion, exploratory studies, strategy ablations, attribution, and charts."""
    u_cfg, e_cfg = universe_cfg or load_universe_config(), exp_cfg or load_experiment_config()
    out_dir = Path(reports_dir)
    fig_dir, tbl_dir = out_dir / "figures", out_dir / "tables"
    for d in (out_dir, fig_dir, tbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info("Loading market dataset & generating strictly causal signal suite...")
    ds = fetch_or_load_dataset(u_cfg, e_cfg, force_refresh=force_refresh)
    summary_df = ds.universe.summary_table(ds.adj_close, ds.dollar_volume, ds.pit_mask)
    suite = generate_signal_suite(ds, e_cfg)

    # Exploratory Phase 2 research diagnostics
    logger.info("Running lead-lag, catalyst, and cointegration studies...")
    intraday_ll = analyze_intraday_lead_lag(
        ds.intraday_close, e_cfg.signals.lead_lag.anchors, [t for t in ds.universe.tradable_tickers if t != "AVGO"]
    )
    daily_ll = analyze_daily_lead_lag(ds, suite.factor_model.residuals, e_cfg.signals.lead_lag.anchors)
    catalyst_ev = analyze_catalyst_event_study(ds, suite.factor_model.residuals, ds.universe.catalyst_tickers)
    pairs_df = analyze_supply_chain_pairs(ds, ECONOMIC_PAIRS)
    horizon_ic_df = compute_horizon_ic_table(ds, suite.factor_model.residuals, e_cfg.data.in_sample_end)

    # Core strategy & ablation backtests (closed-loop QP on live drifted holdings + VIX risk scale)
    logger.info("Running closed-loop strategy variants and execution ablations...")
    vix_scale = suite.overlay.vix_scale
    bt_primary_aggr = _run_variant(suite.final_signal, ds, suite.factor_model.betas, e_cfg, risk_scale=vix_scale)

    cfg_pass = e_cfg.model_copy(deep=True)
    cfg_pass.execution.execution_mode = "passive"
    bt_primary_pass = _run_variant(suite.final_signal, ds, suite.factor_model.betas, cfg_pass, risk_scale=vix_scale)

    cfg_vwap = e_cfg.model_copy(deep=True)
    cfg_vwap.execution.fill_price_mode = "next_vwap"
    bt_primary_vwap = _run_variant(suite.final_signal, ds, suite.factor_model.betas, cfg_vwap, risk_scale=vix_scale)

    def _with_overlay(sig: pd.DataFrame) -> BacktestResult:
        ov = apply_regime_and_event_overlay(sig, ds, e_cfg.signals.regime_overlay)
        return _run_variant(ov.filtered_signal, ds, suite.factor_model.betas, e_cfg, risk_scale=ov.vix_scale)

    bt_econ_rv = _with_overlay(suite.rv_output.signal)
    bt_lead_lag = _with_overlay(suite.lead_lag_signal)
    bt_pca = _with_overlay(suite.pca_signal)
    bt_no_overlay = _run_variant(suite.blended_raw_signal, ds, suite.factor_model.betas, e_cfg, risk_scale=None)

    cfg_ols = e_cfg.model_copy(deep=True)
    cfg_ols.signals.factor_model.method = "ols"
    suite_ols = generate_signal_suite(ds, cfg_ols)
    bt_ols = _run_variant(
        suite_ols.final_signal, ds, suite_ols.factor_model.betas, cfg_ols, risk_scale=suite_ols.overlay.vix_scale
    )

    is_end = e_cfg.data.in_sample_end
    oos_start = (pd.Timestamp(is_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    variants: dict[str, BacktestResult] = {
        "Blended (Primary, Aggr Open)": bt_primary_aggr,
        "Blended (Passive Limit Sim)": bt_primary_pass,
        "Blended (Aggr Next-VWAP)": bt_primary_vwap,
        "Economic Supply-Chain RV Only": bt_econ_rv,
        "Pure Lead-Lag Only": bt_lead_lag,
        "Pure Statistical PCA Benchmark": bt_pca,
        "Blended (No Earnings/VIX Filter)": bt_no_overlay,
        "Blended (Rolling OLS vs Kalman)": bt_ols,
    }

    comp_rows = []
    for name, bt in variants.items():
        m_all = compute_performance_metrics(bt)
        m_is = compute_performance_metrics(bt, end_date=is_end)
        m_oos = compute_performance_metrics(bt, start_date=oos_start)
        comp_rows.append(
            {
                "strategy": name,
                "gross_sharpe": round(m_all["gross_sharpe"], 2),
                "net_sharpe": round(m_all["net_sharpe"], 2),
                "is_net_sharpe": round(m_is.get("net_sharpe", 0.0), 2),
                "oos_net_sharpe": round(m_oos.get("net_sharpe", 0.0), 2),
                "net_cagr_pct": round(m_all["net_cagr"] * 100.0, 2),
                "ann_vol_pct": round(m_all["ann_vol"] * 100.0, 2),
                "net_sortino": round(m_all["net_sortino"], 2),
                "net_max_dd_pct": round(m_all["net_max_dd"] * 100.0, 2),
                "hit_rate_pct": round(m_all["hit_rate"] * 100.0, 1),
                "avg_hold_days": round(m_all["avg_holding_days"], 1),
                "ann_turnover": round(m_all["ann_turnover"], 1),
                "cost_drag_bps_yr": round(m_all["ann_total_cost_bps"], 0),
                "breakeven_extra_bps": round(m_all["breakeven_extra_cost_bps"], 1),
            }
        )
    comparison_df = pd.DataFrame(comp_rows)

    attribution = compute_pnl_attribution(bt_primary_aggr, ds)
    regime_df = compute_regime_and_catalyst_splits(bt_primary_aggr, ds, in_sample_end=is_end)

    logger.info("Running capacity sweep and parameter sensitivity grid...")
    port_primary = construct_portfolio_weights(
        suite.final_signal, ds, suite.factor_model.betas, e_cfg.portfolio, risk_scale=vix_scale
    )
    capacity_df = run_capacity_sweep(port_primary.target_weights, ds, e_cfg)
    sensitivity_df = run_parameter_sensitivity(ds, e_cfg, suite.factor_model, suite.lead_lag_signal)

    # Persist CSV tables
    for fname, df in (
        ("universe_summary.csv", summary_df),
        ("intraday_lead_lag.csv", intraday_ll),
        ("daily_lead_lag.csv", daily_ll),
        ("catalyst_event_study.csv", catalyst_ev),
        ("cointegration_pairs.csv", pairs_df),
        ("horizon_ic_decomposition.csv", horizon_ic_df),
        ("strategy_comparison.csv", comparison_df),
        ("pnl_by_asset.csv", attribution["by_asset"]),
        ("pnl_by_tier.csv", attribution["by_tier"]),
        ("regime_splits.csv", regime_df),
        ("capacity_sweep.csv", capacity_df),
        ("parameter_sensitivity.csv", sensitivity_df),
    ):
        df.to_csv(tbl_dir / fname, index=False)

    # Render all 6 publication-grade charts
    logger.info("Rendering publication charts to %s...", fig_dir)
    plot_universe_timeline_and_adv(ds, summary_df, fig_dir / "01_universe_timeline_and_tiers.png")
    plot_lead_lag_analysis(intraday_ll, daily_ll, catalyst_ev, fig_dir / "02_lead_lag_analysis.png")
    plot_cointegration_and_rv_comparison(ds, suite.rv_output.ou_halflife, bt_econ_rv, bt_pca, is_end, fig_dir / "03_cointegration_and_rv_spreads.png")
    plot_backtest_execution_comparison(bt_primary_aggr, bt_primary_pass, bt_primary_vwap, bt_no_overlay, is_end, fig_dir / "04_backtest_gross_vs_net_and_execution.png")
    plot_pnl_attribution_and_regimes(attribution, regime_df, fig_dir / "05_pnl_attribution_and_regimes.png")
    plot_capacity_and_sensitivity(capacity_df, sensitivity_df, fig_dir / "06_capacity_and_sensitivity.png")

    summary_payload = {
        "date_range": [ds.adj_close.index.min().strftime("%Y-%m-%d"), ds.adj_close.index.max().strftime("%Y-%m-%d")],
        "in_sample_end": is_end,
        "primary_full": compute_performance_metrics(bt_primary_aggr),
        "primary_is": compute_performance_metrics(bt_primary_aggr, end_date=is_end),
        "primary_oos": compute_performance_metrics(bt_primary_aggr, start_date=oos_start),
        "attribution_waterfall": attribution["waterfall"],
        "attribution_factor_betas": attribution["factor_betas"],
        "attribution_factor_tstats": attribution["factor_tstats"],
        "attribution_alpha_tstat": attribution["alpha_tstat"],
        "attribution_factor_r2": attribution["factor_r2"],
    }
    (tbl_dir / "summary_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "dataset": ds,
        "suite": suite,
        "variants": variants,
        "comparison_df": comparison_df,
        "attribution": attribution,
        "regime_df": regime_df,
        "capacity_df": capacity_df,
        "sensitivity_df": sensitivity_df,
        "pairs_df": pairs_df,
        "summary_payload": summary_payload,
    }
