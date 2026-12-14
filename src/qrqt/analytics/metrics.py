"""Performance metrics, factor & cost PnL attribution, and regime diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from qrqt.backtest.engine import BacktestResult
from qrqt.data.dataset import MarketDataset


def _max_drawdown_and_duration(equity: pd.Series) -> tuple[float, int]:
    """Return (max_drawdown_fraction_negative, max_underwater_duration_days)."""
    if equity.empty:
        return 0.0, 0
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min())

    underwater = dd < -1e-9
    max_dur = 0
    cur = 0
    for flag in underwater.to_numpy():
        if flag:
            cur += 1
            if cur > max_dur:
                max_dur = cur
        else:
            cur = 0
    return max_dd, max_dur


def _sharpe(ret: pd.Series) -> float:
    sd = float(ret.std(ddof=1))
    if sd < 1e-12 or len(ret) < 5:
        return 0.0
    return float(ret.mean() / sd * np.sqrt(252.0))


def _sortino(ret: pd.Series) -> float:
    down = ret[ret < 0.0]
    dd_vol = float(np.sqrt(np.mean(down.to_numpy() ** 2))) if len(down) > 0 else 0.0
    if dd_vol < 1e-12 or len(ret) < 5:
        return 0.0
    return float(ret.mean() / dd_vol * np.sqrt(252.0))


def compute_performance_metrics(
    bt: BacktestResult,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    active_only: bool = True,
) -> dict[str, float]:
    """Compute desk-standard performance, risk, turnover, and breakeven cost metrics."""
    idx = bt.dates
    mask = pd.Series(True, index=idx)
    if start_date is not None:
        mask &= idx >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= idx <= pd.Timestamp(end_date)

    # Start evaluation from first active trading day to avoid flat warmup padding
    if active_only:
        active_dates = bt.gross_leverage[bt.gross_leverage > 1e-6].index
        if not active_dates.empty:
            mask &= idx >= active_dates[0]

    g = bt.gross_returns.loc[mask]
    n = bt.net_returns.loc[mask]
    tc = bt.total_cost.loc[mask]
    to = bt.turnover.loc[mask]
    gl = bt.gross_leverage.loc[mask]
    ne = bt.net_exposure.loc[mask]
    fr = bt.fill_rate.loc[mask]

    n_days = len(n)
    if n_days < 5:
        return {}

    eq_g = (1.0 + g).cumprod()
    eq_n = (1.0 + n).cumprod()
    years = n_days / 252.0

    gross_cagr = float(eq_g.iloc[-1] ** (1.0 / years) - 1.0) if eq_g.iloc[-1] > 0 else -1.0
    net_cagr = float(eq_n.iloc[-1] ** (1.0 / years) - 1.0) if eq_n.iloc[-1] > 0 else -1.0
    gross_ann_ret = float(g.mean() * 252.0)
    net_ann_ret = float(n.mean() * 252.0)
    ann_vol = float(n.std(ddof=1) * np.sqrt(252.0))

    max_dd_g, _ = _max_drawdown_and_duration(eq_g)
    max_dd_n, dd_dur = _max_drawdown_and_duration(eq_n)

    pos = n[n > 0.0]
    neg = n[n < 0.0]
    hit_rate = float(len(pos) / max(len(pos) + len(neg), 1))
    payoff = float(pos.mean() / abs(neg.mean())) if len(pos) > 0 and len(neg) > 0 else np.nan

    avg_daily_to = float(to.mean())
    ann_turnover = avg_daily_to * 252.0
    avg_gross = float(gl.mean())
    # Average holding period (trading days): avg_gross / (2 * avg_one_way_turnover)
    avg_holding_days = avg_gross / max(2.0 * avg_daily_to, 1e-6) if avg_gross > 0 else 0.0

    # Breakeven extra cost per dollar traded (bps) before net mean return hits 0
    total_traded_notional = float((2.0 * to).sum())
    breakeven_extra_bps = (
        float(n.sum() / total_traded_notional * 10_000.0)
        if total_traded_notional > 1e-6
        else 0.0
    )

    return {
        "n_days": float(n_days),
        "gross_ann_return": gross_ann_ret,
        "net_ann_return": net_ann_ret,
        "gross_cagr": gross_cagr,
        "net_cagr": net_cagr,
        "ann_vol": ann_vol,
        "gross_sharpe": _sharpe(g),
        "net_sharpe": _sharpe(n),
        "net_sortino": _sortino(n),
        "calmar": net_cagr / abs(max_dd_n) if max_dd_n < -1e-6 else 0.0,
        "gross_max_dd": max_dd_g,
        "net_max_dd": max_dd_n,
        "max_dd_duration_days": float(dd_dur),
        "hit_rate": hit_rate,
        "payoff_ratio": payoff,
        "ann_turnover": ann_turnover,
        "avg_holding_days": avg_holding_days,
        "avg_gross_leverage": avg_gross,
        "avg_net_exposure": float(ne.mean()),
        "ann_total_cost_bps": float(tc.mean() * 252.0 * 10_000.0),
        "ann_spread_cost_bps": float(bt.spread_cost.loc[mask].mean() * 252.0 * 10_000.0),
        "ann_impact_cost_bps": float(bt.impact_cost.loc[mask].mean() * 252.0 * 10_000.0),
        "ann_commission_bps": float(bt.commission_cost.loc[mask].mean() * 252.0 * 10_000.0),
        "ann_borrow_cost_bps": float(bt.borrow_cost.loc[mask].mean() * 252.0 * 10_000.0),
        "breakeven_extra_cost_bps": breakeven_extra_bps,
        "avg_fill_rate": float(fr.mean()),
    }


def compute_pnl_attribution(
    bt: BacktestResult,
    dataset: MarketDataset,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Decompose realized portfolio PnL into residual alpha, SMH/QQQ beta, and costs.

    Runs ex-post OLS regression:
        gross_ret_t = alpha_t + beta_SMH * r_{SMH, t} + beta_QQQ * r_{QQQ, t} + eps_t
    So:
        gross_ann_ret = residual_alpha_ann + beta_SMH * mean(r_SMH)*252 + beta_QQQ * mean(r_QQQ)*252
        net_ann_ret   = gross_ann_ret - spread - impact - commission - borrow
    """
    active_dates = bt.gross_leverage[bt.gross_leverage > 1e-6].index
    idx = bt.dates
    mask = pd.Series(True, index=idx)
    if not active_dates.empty:
        mask &= idx >= active_dates[0]
    if start_date is not None:
        mask &= idx >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= idx <= pd.Timestamp(end_date)

    y = bt.gross_returns.loc[mask]
    f_cols = [c for c in ["SMH", "QQQ"] if c in dataset.returns.columns]
    X_df = dataset.returns.loc[y.index, f_cols].fillna(0.0)

    X = np.column_stack([np.ones(len(y)), X_df.to_numpy(dtype=float)])
    y_np = y.to_numpy(dtype=float)
    params, _, _, _ = np.linalg.lstsq(X, y_np, rcond=None)
    resid = y_np - X @ params

    # OLS standard errors for alpha and factor betas
    dof = max(len(y_np) - X.shape[1], 1)
    s2 = float(resid @ resid) / dof
    cov_b = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov_b), 1e-18))
    t_stats = params / se

    alpha_daily = float(params[0])
    factor_contrib_ann: dict[str, float] = {}
    factor_betas: dict[str, float] = {}
    factor_tstats: dict[str, float] = {}
    for i, fc in enumerate(f_cols):
        b = float(params[i + 1])
        factor_betas[fc] = b
        factor_tstats[fc] = float(t_stats[i + 1])
        factor_contrib_ann[fc] = b * float(X_df[fc].mean() * 252.0)

    r2 = 1.0 - float(np.var(resid, ddof=1) / max(np.var(y_np, ddof=1), 1e-12))

    # Per-asset and per-tier cumulative & annualized PnL
    asset_gross_ann = bt.asset_gross_pnl.loc[mask].mean() * 252.0
    asset_net_ann = bt.asset_net_pnl.loc[mask].mean() * 252.0
    asset_rows = []
    for tkr in bt.asset_net_pnl.columns:
        tier = (
            dataset.universe.tier_of(tkr)
            if tkr in dataset.universe.all_tickers
            else "hedge_etf"
        )
        avg_abs_w = float(bt.executed_weights.loc[mask, tkr].abs().mean())
        asset_rows.append(
            {
                "ticker": tkr,
                "tier": tier,
                "gross_ann_pct": float(asset_gross_ann[tkr] * 100.0),
                "net_ann_pct": float(asset_net_ann[tkr] * 100.0),
                "cost_ann_pct": float((asset_gross_ann[tkr] - asset_net_ann[tkr]) * 100.0),
                "avg_abs_weight_pct": avg_abs_w * 100.0,
            }
        )
    by_asset = pd.DataFrame(asset_rows).sort_values("net_ann_pct", ascending=False)
    by_tier = (
        by_asset.groupby("tier")[["gross_ann_pct", "net_ann_pct", "cost_ann_pct", "avg_abs_weight_pct"]]
        .sum()
        .reset_index()
        .sort_values("net_ann_pct", ascending=False)
    )

    waterfall = {
        "residual_alpha_ann_pct": alpha_daily * 252.0 * 100.0,
        "smh_beta_ann_pct": factor_contrib_ann.get("SMH", 0.0) * 100.0,
        "qqq_beta_ann_pct": factor_contrib_ann.get("QQQ", 0.0) * 100.0,
        "gross_ann_pct": float(y.mean() * 252.0 * 100.0),
        "spread_cost_ann_pct": -float(bt.spread_cost.loc[mask].mean() * 252.0 * 100.0),
        "impact_cost_ann_pct": -float(bt.impact_cost.loc[mask].mean() * 252.0 * 100.0),
        "commission_ann_pct": -float(bt.commission_cost.loc[mask].mean() * 252.0 * 100.0),
        "borrow_cost_ann_pct": -float(bt.borrow_cost.loc[mask].mean() * 252.0 * 100.0),
        "net_ann_pct": float(bt.net_returns.loc[mask].mean() * 252.0 * 100.0),
    }

    return {
        "waterfall": waterfall,
        "alpha_tstat": float(t_stats[0]),
        "factor_betas": factor_betas,
        "factor_tstats": factor_tstats,
        "factor_r2": r2,
        "by_asset": by_asset,
        "by_tier": by_tier,
    }


def compute_regime_and_catalyst_splits(
    bt: BacktestResult,
    dataset: MarketDataset,
    in_sample_end: str = "2022-12-31",
) -> pd.DataFrame:
    """Break down strategy performance by IS/OOS, VIX regime, market cycle, and catalyst windows."""
    active_dates = bt.gross_leverage[bt.gross_leverage > 1e-6].index
    if active_dates.empty:
        return pd.DataFrame()
    start_act = active_dates[0]
    idx = bt.dates[bt.dates >= start_act]

    vix = dataset.vix.reindex(idx).ffill().fillna(18.0)

    # Hyperscaler + Mega-Semi catalyst windows ([E, E+2])
    cat_tickers = dataset.universe.catalyst_tickers
    cat_mask_df = dataset.build_earnings_window_mask(
        tickers=cat_tickers, days_before=0, days_after=2
    ).reindex(idx)
    in_catalyst = cat_mask_df.any(axis=1)

    is_cut = pd.Timestamp(in_sample_end)
    splits: list[tuple[str, str, pd.Series]] = [
        ("Walk-Forward Split", f"In-Sample (<= {in_sample_end})", pd.Series(idx <= is_cut, index=idx)),
        ("Walk-Forward Split", f"Out-of-Sample (> {in_sample_end})", pd.Series(idx > is_cut, index=idx)),
        ("Volatility Regime", "Low VIX (< 16)", vix < 16.0),
        ("Volatility Regime", "Normal VIX (16 - 24)", (vix >= 16.0) & (vix <= 24.0)),
        ("Volatility Regime", "High VIX (> 24)", vix > 24.0),
        ("Market Cycle", "Pre-AI Cycle (2018-2021)", pd.Series(idx.year <= 2021, index=idx)),
        ("Market Cycle", "Semi Bear Market (2022)", pd.Series(idx.year == 2022, index=idx)),
        ("Market Cycle", "AI Optics Boom (2023-2024)", pd.Series((idx.year >= 2023) & (idx.year <= 2024), index=idx)),
        ("Market Cycle", "Maturation & Vol (2025-2026)", pd.Series(idx.year >= 2025, index=idx)),
        ("Catalyst Window", "Hyperscaler/Anchor Earnings [0,+2d]", in_catalyst),
        ("Catalyst Window", "Non-Catalyst Days", ~in_catalyst),
    ]

    rows = []
    for group, label, mask in splits:
        dates_s = idx[mask.to_numpy()]
        if len(dates_s) < 15:
            continue
        g = bt.gross_returns.loc[dates_s]
        n = bt.net_returns.loc[dates_s]
        to = bt.turnover.loc[dates_s]
        rows.append(
            {
                "category": group,
                "regime": label,
                "n_days": len(dates_s),
                "gross_ann_ret_pct": round(float(g.mean() * 252.0 * 100.0), 2),
                "net_ann_ret_pct": round(float(n.mean() * 252.0 * 100.0), 2),
                "ann_vol_pct": round(float(n.std(ddof=1) * np.sqrt(252.0) * 100.0), 2),
                "gross_sharpe": round(_sharpe(g), 2),
                "net_sharpe": round(_sharpe(n), 2),
                "hit_rate_pct": round(float((n > 0).mean() * 100.0), 1),
                "ann_turnover": round(float(to.mean() * 252.0), 1),
            }
        )
    return pd.DataFrame(rows)
