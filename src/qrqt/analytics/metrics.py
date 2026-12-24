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
    dd = equity / equity.cummax() - 1.0
    max_dur = cur = 0
    for flag in (dd < -1e-9).to_numpy():
        cur = cur + 1 if flag else 0
        if cur > max_dur:
            max_dur = cur
    return float(dd.min()), max_dur


def _sharpe(ret: pd.Series) -> float:
    sd = float(ret.std(ddof=1))
    return float(ret.mean() / sd * np.sqrt(252.0)) if sd >= 1e-12 and len(ret) >= 5 else 0.0


def _sortino(ret: pd.Series) -> float:
    down = ret[ret < 0.0].to_numpy()
    dd_vol = float(np.sqrt(np.mean(down**2))) if len(down) > 0 else 0.0
    return float(ret.mean() / dd_vol * np.sqrt(252.0)) if dd_vol >= 1e-12 and len(ret) >= 5 else 0.0


def _active_mask(
    bt: BacktestResult,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    active_only: bool = True,
) -> pd.Series:
    idx = bt.dates
    mask = pd.Series(True, index=idx)
    if start_date is not None:
        mask &= idx >= pd.Timestamp(start_date)
    if end_date is not None:
        mask &= idx <= pd.Timestamp(end_date)
    if active_only:
        active_dates = bt.gross_leverage[bt.gross_leverage > 1e-6].index
        if not active_dates.empty:
            mask &= idx >= active_dates[0]
    return mask


def compute_performance_metrics(
    bt: BacktestResult,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    active_only: bool = True,
) -> dict[str, float]:
    """Compute desk-standard performance, risk, turnover, and breakeven cost metrics."""
    mask = _active_mask(bt, start_date, end_date, active_only)
    g, n = bt.gross_returns.loc[mask], bt.net_returns.loc[mask]
    if len(n) < 5:
        return {}

    to, gl = bt.turnover.loc[mask], bt.gross_leverage.loc[mask]
    eq_g, eq_n = (1.0 + g).cumprod(), (1.0 + n).cumprod()
    years = len(n) / 252.0
    gross_cagr = float(eq_g.iloc[-1] ** (1.0 / years) - 1.0) if eq_g.iloc[-1] > 0 else -1.0
    net_cagr = float(eq_n.iloc[-1] ** (1.0 / years) - 1.0) if eq_n.iloc[-1] > 0 else -1.0
    max_dd_g, _ = _max_drawdown_and_duration(eq_g)
    max_dd_n, dd_dur = _max_drawdown_and_duration(eq_n)

    pos, neg = n[n > 0.0], n[n < 0.0]
    avg_daily_to, avg_gross = float(to.mean()), float(gl.mean())
    tot_traded = float((2.0 * to).sum())
    ann_bps = lambda s: float(s.loc[mask].mean() * 252.0 * 10_000.0)  # noqa: E731

    return {
        "n_days": float(len(n)),
        "gross_ann_return": float(g.mean() * 252.0),
        "net_ann_return": float(n.mean() * 252.0),
        "gross_cagr": gross_cagr,
        "net_cagr": net_cagr,
        "ann_vol": float(n.std(ddof=1) * np.sqrt(252.0)),
        "gross_sharpe": _sharpe(g),
        "net_sharpe": _sharpe(n),
        "net_sortino": _sortino(n),
        "calmar": net_cagr / abs(max_dd_n) if max_dd_n < -1e-6 else 0.0,
        "gross_max_dd": max_dd_g,
        "net_max_dd": max_dd_n,
        "max_dd_duration_days": float(dd_dur),
        "hit_rate": float(len(pos) / max(len(pos) + len(neg), 1)),
        "payoff_ratio": float(pos.mean() / abs(neg.mean())) if len(pos) > 0 and len(neg) > 0 else np.nan,
        "ann_turnover": avg_daily_to * 252.0,
        "avg_holding_days": avg_gross / max(2.0 * avg_daily_to, 1e-6) if avg_gross > 0 else 0.0,
        "avg_gross_leverage": avg_gross,
        "avg_net_exposure": float(bt.net_exposure.loc[mask].mean()),
        "ann_total_cost_bps": ann_bps(bt.total_cost),
        "ann_spread_cost_bps": ann_bps(bt.spread_cost),
        "ann_impact_cost_bps": ann_bps(bt.impact_cost),
        "ann_commission_bps": ann_bps(bt.commission_cost),
        "ann_borrow_cost_bps": ann_bps(bt.borrow_cost),
        "ann_financing_cost_bps": ann_bps(bt.financing_cost),
        "breakeven_extra_cost_bps": float(n.sum() / tot_traded * 10_000.0) if tot_traded > 1e-6 else 0.0,
        "avg_fill_rate": float(bt.fill_rate.loc[mask].mean()),
    }


def compute_pnl_attribution(
    bt: BacktestResult,
    dataset: MarketDataset,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Decompose realized portfolio PnL into residual alpha, SMH/QQQ beta, and costs."""
    mask = _active_mask(bt, start_date, end_date, active_only=True)
    y = bt.gross_returns.loc[mask]
    f_cols = [c for c in ("SMH", "QQQ") if c in dataset.returns.columns]
    X_df = dataset.returns.loc[y.index, f_cols].fillna(0.0)

    X = np.column_stack([np.ones(len(y)), X_df.to_numpy(dtype=float)])
    y_np = y.to_numpy(dtype=float)
    params, _, _, _ = np.linalg.lstsq(X, y_np, rcond=None)
    resid = y_np - X @ params
    s2 = float(resid @ resid) / max(len(y_np) - X.shape[1], 1)
    t_stats = params / np.sqrt(np.maximum(np.diag(s2 * np.linalg.pinv(X.T @ X)), 1e-18))

    factor_betas = {fc: float(params[i + 1]) for i, fc in enumerate(f_cols)}
    factor_tstats = {fc: float(t_stats[i + 1]) for i, fc in enumerate(f_cols)}
    factor_contrib = {fc: factor_betas[fc] * float(X_df[fc].mean() * 252.0) for fc in f_cols}
    r2 = 1.0 - float(np.var(resid, ddof=1) / max(np.var(y_np, ddof=1), 1e-12))

    ag_ann = bt.asset_gross_pnl.loc[mask].mean() * 252.0
    an_ann = bt.asset_net_pnl.loc[mask].mean() * 252.0
    all_tkrs = set(dataset.universe.all_tickers)
    by_asset = pd.DataFrame(
        [
            {
                "ticker": tkr,
                "tier": dataset.universe.tier_of(tkr) if tkr in all_tkrs else "hedge_etf",
                "gross_ann_pct": float(ag_ann[tkr] * 100.0),
                "net_ann_pct": float(an_ann[tkr] * 100.0),
                "cost_ann_pct": float((ag_ann[tkr] - an_ann[tkr]) * 100.0),
                "avg_abs_weight_pct": float(bt.executed_weights.loc[mask, tkr].abs().mean() * 100.0),
            }
            for tkr in bt.asset_net_pnl.columns
        ]
    ).sort_values("net_ann_pct", ascending=False)
    by_tier = (
        by_asset.groupby("tier")[["gross_ann_pct", "net_ann_pct", "cost_ann_pct", "avg_abs_weight_pct"]]
        .sum()
        .reset_index()
        .sort_values("net_ann_pct", ascending=False)
    )

    ann_pct = lambda s: float(s.loc[mask].mean() * 252.0 * 100.0)  # noqa: E731
    waterfall = {
        "residual_alpha_ann_pct": float(params[0]) * 252.0 * 100.0,
        "smh_beta_ann_pct": factor_contrib.get("SMH", 0.0) * 100.0,
        "qqq_beta_ann_pct": factor_contrib.get("QQQ", 0.0) * 100.0,
        "gross_ann_pct": ann_pct(bt.gross_returns),
        "spread_cost_ann_pct": -ann_pct(bt.spread_cost),
        "impact_cost_ann_pct": -ann_pct(bt.impact_cost),
        "commission_ann_pct": -ann_pct(bt.commission_cost),
        "borrow_cost_ann_pct": -ann_pct(bt.borrow_cost),
        "financing_cost_ann_pct": -ann_pct(bt.financing_cost),
        "net_ann_pct": ann_pct(bt.net_returns),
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
    bt: BacktestResult, dataset: MarketDataset, in_sample_end: str = "2022-12-31"
) -> pd.DataFrame:
    """Break down strategy performance by IS/OOS, VIX regime, market cycle, and catalyst windows."""
    active_dates = bt.gross_leverage[bt.gross_leverage > 1e-6].index
    if active_dates.empty:
        return pd.DataFrame()
    idx = bt.dates[bt.dates >= active_dates[0]]
    vix = dataset.vix.reindex(idx).ffill().fillna(18.0)
    in_cat = dataset.build_earnings_window_mask(dataset.universe.catalyst_tickers, 0, 2).reindex(idx).any(axis=1)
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
        ("Catalyst Window", "Hyperscaler/Anchor Earnings [0,+2d]", in_cat),
        ("Catalyst Window", "Non-Catalyst Days", ~in_cat),
    ]

    rows = []
    for group, label, mask in splits:
        dates_s = idx[mask.to_numpy()]
        if len(dates_s) < 15:
            continue
        g, n, to = bt.gross_returns.loc[dates_s], bt.net_returns.loc[dates_s], bt.turnover.loc[dates_s]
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
