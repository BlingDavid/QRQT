"""Publication-grade trading-desk charts saved to reports/figures/."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qrqt.backtest.engine import BacktestResult
from qrqt.data.dataset import MarketDataset
from qrqt.signals.factor_model import estimate_kalman_pair_spread

plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FAFAFA", "axes.edgecolor": "#CCCCCC",
        "axes.grid": True, "grid.color": "#E5E5E5", "grid.linestyle": "--", "grid.linewidth": 0.6,
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "legend.fontsize": 8.5, "legend.framealpha": 0.92, "savefig.dpi": 180, "savefig.bbox": "tight",
    }
)

PALETTE = {
    "navy": "#1B365D", "teal": "#008080", "amber": "#D97706", "crimson": "#B91C1C",
    "slate": "#475569", "purple": "#6D28D9", "emerald": "#047857", "gray": "#94A3B8",
}


def _save_fig(fig: Any, out_path: Path, suptitle: str | None = None, y: float = 1.02) -> None:
    if suptitle:
        fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=y)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _fmt_years(ax: Any, step: int = 2) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _draw_heatmap(
    ax: Any,
    arr: np.ndarray,
    xlabels: list[str],
    ylabels: list[str],
    text_fn: Callable[[int, int], tuple[str, bool] | None],
    cmap: str,
    vlim: float,
    cbar_label: str,
    fontsize: float = 7.8,
    bold: bool = False,
) -> None:
    im = ax.imshow(arr, cmap=cmap, vmin=-vlim, vmax=vlim, aspect="auto")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=8)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8.5)
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            res = text_fn(r, c)
            if res is not None:
                txt, is_dark = res
                ax.text(
                    c, r, txt, ha="center", va="center", fontsize=fontsize,
                    fontweight="bold" if bold else "normal", color="white" if is_dark else "black",
                )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(cbar_label)


def plot_universe_timeline_and_adv(
    dataset: MarketDataset, summary_df: pd.DataFrame, out_path: Path
) -> None:
    """Figure 1: Point-in-time eligibility timeline & AI-era ADV liquidity shift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    trad = dataset.universe.tradable_tickers
    pit = dataset.pit_mask[trad]
    tier_colors = {
        "transceivers_lasers": PALETTE["crimson"], "dsp_serdes": PALETTE["navy"],
        "contract_mfg": PALETTE["amber"], "networking_fiber": PALETTE["teal"],
    }

    for i, tkr in enumerate(trad):
        vals = pit[tkr].to_numpy(dtype=bool)
        changes = np.diff(np.concatenate(([False], vals, [False])).astype(int))
        starts, ends = np.where(changes == 1)[0], np.where(changes == -1)[0]
        col = tier_colors.get(dataset.universe.tier_of(tkr), PALETTE["slate"])
        for s_i, e_i in zip(starts, ends, strict=True):
            ax1.hlines(i, pit.index[s_i], pit.index[min(e_i, len(pit) - 1)], colors=col, linewidth=6.5, alpha=0.88)

    ax1.set(yticks=range(len(trad)), title="A. Strict Point-in-Time Tradable Eligibility (Post-IPO + Warmup + ADV)", xlabel="Date")
    ax1.set_yticklabels([f"{t} ({dataset.universe.tier_of(t).split('_')[0]})" for t in trad])
    ax1.invert_yaxis()
    _fmt_years(ax1, 2)

    sub = summary_df[summary_df["ticker"].isin(trad)].set_index("ticker").reindex(trad)
    y_pos, h = np.arange(len(trad)), 0.36
    ax2.barh(y_pos - h / 2, sub["median_adv_usd_m"], height=h, color=PALETTE["slate"], alpha=0.75, label="Full-Sample Median ADV ($M)")
    ax2.barh(y_pos + h / 2, sub["recent_63d_adv_usd_m"], height=h, color=PALETTE["teal"], alpha=0.90, label="Recent 63d ADV ($M)")
    ax2.axvline(10.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.1, label="$10M PIT Filter")
    ax2.set(xscale="log", yticks=y_pos, yticklabels=trad, xlabel="Daily Dollar Volume ($M, log scale)", title="B. Liquidity Regime Shift: AI Optical Stack ADV Expansion")
    ax2.invert_yaxis()
    ax2.legend(loc="lower right")
    _save_fig(fig, out_path, "AI Optical Interconnect Stack: Point-in-Time Universe & Liquidity Profile", y=1.02)


def plot_lead_lag_analysis(
    intraday_ll: pd.DataFrame, daily_ll: pd.DataFrame, catalyst_ev: pd.DataFrame, out_path: Path
) -> None:
    """Figure 2: Intraday 15m lead-lag, Daily impulse-response t-stats, and Catalyst CAR."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    if not intraday_ll.empty:
        piv = intraday_ll.pivot(index="lag_bars", columns="target", values="corr")
        for col in ("COHR", "LITE", "FN", "CRDO", "ALAB"):
            if col in piv.columns:
                ax.plot(piv.index, piv[col], alpha=0.45, linewidth=1.2, label=col)
        ax.plot(piv.index, piv.mean(axis=1).values, color=PALETTE["navy"], linewidth=2.5, marker="o", markersize=4, label="Optics Avg")
        sig_band = 1.96 / np.sqrt(max(intraday_ll["n_obs"].median(), 30))
        ax.axhline(sig_band, color=PALETTE["crimson"], linestyle=":", linewidth=1.0, label="±95% CI")
        ax.axhline(-sig_band, color=PALETTE["crimson"], linestyle=":", linewidth=1.0)
        ax.axvline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax.set(title="A. 15m Intraday Cross-Correlation\n(NVDA/AVGO/SMH → Optics)", xlabel="Lag k (15-min bars; k > 0 means Anchor leads)", ylabel="Within-Session Correlation")
    ax.legend(ncol=2, loc="upper right", fontsize=7.5)

    ax = axes[1]
    if not daily_ll.empty:
        piv_t = daily_ll.pivot(index="ticker", columns="horizon", values="t_stat")
        cols = [c for c in ("t+1_overnight", "t+1_intraday", "t+1d_resid", "t+3d_resid", "t+5d_resid") if c in piv_t.columns]
        piv_t = piv_t[cols]
        arr_t = piv_t.to_numpy(dtype=float)
        _draw_heatmap(
            ax, arr_t, [c.replace("_", "\n") for c in cols], list(piv_t.index),
            lambda r, c: (f"{arr_t[r, c]:+.1f}", abs(arr_t[r, c]) > 1.8) if np.isfinite(arr_t[r, c]) else None,
            "RdBu_r", 3.0, "t-statistic", fontsize=7.5,
        )
    ax.set_title("B. Daily Anchor Shock Propagation\n(Local Projection t-stats)")

    ax = axes[2]
    if not catalyst_ev.empty:
        grp = catalyst_ev.groupby(["direction", "rel_day"])["optics_car"]
        mean_car, se_car = grp.mean().unstack(0) * 10_000.0, grp.sem().unstack(0) * 10_000.0
        for col, color, lbl in (
            ("positive_shock", PALETTE["emerald"], "Positive Catalyst Surprise"),
            ("negative_shock", PALETTE["crimson"], "Negative Catalyst Surprise"),
        ):
            if col in mean_car.columns:
                x, y, s = mean_car.index.to_numpy(), mean_car[col].to_numpy(), se_car[col].to_numpy()
                ax.plot(x, y, color=color, linewidth=2.2, marker="o", markersize=4, label=lbl)
                ax.fill_between(x, y - 1.64 * s, y + 1.64 * s, color=color, alpha=0.15)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
        ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set(title="C. Optics Residual CAR Around\nHyperscaler / Anchor Earnings", xlabel="Trading Days Relative to Earnings (t = 0)", ylabel="Cumulative Residual Return (bps)")
    ax.legend(loc="upper left", fontsize=8)
    _save_fig(fig, out_path, "Hypothesis 1: Cross-Tier Lead-Lag & Catalyst Propagation Diagnostics", y=1.03)


def plot_cointegration_and_rv_comparison(
    dataset: MarketDataset,
    ou_halflife: pd.DataFrame,
    bt_econ_rv: BacktestResult,
    bt_pca: BacktestResult,
    in_sample_end: str,
    out_path: Path,
) -> None:
    """Figure 3: Kalman dynamic hedge ratio, OU half-life distribution, Economic RV vs PCA."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    lp_cohr, lp_lite = np.log(dataset.adj_close["COHR"]).dropna(), np.log(dataset.adj_close["LITE"]).dropna()
    kf = estimate_kalman_pair_spread(lp_cohr, lp_lite)
    common = pd.concat([lp_cohr.rename("y"), lp_lite.rename("x")], axis=1).dropna()
    ols_slope, _ = np.polyfit(common["x"], common["y"], 1)
    ax.plot(kf.index, kf["beta"], color=PALETTE["navy"], linewidth=1.6, label="Kalman Dynamic β(t)")
    ax.axhline(ols_slope, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label=f"Static OLS β = {ols_slope:.2f}")
    ax.axvline(pd.Timestamp("2022-07-01"), color=PALETTE["amber"], linestyle=":", linewidth=1.3, label="IIVI→COHR Merger")
    ax.set(title="A. Dynamic Kalman vs Static OLS\nHedge Ratio (COHR vs LITE)", ylabel="Log-Price Hedge Ratio β")
    _fmt_years(ax, 2)
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    med_hl = ou_halflife.replace([np.inf, -np.inf], np.nan).median().dropna().sort_values()
    ax.barh(med_hl.index, med_hl.values, color=[PALETTE["teal"] if v <= 35.0 else PALETTE["amber"] for v in med_hl.values], alpha=0.88)
    ax.axvline(35.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.1, label="OU Gate Cutoff (35d)")
    ax.set(title="B. Causal Rolling OU Half-Life\n(Undamped Cumulative Residual Spreads)", xlabel="Median Half-Life (Trading Days)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[2]
    ax.plot(bt_econ_rv.dates, bt_econ_rv.equity_net, color=PALETTE["navy"], linewidth=2.0, label="Economic Tier RV (Net)")
    ax.plot(bt_pca.dates, bt_pca.equity_net, color=PALETTE["purple"], linewidth=1.8, linestyle="--", label="Pure Statistical PCA (Net)")
    ax.axvline(pd.Timestamp(in_sample_end), color=PALETTE["crimson"], linestyle=":", linewidth=1.3, label="IS / OOS Split")
    ax.axhline(1.0, color="#888888", linewidth=0.8)
    ax.set(title="C. Economic Supply-Chain RV vs.\nPure Statistical PCA Benchmark", ylabel="Cumulative Net Equity (Start = 1.0)")
    _fmt_years(ax, 2)
    ax.legend(loc="upper left", fontsize=8)
    _save_fig(fig, out_path, "Hypothesis 2: Supply-Chain Relative Value vs. Purely Statistical Stat Arb", y=1.03)


def plot_backtest_execution_comparison(
    bt_aggr: BacktestResult,
    bt_pass: BacktestResult,
    bt_vwap: BacktestResult,
    bt_no_overlay: BacktestResult,
    in_sample_end: str,
    out_path: Path,
) -> None:
    """Figure 4: Gross vs Net equity, Passive vs Aggressive execution, Drawdown & Rolling Sharpe."""
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0, 1.0]})
    split_dt = pd.Timestamp(in_sample_end)

    ax = axes[0]
    for dates, eq, col, lw, ls, alpha, lbl in (
        (bt_aggr.dates, bt_aggr.equity_gross, PALETTE["slate"], 1.5, "--", 1.0, "Gross (Zero Costs)"),
        (bt_aggr.dates, bt_aggr.equity_net, PALETTE["navy"], 2.2, "-", 1.0, "Net — Aggressive (Next Open)"),
        (bt_vwap.dates, bt_vwap.equity_net, PALETTE["teal"], 1.7, "-", 1.0, "Net — Aggressive (Next VWAP)"),
        (bt_pass.dates, bt_pass.equity_net, PALETTE["emerald"], 1.7, "-.", 1.0, "Net — Passive Limit Sim"),
        (bt_no_overlay.dates, bt_no_overlay.equity_net, PALETTE["amber"], 1.4, "-", 0.8, "Net — No Earnings/VIX Overlay"),
    ):
        ax.plot(dates, eq, color=col, linewidth=lw, linestyle=ls, alpha=alpha, label=lbl)
    ax.axvline(split_dt, color=PALETTE["crimson"], linestyle=":", linewidth=1.5, label="IS / OOS Split (2022-12-31)")
    ax.axvspan(split_dt, bt_aggr.dates[-1], color="#EFF6FF", alpha=0.45)
    ax.set(ylabel="Cumulative Equity (Start = 1.0)", title="A. Market-Neutral AI Optics Engine: Gross vs. Net & Execution Assumptions")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax = axes[1]
    dd_aggr = (bt_aggr.equity_net / bt_aggr.equity_net.cummax() - 1.0) * 100.0
    dd_no_ov = (bt_no_overlay.equity_net / bt_no_overlay.equity_net.cummax() - 1.0) * 100.0
    ax.fill_between(bt_aggr.dates, dd_aggr, 0.0, color=PALETTE["navy"], alpha=0.35, label="With Regime/Earnings Overlay")
    ax.plot(bt_no_overlay.dates, dd_no_ov, color=PALETTE["amber"], linewidth=1.2, linestyle="--", label="Without Overlay")
    ax.axvline(split_dt, color=PALETTE["crimson"], linestyle=":", linewidth=1.3)
    ax.set(ylabel="Drawdown (%)", title="B. Net Underwater Drawdown Profile")
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[2]
    r_net = bt_aggr.net_returns
    roll_sr = (r_net.rolling(126).mean() / r_net.rolling(126).std().replace(0.0, np.nan)) * np.sqrt(252.0)
    ax.plot(bt_aggr.dates, roll_sr, color=PALETTE["teal"], linewidth=1.6, label="126d Rolling Net Sharpe")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.axhline(1.0, color=PALETTE["emerald"], linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(split_dt, color=PALETTE["crimson"], linestyle=":", linewidth=1.3)
    ax.set(ylabel="Rolling Sharpe", xlabel="Date", title="C. Rolling 6-Month Net Sharpe Ratio")
    _fmt_years(ax, 1)
    _save_fig(fig, out_path)


def plot_pnl_attribution_and_regimes(
    attribution: dict[str, Any], regime_df: pd.DataFrame, out_path: Path
) -> None:
    """Figure 5: Annualized PnL Waterfall, Per-Ticker Net PnL, and Regime Sharpe Splits."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    ax = axes[0]
    wf = attribution["waterfall"]
    wf_items = [
        ("Resid.\nAlpha", "residual_alpha_ann_pct"), ("SMH\nBeta", "smh_beta_ann_pct"),
        ("QQQ\nBeta", "qqq_beta_ann_pct"), ("Spread", "spread_cost_ann_pct"),
        ("Market\nImpact", "impact_cost_ann_pct"), ("Comm.", "commission_ann_pct"),
        ("Borrow", "borrow_cost_ann_pct"), ("Fin.", "financing_cost_ann_pct"),
        ("Net\nReturn", "net_ann_pct"),
    ]
    labels, values = [k for k, _ in wf_items], [wf.get(v, 0.0) for _, v in wf_items]
    colors = [PALETTE["emerald"] if v >= 0 else PALETTE["crimson"] for v in values[:-1]] + [PALETTE["navy"]]
    bars = ax.bar(labels, values, color=colors, alpha=0.88, width=0.62)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    y_min, y_max = min(values + [0.0]), max(values + [0.0])
    y_span = max(y_max - y_min, 1.0)
    ax.set_ylim(y_min - 0.22 * y_span, y_max + 0.25 * y_span)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + (0.04 if val >= 0 else -0.04) * y_span,
            f"{val:+.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=7.6, fontweight="bold",
        )
    ax.set(title="A. Annualized PnL Attribution\n(Alpha vs. Factor Beta vs. Costs)", ylabel="Annualized Return Contribution (%)")

    ax = axes[1]
    by_asset: pd.DataFrame = attribution["by_asset"]
    y_pos = np.arange(len(by_asset))
    ax.barh(y_pos, by_asset["net_ann_pct"], color=[PALETTE["teal"] if v >= 0 else PALETTE["crimson"] for v in by_asset["net_ann_pct"]], alpha=0.88, label="Net Ann. %")
    ax.scatter(by_asset["gross_ann_pct"], y_pos, color=PALETTE["navy"], s=24, zorder=4, label="Gross Ann. %")
    ax.axvline(0.0, color="#444444", linewidth=0.9)
    ax.set(yticks=y_pos, xlabel="Annualized PnL Contribution (%)", title="B. Per-Asset Gross vs. Net Attribution")
    ax.set_yticklabels(by_asset["ticker"], fontsize=8.5)
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[2]
    if not regime_df.empty:
        y_pos = np.arange(len(regime_df))
        vals_r = regime_df["net_sharpe"].to_numpy(dtype=float)
        ax.barh(y_pos, vals_r, color=[PALETTE["emerald"] if v >= 0 else PALETTE["crimson"] for v in vals_r], alpha=0.85)
        ax.axvline(0.0, color="#444444", linewidth=0.9)
        x_lo, x_hi = min(float(vals_r.min()), 0.0), max(float(vals_r.max()), 0.0)
        x_span = max(x_hi - x_lo, 0.5)
        ax.set(xlim=(x_lo - 0.25 * x_span, x_hi + 0.25 * x_span), yticks=y_pos)
        ax.set_yticklabels(regime_df["regime"], fontsize=8)
        ax.invert_yaxis()
        for idx_r, val in enumerate(vals_r):
            ax.text(val + (0.03 if val >= 0 else -0.03) * x_span, idx_r, f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=7.6)
    ax.set(xlabel="Annualized Net Sharpe Ratio", title="C. Net Sharpe by Regime, Cycle & Catalyst")
    _save_fig(fig, out_path, "Granular PnL Attribution & Regime Diagnostics (Aggressive Next-Open Fill)", y=1.03)


def plot_capacity_and_sensitivity(
    capacity_df: pd.DataFrame, sensitivity_df: pd.DataFrame, out_path: Path
) -> None:
    """Figure 6: AUM Capacity Curve and Walk-Forward Parameter Stability Heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))
    nav_m = capacity_df["nav_usd_m"]
    ax1.plot(nav_m, capacity_df["net_sharpe"], color=PALETTE["navy"], linewidth=2.2, marker="o", label="Net Sharpe (Full Sample)")
    ax1.plot(nav_m, capacity_df["oos_net_sharpe"], color=PALETTE["teal"], linewidth=2.0, linestyle="--", marker="s", label="Net Sharpe (OOS 2023+)")
    ax1.axhline(0.0, color="#555555", linewidth=0.8)
    ax1.set(xscale="log", xlabel="Portfolio NAV ($M, log scale)", ylabel="Net Sharpe Ratio", title="A. Strategy Capacity Curve (Square-Root Market Impact)")

    ax1_r = ax1.twinx()
    ax1_r.plot(nav_m, capacity_df["ann_impact_bps"], color=PALETTE["crimson"], linewidth=1.6, linestyle=":", marker="^", label="Impact Drag (bps/yr)")
    ax1_r.set_ylabel("Annualized Market Impact Drag (bps)", color=PALETTE["crimson"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax1_r.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)

    if not sensitivity_df.empty:
        piv_net = sensitivity_df.pivot(index="residual_lookback", columns="zscore_window", values="net_sharpe")
        piv_grs = sensitivity_df.pivot(index="residual_lookback", columns="zscore_window", values="gross_sharpe")
        arr_n, arr_g = piv_net.to_numpy(dtype=float), piv_grs.to_numpy(dtype=float)
        v_lim = max(float(np.nanmax(np.abs(arr_n))), 0.6)
        _draw_heatmap(
            ax2, arr_n, [f"{c}d" for c in piv_net.columns], [f"{r}d" for r in piv_net.index],
            lambda r, c: (f"Net {arr_n[r, c]:+.2f}\n(Grs {arr_g[r, c]:+.2f})", abs(arr_n[r, c]) > 0.65 * v_lim)
            if np.isfinite(arr_n[r, c]) else None,
            "RdYlGn", v_lim, "Net Sharpe", fontsize=8.0, bold=True,
        )
    ax2.set(xlabel="Z-Score Standardization Window", ylabel="Residual Accumulation Lookback", title="B. Parameter Stability Heatmap (Net & Gross Sharpe)")
    _save_fig(fig, out_path, "Capacity Analysis & Parameter Sensitivity Diagnostics", y=1.02)
