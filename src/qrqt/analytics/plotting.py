"""Publication-grade trading-desk charts saved to reports/figures/."""

from __future__ import annotations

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

# Clean institutional research visual style
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFAFA",
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.color": "#E5E5E5",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "legend.framealpha": 0.92,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    }
)

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "purple": "#6D28D9",
    "emerald": "#047857",
    "gray": "#94A3B8",
}


def plot_universe_timeline_and_adv(
    dataset: MarketDataset,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Point-in-time eligibility timeline & AI-era ADV liquidity shift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    trad = dataset.universe.tradable_tickers
    pit = dataset.pit_mask[trad]
    tiers = [dataset.universe.tier_of(t) for t in trad]
    tier_colors = {
        "transceivers_lasers": PALETTE["crimson"],
        "dsp_serdes": PALETTE["navy"],
        "contract_mfg": PALETTE["amber"],
        "networking_fiber": PALETTE["teal"],
    }

    # Panel A: Gantt-style PIT eligibility timeline
    for i, tkr in enumerate(trad):
        s = pit[tkr]
        dates = s.index
        vals = s.to_numpy(dtype=bool)
        col = tier_colors.get(tiers[i], PALETTE["slate"])
        # Plot contiguous eligible segments
        in_seg = False
        seg_start = None
        for d, v in zip(dates, vals, strict=True):
            if v and not in_seg:
                in_seg = True
                seg_start = d
            elif not v and in_seg:
                ax1.hlines(i, seg_start, d, colors=col, linewidth=6.5, alpha=0.88)
                in_seg = False
        if in_seg and seg_start is not None:
            ax1.hlines(i, seg_start, dates[-1], colors=col, linewidth=6.5, alpha=0.88)

    ax1.set_yticks(range(len(trad)))
    ax1.set_yticklabels([f"{t} ({dataset.universe.tier_of(t).split('_')[0]})" for t in trad])
    ax1.invert_yaxis()
    ax1.set_title("A. Strict Point-in-Time Tradable Eligibility (Post-IPO + Warmup + ADV)")
    ax1.set_xlabel("Date")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel B: Median Full-Sample ADV vs Recent 63d AI-Cycle ADV (log scale)
    sub = summary_df[summary_df["ticker"].isin(trad)].set_index("ticker").reindex(trad)
    y_pos = np.arange(len(trad))
    h = 0.36
    ax2.barh(
        y_pos - h / 2,
        sub["median_adv_usd_m"],
        height=h,
        color=PALETTE["slate"],
        alpha=0.75,
        label="Full-Sample Median ADV ($M)",
    )
    ax2.barh(
        y_pos + h / 2,
        sub["recent_63d_adv_usd_m"],
        height=h,
        color=PALETTE["teal"],
        alpha=0.90,
        label="Recent 63d ADV ($M)",
    )
    ax2.set_xscale("log")
    ax2.axvline(10.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.1, label="$10M PIT Filter")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(trad)
    ax2.invert_yaxis()
    ax2.set_xlabel("Daily Dollar Volume ($M, log scale)")
    ax2.set_title("B. Liquidity Regime Shift: AI Optical Stack ADV Expansion")
    ax2.legend(loc="lower right")

    fig.suptitle("AI Optical Interconnect Stack: Point-in-Time Universe & Liquidity Profile", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_lead_lag_analysis(
    intraday_ll: pd.DataFrame,
    daily_ll: pd.DataFrame,
    catalyst_ev: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Intraday 15m lead-lag, Daily impulse-response t-stats, and Catalyst CAR."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: Intraday 15m cross-correlation curve
    ax = axes[0]
    if not intraday_ll.empty:
        piv = intraday_ll.pivot(index="lag_bars", columns="target", values="corr")
        mean_curve = piv.mean(axis=1)
        for col in ["COHR", "LITE", "FN", "CRDO", "ALAB"]:
            if col in piv.columns:
                ax.plot(piv.index, piv[col], alpha=0.45, linewidth=1.2, label=col)
        ax.plot(mean_curve.index, mean_curve.values, color=PALETTE["navy"], linewidth=2.5, marker="o", markersize=4, label="Optics Avg")
        # Approximate 95% significance band
        n_avg = intraday_ll["n_obs"].median()
        sig_band = 1.96 / np.sqrt(max(n_avg, 30))
        ax.axhline(sig_band, color=PALETTE["crimson"], linestyle=":", linewidth=1.0, label="±95% CI")
        ax.axhline(-sig_band, color=PALETTE["crimson"], linestyle=":", linewidth=1.0)
        ax.axvline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax.set_title("A. 15m Intraday Cross-Correlation\n(NVDA/AVGO/SMH → Optics)")
    ax.set_xlabel("Lag k (15-min bars; k > 0 means Anchor leads)")
    ax.set_ylabel("Within-Session Correlation")
    ax.legend(ncol=2, loc="upper right", fontsize=7.5)

    # Panel B: Daily local-projection t-stats across horizons
    ax = axes[1]
    if not daily_ll.empty:
        piv_t = daily_ll.pivot(index="ticker", columns="horizon", values="t_stat")
        cols_order = [c for c in ["t+1_overnight", "t+1_intraday", "t+1d_resid", "t+3d_resid", "t+5d_resid"] if c in piv_t.columns]
        piv_t = piv_t[cols_order]
        im = ax.imshow(piv_t.to_numpy(dtype=float), cmap="RdBu_r", vmin=-3.0, vmax=3.0, aspect="auto")
        ax.set_xticks(range(len(cols_order)))
        ax.set_xticklabels([c.replace("_", "\n") for c in cols_order], fontsize=8)
        ax.set_yticks(range(len(piv_t.index)))
        ax.set_yticklabels(piv_t.index, fontsize=8.5)
        for r in range(piv_t.shape[0]):
            for c in range(piv_t.shape[1]):
                val = piv_t.iloc[r, c]
                if np.isfinite(val):
                    ax.text(c, r, f"{val:+.1f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(val) > 1.8 else "black")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("t-statistic")
    ax.set_title("B. Daily Anchor Shock Propagation\n(Local Projection t-stats)")

    # Panel C: Hyperscaler & Anchor Earnings Event Study CAR
    ax = axes[2]
    if not catalyst_ev.empty:
        grp = catalyst_ev.groupby(["direction", "rel_day"])["optics_car"]
        mean_car = grp.mean().unstack(0) * 10_000.0
        se_car = grp.sem().unstack(0) * 10_000.0
        for col, color, lbl in [
            ("positive_shock", PALETTE["emerald"], "Positive Catalyst Surprise"),
            ("negative_shock", PALETTE["crimson"], "Negative Catalyst Surprise"),
        ]:
            if col in mean_car.columns:
                x = mean_car.index.to_numpy()
                y = mean_car[col].to_numpy()
                s = se_car[col].to_numpy()
                ax.plot(x, y, color=color, linewidth=2.2, marker="o", markersize=4, label=lbl)
                ax.fill_between(x, y - 1.64 * s, y + 1.64 * s, color=color, alpha=0.15)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.9)
        ax.axhline(0, color="#888888", linewidth=0.8)
    ax.set_title("C. Optics Residual CAR Around\nHyperscaler / Anchor Earnings")
    ax.set_xlabel("Trading Days Relative to Earnings (t = 0)")
    ax.set_ylabel("Cumulative Residual Return (bps)")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Hypothesis 1: Cross-Tier Lead-Lag & Catalyst Propagation Diagnostics", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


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

    # Panel A: COHR vs LITE Kalman dynamic hedge ratio vs static OLS
    ax = axes[0]
    lp_cohr = np.log(dataset.adj_close["COHR"]).dropna()
    lp_lite = np.log(dataset.adj_close["LITE"]).dropna()
    kf = estimate_kalman_pair_spread(lp_cohr, lp_lite)
    common = pd.concat([lp_cohr.rename("y"), lp_lite.rename("x")], axis=1).dropna()
    ols_slope, _ = np.polyfit(common["x"], common["y"], 1)
    ax.plot(kf.index, kf["beta"], color=PALETTE["navy"], linewidth=1.6, label="Kalman Dynamic β(t)")
    ax.axhline(ols_slope, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label=f"Static OLS β = {ols_slope:.2f}")
    ax.axvline(pd.Timestamp("2022-07-01"), color=PALETTE["amber"], linestyle=":", linewidth=1.3, label="IIVI→COHR Merger")
    ax.set_title("A. Dynamic Kalman vs Static OLS\nHedge Ratio (COHR vs LITE)")
    ax.set_ylabel("Log-Price Hedge Ratio β")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="best", fontsize=8)

    # Panel B: Median causal OU Half-Life by ticker
    ax = axes[1]
    hl_clean = ou_halflife.replace([np.inf, -np.inf], np.nan)
    med_hl = hl_clean.median().dropna().sort_values()
    colors = [PALETTE["teal"] if v <= 35.0 else PALETTE["amber"] for v in med_hl.values]
    ax.barh(med_hl.index, med_hl.values, color=colors, alpha=0.88)
    ax.axvline(35.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.1, label="OU Gate Cutoff (35d)")
    ax.set_title("B. Causal Rolling OU Half-Life\n(Undamped Cumulative Residual Spreads)")
    ax.set_xlabel("Median Half-Life (Trading Days)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: Economic Supply-Chain RV vs Pure Statistical PCA Stat Arb (Net Equity)
    ax = axes[2]
    ax.plot(bt_econ_rv.dates, bt_econ_rv.equity_net, color=PALETTE["navy"], linewidth=2.0, label="Economic Tier RV (Net)")
    ax.plot(bt_pca.dates, bt_pca.equity_net, color=PALETTE["purple"], linewidth=1.8, linestyle="--", label="Pure Statistical PCA (Net)")
    ax.axvline(pd.Timestamp(in_sample_end), color=PALETTE["crimson"], linestyle=":", linewidth=1.3, label="IS / OOS Split")
    ax.axhline(1.0, color="#888888", linewidth=0.8)
    ax.set_title("C. Economic Supply-Chain RV vs.\nPure Statistical PCA Benchmark")
    ax.set_ylabel("Cumulative Net Equity (Start = 1.0)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Hypothesis 2: Supply-Chain Relative Value vs. Purely Statistical Stat Arb", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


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

    # Panel 1: Equity curves
    ax = axes[0]
    ax.plot(bt_aggr.dates, bt_aggr.equity_gross, color=PALETTE["slate"], linewidth=1.5, linestyle="--", label="Gross (Zero Costs)")
    ax.plot(bt_aggr.dates, bt_aggr.equity_net, color=PALETTE["navy"], linewidth=2.2, label="Net — Aggressive (Next Open)")
    ax.plot(bt_vwap.dates, bt_vwap.equity_net, color=PALETTE["teal"], linewidth=1.7, label="Net — Aggressive (Next VWAP)")
    ax.plot(bt_pass.dates, bt_pass.equity_net, color=PALETTE["emerald"], linewidth=1.7, linestyle="-.", label="Net — Passive Limit Sim")
    ax.plot(bt_no_overlay.dates, bt_no_overlay.equity_net, color=PALETTE["amber"], linewidth=1.4, alpha=0.8, label="Net — No Earnings/VIX Overlay")
    ax.axvline(split_dt, color=PALETTE["crimson"], linestyle=":", linewidth=1.5, label="IS / OOS Split (2022-12-31)")
    ax.axvspan(split_dt, bt_aggr.dates[-1], color="#EFF6FF", alpha=0.45)
    ax.set_ylabel("Cumulative Equity (Start = 1.0)")
    ax.set_title("A. Market-Neutral AI Optics Engine: Gross vs. Net & Execution Assumptions")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)

    # Panel 2: Underwater Drawdowns
    ax = axes[1]
    dd_aggr = (bt_aggr.equity_net / bt_aggr.equity_net.cummax() - 1.0) * 100.0
    dd_no_ov = (bt_no_overlay.equity_net / bt_no_overlay.equity_net.cummax() - 1.0) * 100.0
    ax.fill_between(bt_aggr.dates, dd_aggr, 0.0, color=PALETTE["navy"], alpha=0.35, label="With Regime/Earnings Overlay")
    ax.plot(bt_no_overlay.dates, dd_no_ov, color=PALETTE["amber"], linewidth=1.2, linestyle="--", label="Without Overlay")
    ax.axvline(split_dt, color=PALETTE["crimson"], linestyle=":", linewidth=1.3)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("B. Net Underwater Drawdown Profile")
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel 3: 126-day Rolling Net Sharpe
    ax = axes[2]
    r_net = bt_aggr.net_returns
    roll_sr = (r_net.rolling(126).mean() / r_net.rolling(126).std().replace(0.0, np.nan)) * np.sqrt(252.0)
    ax.plot(bt_aggr.dates, roll_sr, color=PALETTE["teal"], linewidth=1.6, label="126d Rolling Net Sharpe")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.axhline(1.0, color=PALETTE["emerald"], linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(split_dt, color=PALETTE["crimson"], linestyle=":", linewidth=1.3)
    ax.set_ylabel("Rolling Sharpe")
    ax.set_xlabel("Date")
    ax.set_title("C. Rolling 6-Month Net Sharpe Ratio")
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_pnl_attribution_and_regimes(
    attribution: dict[str, Any],
    regime_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 5: Annualized PnL Waterfall, Per-Ticker Net PnL, and Regime Sharpe Splits."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: PnL Attribution Waterfall
    ax = axes[0]
    wf = attribution["waterfall"]
    labels = ["Resid.\nAlpha", "SMH\nBeta", "QQQ\nBeta", "Spread", "Market\nImpact", "Comm.", "Borrow", "Net\nReturn"]
    values = [
        wf["residual_alpha_ann_pct"],
        wf["smh_beta_ann_pct"],
        wf["qqq_beta_ann_pct"],
        wf["spread_cost_ann_pct"],
        wf["impact_cost_ann_pct"],
        wf["commission_ann_pct"],
        wf["borrow_cost_ann_pct"],
        wf["net_ann_pct"],
    ]
    colors = [
        PALETTE["emerald"] if v >= 0 else PALETTE["crimson"] for v in values[:-1]
    ] + [PALETTE["navy"]]

    bars = ax.bar(labels, values, color=colors, alpha=0.88, width=0.62)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    y_min, y_max = min(values + [0.0]), max(values + [0.0])
    y_span = max(y_max - y_min, 1.0)
    ax.set_ylim(y_min - 0.22 * y_span, y_max + 0.25 * y_span)
    for bar, val in zip(bars, values, strict=True):
        offset = 0.04 * y_span
        y_txt = val + offset if val >= 0 else val - offset
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_txt,
            f"{val:+.1f}%",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=7.6,
            fontweight="bold",
        )
    ax.set_title("A. Annualized PnL Attribution\n(Alpha vs. Factor Beta vs. Costs)")
    ax.set_ylabel("Annualized Return Contribution (%)")

    # Panel B: Per-Ticker Net & Gross Annualized Contribution
    ax = axes[1]
    by_asset: pd.DataFrame = attribution["by_asset"]
    y_pos = np.arange(len(by_asset))
    bar_cols = [PALETTE["teal"] if v >= 0 else PALETTE["crimson"] for v in by_asset["net_ann_pct"]]
    ax.barh(y_pos, by_asset["net_ann_pct"], color=bar_cols, alpha=0.88, label="Net Ann. %")
    ax.scatter(by_asset["gross_ann_pct"], y_pos, color=PALETTE["navy"], s=24, zorder=4, label="Gross Ann. %")
    ax.axvline(0.0, color="#444444", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(by_asset["ticker"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Annualized PnL Contribution (%)")
    ax.set_title("B. Per-Asset Gross vs. Net Attribution")
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: Net Sharpe across IS/OOS, VIX Regimes & Market Cycles
    ax = axes[2]
    if not regime_df.empty:
        y_pos = np.arange(len(regime_df))
        vals_r = regime_df["net_sharpe"].to_numpy(dtype=float)
        c_reg = [PALETTE["emerald"] if v >= 0 else PALETTE["crimson"] for v in vals_r]
        ax.barh(y_pos, vals_r, color=c_reg, alpha=0.85)
        ax.axvline(0.0, color="#444444", linewidth=0.9)
        x_lo, x_hi = min(float(vals_r.min()), 0.0), max(float(vals_r.max()), 0.0)
        x_span = max(x_hi - x_lo, 0.5)
        ax.set_xlim(x_lo - 0.25 * x_span, x_hi + 0.25 * x_span)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(regime_df["regime"], fontsize=8)
        ax.invert_yaxis()
        for idx_r, val in enumerate(vals_r):
            ax.text(
                val + (0.03 * x_span if val >= 0 else -0.03 * x_span),
                idx_r,
                f"{val:+.2f}",
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=7.6,
            )
    ax.set_xlabel("Annualized Net Sharpe Ratio")
    ax.set_title("C. Net Sharpe by Regime, Cycle & Catalyst")

    fig.suptitle("Granular PnL Attribution & Regime Diagnostics (Aggressive Next-Open Fill)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_capacity_and_sensitivity(
    capacity_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 6: AUM Capacity Curve and Walk-Forward Parameter Stability Heatmap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))

    # Panel A: AUM Capacity Curve
    nav_m = capacity_df["nav_usd_m"]
    ax1.plot(nav_m, capacity_df["net_sharpe"], color=PALETTE["navy"], linewidth=2.2, marker="o", label="Net Sharpe (Full Sample)")
    ax1.plot(nav_m, capacity_df["oos_net_sharpe"], color=PALETTE["teal"], linewidth=2.0, linestyle="--", marker="s", label="Net Sharpe (OOS 2023+)")
    ax1.axhline(0.0, color="#555555", linewidth=0.8)
    ax1.set_xscale("log")
    ax1.set_xlabel("Portfolio NAV ($M, log scale)")
    ax1.set_ylabel("Net Sharpe Ratio")
    ax1.set_title("A. Strategy Capacity Curve (Square-Root Market Impact)")

    ax1_r = ax1.twinx()
    ax1_r.plot(nav_m, capacity_df["ann_impact_bps"], color=PALETTE["crimson"], linewidth=1.6, linestyle=":", marker="^", label="Impact Drag (bps/yr)")
    ax1_r.set_ylabel("Annualized Market Impact Drag (bps)", color=PALETTE["crimson"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax1_r.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)

    # Panel B: Parameter Stability Heatmap (Gross / Net Sharpe across lookbacks & z-windows)
    if not sensitivity_df.empty:
        piv_net = sensitivity_df.pivot(index="residual_lookback", columns="zscore_window", values="net_sharpe")
        piv_grs = sensitivity_df.pivot(index="residual_lookback", columns="zscore_window", values="gross_sharpe")
        arr = piv_net.to_numpy(dtype=float)
        v_lim = max(float(np.nanmax(np.abs(arr))), 0.6)
        im = ax2.imshow(arr, cmap="RdYlGn", vmin=-v_lim, vmax=v_lim, aspect="auto")
        ax2.set_xticks(range(len(piv_net.columns)))
        ax2.set_xticklabels([f"{c}d" for c in piv_net.columns])
        ax2.set_yticks(range(len(piv_net.index)))
        ax2.set_yticklabels([f"{r}d" for r in piv_net.index])
        for r in range(piv_net.shape[0]):
            for c in range(piv_net.shape[1]):
                val_n = piv_net.iloc[r, c]
                val_g = piv_grs.iloc[r, c]
                if np.isfinite(val_n):
                    ax2.text(
                        c,
                        r,
                        f"Net {val_n:+.2f}\n(Grs {val_g:+.2f})",
                        ha="center",
                        va="center",
                        fontsize=8.0,
                        fontweight="bold",
                        color="white" if abs(val_n) > 0.65 * v_lim else "black",
                    )
        cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cbar.set_label("Net Sharpe")
    ax2.set_xlabel("Z-Score Standardization Window")
    ax2.set_ylabel("Residual Accumulation Lookback")
    ax2.set_title("B. Parameter Stability Heatmap (Net & Gross Sharpe)")

    fig.suptitle("Capacity Analysis & Parameter Sensitivity Diagnostics", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
