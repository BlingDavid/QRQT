"""Cross-tier lead-lag & shock propagation signals and empirical diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrqt.config import LeadLagConfig
from qrqt.data.dataset import MarketDataset
from qrqt.signals.factor_model import cs_demean


def compute_anchor_shock_series(
    dataset: MarketDataset,
    anchors: list[str],
    benchmark: str = "QQQ",
    shock_window: int = 21,
    exclude_ticker: str | None = None,
) -> pd.Series:
    """Compute strictly causal standardized anchor shock relative to benchmark."""
    used = [a for a in anchors if a in dataset.returns.columns and a != exclude_ticker]
    if not used:
        return pd.Series(0.0, index=dataset.returns.index)
    anchor_ret = dataset.returns[used].mean(axis=1)
    excess = anchor_ret - dataset.returns[benchmark] if benchmark in dataset.returns.columns else anchor_ret
    vol = excess.rolling(window=shock_window, min_periods=max(10, shock_window // 2)).std()
    return (excess / vol.replace(0.0, np.nan)).clip(-4.0, 4.0).fillna(0.0)


def compute_lead_lag_signal(
    dataset: MarketDataset, factor_residuals: pd.DataFrame, cfg: LeadLagConfig
) -> pd.DataFrame:
    """Strictly causal cross-tier lead-lag shock-propagation signal."""
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    dates = dataset.returns.index
    raw_signal = pd.DataFrame(0.0, index=dates, columns=tradable, dtype=float)
    decay_alpha = 1.0 - np.exp(-np.log(2.0) / max(cfg.signal_decay_halflife, 0.5))

    for ticker in tradable:
        shock = compute_anchor_shock_series(dataset, cfg.anchors, "QQQ", cfg.shock_window, exclude_ticker=ticker)
        impulse = pd.Series(np.sign(shock) * np.maximum(np.abs(shock) - cfg.shock_z_threshold, 0.0), index=dates)
        if cfg.sign_mode == "continuation":
            direction = pd.Series(1.0, index=dates)
        elif cfg.sign_mode == "reversion":
            direction = pd.Series(-1.0, index=dates)
        else:
            rolling_corr = shock.shift(1).rolling(window=126, min_periods=42).corr(factor_residuals[ticker].reindex(dates))
            direction = np.tanh(3.0 * rolling_corr.fillna(0.0))
        raw_signal[ticker] = (impulse.ewm(alpha=decay_alpha, adjust=False).mean() * direction).clip(-2.5, 2.5)

    pit = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False)
    return cs_demean(raw_signal.where(pit, 0.0).fillna(0.0), pit)


def analyze_intraday_lead_lag(
    intraday_close: pd.DataFrame,
    anchors: list[str],
    targets: list[str],
    max_lag_bars: int = 8,
) -> pd.DataFrame:
    """Measure within-session intraday cross-correlation corr(r_anchor[t], r_target[t + k])."""
    if intraday_close is None or intraday_close.empty:
        return pd.DataFrame()

    session_dates = pd.Series(intraday_close.index.date, index=intraday_close.index)
    ret = intraday_close.pct_change(fill_method=None).where(session_dates == session_dates.shift(1))
    used_anchors = [a for a in anchors if a in ret.columns]
    used_targets = [t for t in targets if t in ret.columns]
    if not used_anchors or not used_targets:
        return pd.DataFrame()

    anchor_ret = ret[used_anchors].mean(axis=1)
    rows = []
    for target in used_targets:
        t_ret = ret[target]
        for lag in range(-4, max_lag_bars + 1):
            shifted_t = t_ret.shift(-lag)
            valid = anchor_ret.notna() & shifted_t.notna() & (session_dates == session_dates.shift(-lag))
            n_obs = int(valid.sum())
            if n_obs < 30:
                continue
            corr = float(anchor_ret[valid].corr(shifted_t[valid]))
            t_stat = corr * np.sqrt((n_obs - 2) / max(1.0 - corr * corr, 1e-12))
            rows.append({"target": target, "lag_bars": lag, "corr": corr, "t_stat": t_stat, "n_obs": n_obs})
    return pd.DataFrame(rows)


def analyze_daily_lead_lag(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    anchors: list[str],
    horizons: tuple[int, ...] = (1, 2, 3, 5),
) -> pd.DataFrame:
    """Local-projection impulse response of optical residuals to anchor shocks."""
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    rows = []

    for ticker in tradable:
        shock = compute_anchor_shock_series(dataset, anchors, "QQQ", 21, exclude_ticker=ticker)
        pit, resid = dataset.pit_mask[ticker], factor_residuals[ticker]
        tier = dataset.universe.tier_of(ticker)
        series_list: list[tuple[str, pd.Series]] = [
            ("t+1_overnight", (dataset.overnight_returns[ticker] - dataset.overnight_returns["SMH"]).shift(-1)),
            ("t+1_intraday", (dataset.intraday_returns[ticker] - dataset.intraday_returns["SMH"]).shift(-1)),
            *[(f"t+{h}d_resid", resid.rolling(window=h).sum().shift(-h)) for h in horizons],
        ]
        for label, fwd in series_list:
            valid = pit & shock.notna() & fwd.notna() & (shock != 0.0)
            if int(valid.sum()) < 60:
                continue
            x, y = shock[valid].to_numpy(), fwd[valid].to_numpy()
            beta = float(np.cov(x, y, ddof=1)[0, 1] / max(np.var(x, ddof=1), 1e-12))
            corr = float(np.corrcoef(x, y)[0, 1])
            t_stat = corr * np.sqrt((len(x) - 2) / max(1.0 - corr * corr, 1e-12))
            rows.append(
                {
                    "ticker": ticker,
                    "tier": tier,
                    "horizon": label,
                    "beta_bps_per_sigma": beta * 10_000.0,
                    "corr": corr,
                    "t_stat": t_stat,
                    "n_obs": len(x),
                }
            )
    return pd.DataFrame(rows)


def analyze_catalyst_event_study(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    catalysts: list[str],
    window: tuple[int, int] = (-2, 5),
) -> pd.DataFrame:
    """Event study of optical basket residual CAR around hyperscaler/anchor earnings."""
    idx = dataset.returns.index
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    optics_basket_resid = factor_residuals[tradable].where(dataset.pit_mask[tradable]).mean(axis=1)

    rows = []
    pre, post = window
    for cat in catalysts:
        if cat not in dataset.returns.columns:
            continue
        cat_excess = dataset.returns[cat] - dataset.returns["QQQ"]
        for edate in dataset.earnings_dates.get(cat, []):
            ed = pd.Timestamp(edate).normalize()
            pos = int(idx.searchsorted(ed))
            if pos + pre < 0 or pos + post >= len(idx) or abs((idx[pos] - ed).days) > 4:
                continue
            d0 = cat_excess.iloc[pos]
            d1 = cat_excess.iloc[pos + 1] if pos + 1 < len(idx) else 0.0
            surprise = d1 if abs(d1) > abs(d0) else d0
            if not np.isfinite(surprise):
                continue
            direction = "positive_shock" if surprise >= 0 else "negative_shock"
            ev_slice = optics_basket_resid.iloc[pos + pre : pos + post + 1].fillna(0.0)
            car = ev_slice.cumsum().to_numpy()
            for i, rel_day in enumerate(range(pre, post + 1)):
                rows.append(
                    {
                        "catalyst": cat,
                        "event_date": idx[pos],
                        "direction": direction,
                        "catalyst_surprise": float(surprise),
                        "rel_day": rel_day,
                        "optics_resid": float(ev_slice.iloc[i]),
                        "optics_car": float(car[i]),
                    }
                )
    return pd.DataFrame(rows)
