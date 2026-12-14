"""Cross-tier lead-lag & shock propagation signals and empirical diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qrqt.config import LeadLagConfig
from qrqt.data.dataset import MarketDataset


def compute_anchor_shock_series(
    dataset: MarketDataset,
    anchors: list[str],
    benchmark: str = "QQQ",
    shock_window: int = 21,
    exclude_ticker: str | None = None,
) -> pd.Series:
    """Compute strictly causal standardized anchor shock relative to benchmark.

    Uses equal-weighted return of liquid anchors minus QQQ return, standardized
    by its trailing rolling standard deviation through date t.
    """
    used = [a for a in anchors if a in dataset.returns.columns and a != exclude_ticker]
    if not used:
        return pd.Series(0.0, index=dataset.returns.index)

    anchor_ret = dataset.returns[used].mean(axis=1)
    if benchmark in dataset.returns.columns:
        excess = anchor_ret - dataset.returns[benchmark]
    else:
        excess = anchor_ret

    vol = excess.rolling(window=shock_window, min_periods=max(10, shock_window // 2)).std()
    z = (excess / vol.replace(0.0, np.nan)).clip(-4.0, 4.0)
    return z.fillna(0.0)


def compute_lead_lag_signal(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    cfg: LeadLagConfig,
) -> pd.DataFrame:
    """Strictly causal cross-tier lead-lag shock-propagation signal.

    For each tradable optical asset i at close of date t:
      1. Compute standardized anchor basket shock z_{anchor, t} (excluding i if i is an anchor).
      2. Activate when |z_{anchor, t}| >= shock_z_threshold (soft threshold).
      3. Determine propagation direction strictly causally:
         - 'continuation': +1 (anchor shock propagates with positive lag into optics)
         - 'reversion': -1 (optics over-react to anchor shock and revert)
         - 'empirical_wf': rolling walk-forward correlation between shock[s] and
           residual[s+1] using strictly s+1 <= t over trailing 126 trading days.
      4. Apply exponential decay across holding_horizon_days so positions smoothly decay.
    """
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    dates = dataset.returns.index
    raw_signal = pd.DataFrame(0.0, index=dates, columns=tradable, dtype=float)

    wf_window = 126
    decay_alpha = 1.0 - np.exp(-np.log(2.0) / max(cfg.signal_decay_halflife, 0.5))

    for ticker in tradable:
        shock = compute_anchor_shock_series(
            dataset=dataset,
            anchors=cfg.anchors,
            benchmark="QQQ",
            shock_window=cfg.shock_window,
            exclude_ticker=ticker,
        )
        # Soft-thresholded anchor impulse
        impulse = np.sign(shock) * np.maximum(np.abs(shock) - cfg.shock_z_threshold, 0.0)
        impulse = pd.Series(impulse, index=dates)

        if cfg.sign_mode == "continuation":
            direction = pd.Series(1.0, index=dates)
        elif cfg.sign_mode == "reversion":
            direction = pd.Series(-1.0, index=dates)
        else:
            # Strictly causal walk-forward covariance between shock[s-1] and resid[s] for s <= t
            resid = factor_residuals[ticker].reindex(dates)
            lagged_shock = shock.shift(1)
            rolling_corr = lagged_shock.rolling(window=wf_window, min_periods=42).corr(resid)
            # Shrink noisy correlation gently via tanh(3 * corr) so low-t-stat names stay muted
            direction = np.tanh(3.0 * rolling_corr.fillna(0.0))

        # Smooth impulse exponentially (causal EWM)
        decayed = impulse.ewm(alpha=decay_alpha, adjust=False).mean()
        raw_signal[ticker] = (decayed * direction).clip(-2.5, 2.5)

    # Mask strictly to PIT-eligible universe
    pit = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False)
    signal = raw_signal.where(pit, 0.0).fillna(0.0)

    # Cross-sectionally demean across eligible names to stay market-neutral
    active_count = pit.sum(axis=1)
    cs_mean = signal.where(pit).mean(axis=1).fillna(0.0)
    signal = signal.sub(cs_mean, axis=0).where(pit & (active_count >= 2).to_numpy()[:, None], 0.0)
    return signal


def analyze_intraday_lead_lag(
    intraday_close: pd.DataFrame,
    anchors: list[str],
    targets: list[str],
    max_lag_bars: int = 8,
) -> pd.DataFrame:
    """Measure intraday cross-correlation corr(r_anchor[t], r_target[t + k]) within same session.

    Positive lag k > 0 means anchor leads target by k intraday bars.
    Strictly computes returns within each trading day (no overnight jump contamination).
    """
    if intraday_close is None or intraday_close.empty:
        return pd.DataFrame()

    # Compute strictly within-session returns (first bar of each day set to NaN)
    ret = intraday_close.pct_change(fill_method=None)
    session_dates = pd.Series(intraday_close.index.date, index=intraday_close.index)
    same_session = session_dates == session_dates.shift(1)
    ret = ret.where(same_session)

    used_anchors = [a for a in anchors if a in ret.columns]
    used_targets = [t for t in targets if t in ret.columns]
    if not used_anchors or not used_targets:
        return pd.DataFrame()

    anchor_ret = ret[used_anchors].mean(axis=1)
    lags = list(range(-4, max_lag_bars + 1))

    rows = []
    for target in used_targets:
        t_ret = ret[target]
        for lag in lags:
            # Shift target backward by lag so we align anchor[t] with target[t + lag]
            # Keep only pairs within the same trading session
            shifted_t = t_ret.shift(-lag)
            shifted_day = session_dates.shift(-lag)
            valid = (
                anchor_ret.notna()
                & shifted_t.notna()
                & (session_dates == shifted_day)
            )
            n_obs = int(valid.sum())
            if n_obs < 30:
                continue
            corr = float(anchor_ret[valid].corr(shifted_t[valid]))
            t_stat = corr * np.sqrt((n_obs - 2) / max(1.0 - corr * corr, 1e-12))
            rows.append(
                {
                    "target": target,
                    "lag_bars": lag,
                    "corr": corr,
                    "t_stat": t_stat,
                    "n_obs": n_obs,
                }
            )
    return pd.DataFrame(rows)


def analyze_daily_lead_lag(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    anchors: list[str],
    horizons: tuple[int, ...] = (1, 2, 3, 5),
) -> pd.DataFrame:
    """Local-projection impulse response of optical residuals to anchor shocks.

    Tests:
      - Overnight gap (close[t] -> open[t+1])
      - Next-day intraday (open[t+1] -> close[t+1])
      - Multi-day cumulative residual return over h = 1, 2, 3, 5 trading days
    """
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    rows = []

    for ticker in tradable:
        shock = compute_anchor_shock_series(
            dataset=dataset,
            anchors=anchors,
            benchmark="QQQ",
            shock_window=21,
            exclude_ticker=ticker,
        )
        pit = dataset.pit_mask[ticker]
        resid = factor_residuals[ticker]
        on_ret = dataset.overnight_returns[ticker] - dataset.overnight_returns["SMH"]
        id_ret = dataset.intraday_returns[ticker] - dataset.intraday_returns["SMH"]

        # 1. Next-day overnight & intraday excess responses
        for label, fwd_series in [
            ("t+1_overnight", on_ret.shift(-1)),
            ("t+1_intraday", id_ret.shift(-1)),
        ]:
            valid = pit & shock.notna() & fwd_series.notna() & (shock != 0.0)
            if int(valid.sum()) < 60:
                continue
            x = shock[valid].to_numpy()
            y = fwd_series[valid].to_numpy()
            beta = float(np.cov(x, y, ddof=1)[0, 1] / max(np.var(x, ddof=1), 1e-12))
            corr = float(np.corrcoef(x, y)[0, 1])
            n_obs = len(x)
            t_stat = corr * np.sqrt((n_obs - 2) / max(1.0 - corr * corr, 1e-12))
            rows.append(
                {
                    "ticker": ticker,
                    "tier": dataset.universe.tier_of(ticker),
                    "horizon": label,
                    "beta_bps_per_sigma": beta * 10_000.0,
                    "corr": corr,
                    "t_stat": t_stat,
                    "n_obs": n_obs,
                }
            )

        # 2. Multi-day cumulative residual response
        for h in horizons:
            fwd_cum = resid.rolling(window=h).sum().shift(-h)
            valid = pit & shock.notna() & fwd_cum.notna() & (shock != 0.0)
            if int(valid.sum()) < 60:
                continue
            x = shock[valid].to_numpy()
            y = fwd_cum[valid].to_numpy()
            beta = float(np.cov(x, y, ddof=1)[0, 1] / max(np.var(x, ddof=1), 1e-12))
            corr = float(np.corrcoef(x, y)[0, 1])
            n_obs = len(x)
            t_stat = corr * np.sqrt((n_obs - 2) / max(1.0 - corr * corr, 1e-12))
            rows.append(
                {
                    "ticker": ticker,
                    "tier": dataset.universe.tier_of(ticker),
                    "horizon": f"t+{h}d_resid",
                    "beta_bps_per_sigma": beta * 10_000.0,
                    "corr": corr,
                    "t_stat": t_stat,
                    "n_obs": n_obs,
                }
            )
    return pd.DataFrame(rows)


def analyze_catalyst_event_study(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    catalysts: list[str],
    window: tuple[int, int] = (-2, 5),
) -> pd.DataFrame:
    """Event study of optical basket residual CAR around hyperscaler/anchor earnings.

    Splits catalyst events by whether the catalyst's announcement-day excess return
    was positive ('beat_up') or negative ('miss_down').
    """
    idx = dataset.returns.index
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    pit = dataset.pit_mask[tradable]
    optics_basket_resid = factor_residuals[tradable].where(pit).mean(axis=1)

    rows = []
    pre, post = window
    for cat in catalysts:
        dates = dataset.earnings_dates.get(cat, [])
        if cat not in dataset.returns.columns:
            continue
        cat_excess = dataset.returns[cat] - dataset.returns["QQQ"]
        for edate in dates:
            ed = pd.Timestamp(edate).normalize()
            pos = int(idx.searchsorted(ed))
            if pos + pre < 0 or pos + post >= len(idx):
                continue
            if abs((idx[pos] - ed).days) > 4:
                continue
            # Reaction day is max absolute excess return on pos or pos+1 (AMC vs BMO releases)
            day0_ret = cat_excess.iloc[pos]
            day1_ret = cat_excess.iloc[pos + 1] if pos + 1 < len(idx) else 0.0
            surprise = day1_ret if abs(day1_ret) > abs(day0_ret) else day0_ret
            if not np.isfinite(surprise):
                continue
            direction = "positive_shock" if surprise >= 0 else "negative_shock"
            event_slice = optics_basket_resid.iloc[pos + pre : pos + post + 1].fillna(0.0)
            car = event_slice.cumsum().to_numpy()
            for offset_i, rel_day in enumerate(range(pre, post + 1)):
                rows.append(
                    {
                        "catalyst": cat,
                        "event_date": idx[pos],
                        "direction": direction,
                        "catalyst_surprise": float(surprise),
                        "rel_day": rel_day,
                        "optics_resid": float(event_slice.iloc[offset_i]),
                        "optics_car": float(car[offset_i]),
                    }
                )
    return pd.DataFrame(rows)
