"""Supply-chain relative-value (stat arb) vs. purely statistical PCA benchmarks.

All estimators (cumulative residual spreads, rolling z-scores, Ornstein-Uhlenbeck
half-lives, and rolling PCA eigenportfolios) are strictly causal / walk-forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from qrqt.config import PCABenchmarkConfig, RelativeValueConfig
from qrqt.data.dataset import MarketDataset
from qrqt.signals.factor_model import estimate_kalman_pair_spread


@dataclass
class RelativeValueOutput:
    """Outputs from the economic relative-value alpha generator."""

    signal: pd.DataFrame          # Mean-reversion alpha scores (dates x tradable)
    spread: pd.DataFrame          # Cumulative tier-relative residual spreads
    zscore: pd.DataFrame          # Causal rolling z-scores of spreads
    ou_halflife: pd.DataFrame     # Causal rolling OU half-life (trading days)
    ou_gate: pd.DataFrame         # Causal stationarity gate in [0, 1]


def rolling_ou_halflife(
    spread_df: pd.DataFrame,
    window: int = 63,
    min_obs: int = 30,
) -> pd.DataFrame:
    """Estimate strictly causal rolling Ornstein-Uhlenbeck half-life in trading days.

    Fits AR(1) difference regression on [t - window + 1, ..., t]:
        dS_s = a + b * S_{s-1} + u_s
    When b < 0 (mean-reverting), HL = -ln(2) / ln(1 + b) (approximated cleanly
    for discrete daily steps; capped to [0.5, 250]). When b >= 0, returns NaN/inf.
    """
    dates = spread_df.index
    cols = list(spread_df.columns)
    S = spread_df.to_numpy(dtype=float)
    n_dates, n_cols = S.shape
    hl = np.full((n_dates, n_cols), np.nan, dtype=float)

    for j in range(n_cols):
        s = S[:, j]
        for t in range(min_obs, n_dates):
            start = max(0, t - window + 1)
            seg = s[start : t + 1]
            if len(seg) < min_obs:
                continue
            x = seg[:-1]
            y = np.diff(seg)
            valid = np.isfinite(x) & np.isfinite(y)
            if int(valid.sum()) < min_obs - 1:
                continue
            xv = x[valid]
            yv = y[valid]
            x_dm = xv - xv.mean()
            denom = float(x_dm @ x_dm)
            if denom < 1e-12:
                continue
            b = float(x_dm @ (yv - yv.mean())) / denom
            if -1.95 < b < -1e-4:
                # Discrete-time exact half-life for S_t = (1 + b) S_{t-1}
                phi = max(1.0 + b, 1e-4)
                val = -np.log(2.0) / np.log(phi)
                if np.isfinite(val) and val > 0.0:
                    hl[t, j] = min(val, 250.0)
            else:
                hl[t, j] = np.inf

    return pd.DataFrame(hl, index=dates, columns=cols)


def compute_economic_rv_signal(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    cfg: RelativeValueConfig,
) -> RelativeValueOutput:
    """Compute strictly causal supply-chain relative-value mean-reversion signal.

    Steps (all strictly causal using data <= t):
      1. Start from Kalman/OLS factor-neutralized daily innovation residuals eps_{i,t}.
      2. Form an exponentially weighted cumulative residual spread S_{i,t} with decay
         calibrated to `residual_lookback` (avoids sudden step-function cliff effects
         of rectangular rolling sums while capturing multi-week divergence).
      3. If `tier_neutral=True`, subtract the equal-weighted PIT-eligible peer mean
         within each supply-chain tier (falling back to overall optical stack mean
         for single-member tiers such as `contract_mfg` = FN, linking FN against
         its downstream transceiver customers).
      4. Standardize S_{i,t} via trailing `zscore_window` mean & std -> z_{i,t}.
      5. Compute causal rolling OU half-life and apply a smooth stationarity gate
         (downweighting spreads whose half-life exceeds `max_ou_halflife`).
      6. Generate mean-reversion alpha: -soft_threshold(z_{i,t}) * ou_gate,
         masked strictly to PIT-eligible assets and cross-sectionally demeaned.
    """
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    dates = dataset.returns.index
    pit = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False)

    # Mask residuals to PIT-eligible dates (never accumulate pre-IPO noise)
    resid = factor_residuals.reindex(index=dates, columns=tradable).where(pit)

    # Exponentially weighted cumulative residual (half-life ~ residual_lookback / 2)
    hl_accum = max(cfg.residual_lookback / 2.0, 2.0)
    decay = np.exp(-np.log(2.0) / hl_accum)
    spread_raw = pd.DataFrame(np.nan, index=dates, columns=tradable, dtype=float)
    for col in tradable:
        r_vals = resid[col].to_numpy(dtype=float)
        p_vals = pit[col].to_numpy(dtype=bool)
        acc = np.full(len(dates), np.nan, dtype=float)
        running = 0.0
        active = False
        for t in range(len(dates)):
            if not p_vals[t] or not np.isfinite(r_vals[t]):
                running *= decay
                if not p_vals[t]:
                    active = False
                continue
            if not active:
                running = r_vals[t]
                active = True
            else:
                running = decay * running + r_vals[t]
            acc[t] = running
        spread_raw[col] = acc

    # Economic supply-chain tier neutralization (causal cross-sectional peer demeaning)
    if cfg.tier_neutral:
        tiers = dataset.universe.tickers_by_tier(tradable_only=True)
        overall_mean = spread_raw.where(pit).mean(axis=1)
        spread = pd.DataFrame(np.nan, index=dates, columns=tradable, dtype=float)
        for tier_name, members in tiers.items():
            present = [m for m in members if m in tradable]
            if not present:
                continue
            tier_df = spread_raw[present].where(pit[present])
            tier_count = pit[present].sum(axis=1)
            tier_mean = tier_df.mean(axis=1)
            # For single-name tiers (e.g., FN in contract_mfg), benchmark against
            # transceiver customers (COHR, LITE, AAOI) or overall optical mean
            if tier_name == "contract_mfg":
                cust = [m for m in tiers.get("transceivers_lasers", []) if m in tradable]
                peer_ref = (
                    spread_raw[cust].where(pit[cust]).mean(axis=1).fillna(overall_mean)
                    if cust
                    else overall_mean
                )
                for m in present:
                    spread[m] = spread_raw[m] - peer_ref
            else:
                ref = tier_mean.where(tier_count >= 2, overall_mean)
                for m in present:
                    spread[m] = spread_raw[m] - ref
    else:
        overall_mean = spread_raw.where(pit).mean(axis=1)
        spread = spread_raw.sub(overall_mean, axis=0)

    spread = spread.where(pit)

    # Build undamped cumulative tier-relative residual price for genuine OU stationarity testing.
    # (Running AR(1) on an EWM-decayed spread artificially forces short half-lives even for trends!)
    if cfg.tier_neutral:
        tiers = dataset.universe.tickers_by_tier(tradable_only=True)
        overall_r = resid.where(pit).mean(axis=1)
        resid_rel = pd.DataFrame(np.nan, index=dates, columns=tradable, dtype=float)
        for tier_name, members in tiers.items():
            present = [m for m in members if m in tradable]
            if not present:
                continue
            tier_r = resid[present].where(pit[present])
            tier_cnt = pit[present].sum(axis=1)
            if tier_name == "contract_mfg":
                cust = [m for m in tiers.get("transceivers_lasers", []) if m in tradable]
                ref_r = resid[cust].where(pit[cust]).mean(axis=1).fillna(overall_r) if cust else overall_r
                for m in present:
                    resid_rel[m] = resid[m] - ref_r
            else:
                ref_r = tier_r.mean(axis=1).where(tier_cnt >= 2, overall_r)
                for m in present:
                    resid_rel[m] = resid[m] - ref_r
    else:
        resid_rel = resid.sub(resid.where(pit).mean(axis=1), axis=0)

    cum_undamped_spread = resid_rel.fillna(0.0).cumsum().where(pit)

    # Causal rolling z-score
    min_p = max(15, cfg.zscore_window // 2)
    roll_mean = spread.rolling(window=cfg.zscore_window, min_periods=min_p).mean()
    roll_std = spread.rolling(window=cfg.zscore_window, min_periods=min_p).std()
    zscore = ((spread - roll_mean) / roll_std.replace(0.0, np.nan)).clip(-cfg.max_z, cfg.max_z)

    # Causal OU half-life on undamped cumulative spread (126d window for stable AR(1) estimation)
    ou_win = max(cfg.ou_window, 126)
    ou_hl = rolling_ou_halflife(cum_undamped_spread, window=ou_win, min_obs=max(42, ou_win // 3))
    # Smooth gate: full weight when HL <= 12d, linear fade to 0.25 at max_ou_halflife, 0.10 if trending/non-reverting
    hl_vals = ou_hl.to_numpy(dtype=float)
    gate_vals = np.where(
        np.isfinite(hl_vals) & (hl_vals > 0.0) & (hl_vals <= cfg.max_ou_halflife),
        np.clip(
            1.0 - np.maximum(hl_vals - 12.0, 0.0) / max(cfg.max_ou_halflife - 12.0, 1.0) * 0.75,
            0.25,
            1.0,
        ),
        0.10,
    )
    gate_vals = np.where(np.isnan(hl_vals), 0.50, gate_vals)
    ou_gate = pd.DataFrame(gate_vals, index=dates, columns=tradable)

    # Soft deadzone around entry_z for turnover discipline:
    # For |z| < entry_z, attenuate smoothly; above entry_z, linear up to max_z
    z_np = zscore.fillna(0.0).to_numpy(dtype=float)
    abs_z = np.abs(z_np)
    soft_mag = np.where(
        abs_z >= cfg.entry_z,
        abs_z - 0.5 * cfg.entry_z,
        0.5 * (abs_z / max(cfg.entry_z, 1e-6)) ** 2 * cfg.entry_z,
    )
    raw_alpha = -np.sign(z_np) * soft_mag * ou_gate.to_numpy(dtype=float)
    signal = pd.DataFrame(raw_alpha, index=dates, columns=tradable).where(pit, 0.0)

    # Causal exponential smoothing aligns holding period with empirical 10-21d RV horizon
    if cfg.signal_ema_halflife > 0.0:
        signal = signal.ewm(halflife=cfg.signal_ema_halflife, adjust=False).mean().where(pit, 0.0)

    # Cross-sectional demean across eligible assets
    active_count = pit.sum(axis=1)
    cs_mean = signal.where(pit).mean(axis=1).fillna(0.0)
    signal = signal.sub(cs_mean, axis=0).where(pit & (active_count >= 2).to_numpy()[:, None], 0.0)

    return RelativeValueOutput(
        signal=signal,
        spread=spread,
        zscore=zscore,
        ou_halflife=ou_hl,
        ou_gate=ou_gate,
    )


def compute_pca_stat_arb_signal(
    dataset: MarketDataset,
    cfg: PCABenchmarkConfig,
) -> pd.DataFrame:
    """Purely statistical rolling PCA eigenportfolio stat-arb benchmark (Avellaneda-Lee style).

    Strictly causal: at date t, fits SVD on standardized trailing `rolling_window`
    returns of currently PIT-eligible tradable assets through t, extracts the
    idiosyncratic residual e_{i,t}, accumulates an exponentially decayed residual
    spread, and computes a rolling z-score mean-reversion signal.
    """
    tradable = [t for t in dataset.universe.tradable_tickers if t in dataset.returns.columns]
    dates = dataset.returns.index
    pit = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False)
    R = dataset.returns.reindex(index=dates, columns=tradable).to_numpy(dtype=float)
    P = pit.to_numpy(dtype=bool)
    n_dates, n_assets = R.shape

    pca_resid = np.full((n_dates, n_assets), np.nan, dtype=float)
    W = cfg.rolling_window
    k_comp = cfg.n_components

    for t in range(W - 1, n_dates):
        # Identify assets eligible at t that have full valid return history in [t-W+1, t]
        win = R[t - W + 1 : t + 1, :]
        elig_t = P[t, :]
        valid_cols = elig_t & np.all(np.isfinite(win), axis=0)
        idx_cols = np.where(valid_cols)[0]
        if len(idx_cols) < max(k_comp + 2, 4):
            continue

        X = win[:, idx_cols]
        mu = X.mean(axis=0)
        sd = X.std(axis=0, ddof=1)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Z = (X - mu) / sd

        # Fit PCA strictly on [t-W+1, ..., t-1] and project day t out-of-sample!
        Z_train = Z[:-1, :]
        try:
            _, _, vt = np.linalg.svd(Z_train, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        k = min(k_comp, vt.shape[0] - 1)
        loadings = vt[:k, :]  # (k, m)
        z_t = Z[-1, :]
        recon = (z_t @ loadings.T) @ loadings
        resid_z = z_t - recon
        # Scale back to return units
        pca_resid[t, idx_cols] = resid_z * sd

    resid_df = pd.DataFrame(pca_resid, index=dates, columns=tradable)
    # Accumulate exponentially decayed residual spread (matching RV lookback)
    spread = resid_df.ewm(halflife=10.0, min_periods=10).mean() * 10.0
    spread = spread.where(pit)

    min_p = max(15, cfg.zscore_window // 2)
    mu_s = spread.rolling(window=cfg.zscore_window, min_periods=min_p).mean()
    sd_s = spread.rolling(window=cfg.zscore_window, min_periods=min_p).std()
    z = ((spread - mu_s) / sd_s.replace(0.0, np.nan)).clip(-3.0, 3.0)

    sig = (-z).where(pit, 0.0).fillna(0.0)
    active_count = pit.sum(axis=1)
    cs_mean = sig.where(pit).mean(axis=1).fillna(0.0)
    sig = sig.sub(cs_mean, axis=0).where(pit & (active_count >= 2).to_numpy()[:, None], 0.0)
    return sig


def analyze_supply_chain_pairs(
    dataset: MarketDataset,
    pairs: list[tuple[str, str, str]],
) -> pd.DataFrame:
    """Evaluate economic supply-chain pairs via Kalman hedge ratio, ADF p-value, and OU half-life.

    Each tuple in `pairs` is (ticker_y, ticker_x, economic_link_label).
    """
    rows = []
    for y_tkr, x_tkr, link in pairs:
        if y_tkr not in dataset.adj_close.columns or x_tkr not in dataset.adj_close.columns:
            continue
        pit_both = (
            dataset.pit_mask[y_tkr]
            if y_tkr in dataset.pit_mask.columns
            else dataset.adj_close[y_tkr].notna()
        ) & (
            dataset.pit_mask[x_tkr]
            if x_tkr in dataset.pit_mask.columns
            else dataset.adj_close[x_tkr].notna()
        )
        lp_y = np.log(dataset.adj_close[y_tkr].where(pit_both))
        lp_x = np.log(dataset.adj_close[x_tkr].where(pit_both))
        kf = estimate_kalman_pair_spread(lp_y, lp_x)
        valid_sp = kf["spread"].dropna()
        if len(valid_sp) < 120:
            continue

        # Static OLS Engle-Granger residual on full overlapping sample for comparison
        both_df = pd.concat([lp_y.rename("y"), lp_x.rename("x")], axis=1).dropna()
        slope, intercept = np.polyfit(both_df["x"], both_df["y"], 1)
        ols_resid = both_df["y"] - (intercept + slope * both_df["x"])

        adf_ols = adfuller(ols_resid, maxlag=5, autolag="AIC", result_object=False)
        adf_kf = adfuller(valid_sp, maxlag=5, autolag="AIC", result_object=False)

        # Estimate OU half-life of OLS spread & Kalman spread
        def _full_hl(s: pd.Series) -> float:
            x = s.iloc[:-1].to_numpy()
            y = np.diff(s.to_numpy())
            b = float(np.cov(x, y, ddof=1)[0, 1] / max(np.var(x, ddof=1), 1e-12))
            if -1.95 < b < -1e-4:
                return float(-np.log(2.0) / np.log(max(1.0 + b, 1e-4)))
            return float("inf")

        rows.append(
            {
                "pair": f"{y_tkr}/{x_tkr}",
                "economic_link": link,
                "n_days": len(both_df),
                "ols_beta": round(float(slope), 3),
                "kalman_beta_end": round(float(kf["beta"].dropna().iloc[-1]), 3),
                "kalman_beta_std": round(float(kf["beta"].dropna().std()), 3),
                "adf_pval_ols": round(float(adf_ols[1]), 4),
                "adf_pval_kalman": round(float(adf_kf[1]), 4),
                "ou_halflife_ols_d": round(_full_hl(ols_resid), 1),
                "ou_halflife_kalman_d": round(_full_hl(valid_sp), 1),
            }
        )
    return pd.DataFrame(rows)
