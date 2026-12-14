"""Supply-chain relative-value (stat arb) vs. purely statistical PCA benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from qrqt.config import PCABenchmarkConfig, RelativeValueConfig
from qrqt.data.dataset import MarketDataset
from qrqt.signals.factor_model import cs_demean, estimate_kalman_pair_spread


@dataclass
class RelativeValueOutput:
    """Outputs from the economic relative-value alpha generator."""

    signal: pd.DataFrame          # Mean-reversion alpha scores (dates x tradable)
    spread: pd.DataFrame          # Cumulative tier-relative residual spreads
    zscore: pd.DataFrame          # Causal rolling z-scores of spreads
    ou_halflife: pd.DataFrame     # Causal rolling OU half-life (trading days)
    ou_gate: pd.DataFrame         # Causal stationarity gate in [0, 1]


def _ou_hl_from_arrays(x: np.ndarray, y: np.ndarray, cap: float | None = 250.0) -> float:
    x_dm = x - x.mean()
    denom = float(x_dm @ x_dm)
    if denom < 1e-12:
        return np.nan
    b = float(x_dm @ (y - y.mean())) / denom
    if -1.95 < b < -1e-4:
        val = float(-np.log(2.0) / np.log(max(1.0 + b, 1e-4)))
        if np.isfinite(val) and val > 0.0:
            return min(val, cap) if cap is not None else val
        return np.nan
    return float("inf")


def rolling_ou_halflife(
    spread_df: pd.DataFrame, window: int = 63, min_obs: int = 30
) -> pd.DataFrame:
    """Estimate strictly causal rolling Ornstein-Uhlenbeck half-life in trading days."""
    S = spread_df.to_numpy(dtype=float)
    n_dates, n_cols = S.shape
    hl = np.full((n_dates, n_cols), np.nan)

    for j in range(n_cols):
        s = S[:, j]
        for t in range(min_obs, n_dates):
            seg = s[max(0, t - window + 1) : t + 1]
            if len(seg) < min_obs:
                continue
            x, y = seg[:-1], np.diff(seg)
            valid = np.isfinite(x) & np.isfinite(y)
            if int(valid.sum()) >= min_obs - 1:
                hl[t, j] = _ou_hl_from_arrays(x[valid], y[valid], cap=250.0)

    return pd.DataFrame(hl, index=spread_df.index, columns=spread_df.columns)


def _tier_neutralize(
    frame: pd.DataFrame, dataset: MarketDataset, pit: pd.DataFrame, tier_neutral: bool
) -> pd.DataFrame:
    """Demean frame within each economic supply-chain tier (benchmarking contract_mfg vs transceivers)."""
    overall = frame.where(pit).mean(axis=1)
    if not tier_neutral:
        return frame.sub(overall, axis=0)

    tradable = list(frame.columns)
    tiers = dataset.universe.tickers_by_tier(tradable_only=True)
    out = pd.DataFrame(np.nan, index=frame.index, columns=tradable, dtype=float)
    for tier_name, members in tiers.items():
        present = [m for m in members if m in tradable]
        if not present:
            continue
        if tier_name == "contract_mfg":
            cust = [m for m in tiers.get("transceivers_lasers", []) if m in tradable]
            ref = frame[cust].where(pit[cust]).mean(axis=1).fillna(overall) if cust else overall
        else:
            ref = frame[present].where(pit[present]).mean(axis=1).where(pit[present].sum(axis=1) >= 2, overall)
        for m in present:
            out[m] = frame[m] - ref
    return out


def compute_economic_rv_signal(
    dataset: MarketDataset,
    factor_residuals: pd.DataFrame,
    cfg: RelativeValueConfig,
) -> RelativeValueOutput:
    """Compute strictly causal supply-chain relative-value mean-reversion signal."""
    tradable = [t for t in dataset.universe.tradable_tickers if t in factor_residuals.columns]
    dates = dataset.returns.index
    pit = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False)
    resid = factor_residuals.reindex(index=dates, columns=tradable).where(pit)

    # Exponentially weighted cumulative residual (resets on PIT exits, avoids cliff effects)
    decay = np.exp(-np.log(2.0) / max(cfg.residual_lookback / 2.0, 2.0))
    spread_raw = pd.DataFrame(np.nan, index=dates, columns=tradable, dtype=float)
    for col in tradable:
        r_vals, p_vals = resid[col].to_numpy(dtype=float), pit[col].to_numpy(dtype=bool)
        acc = np.full(len(dates), np.nan)
        running, active = 0.0, False
        for t in range(len(dates)):
            if not p_vals[t] or not np.isfinite(r_vals[t]):
                running *= decay
                active = active and bool(p_vals[t])
                continue
            running = decay * running + r_vals[t] if active else r_vals[t]
            active = True
            acc[t] = running
        spread_raw[col] = acc

    spread = _tier_neutralize(spread_raw, dataset, pit, cfg.tier_neutral).where(pit)

    # Undamped cumulative tier-relative spread for genuine OU stationarity testing
    resid_rel = _tier_neutralize(resid, dataset, pit, cfg.tier_neutral)
    cum_undamped = resid_rel.fillna(0.0).cumsum().where(pit)

    min_p = max(15, cfg.zscore_window // 2)
    roll = spread.rolling(window=cfg.zscore_window, min_periods=min_p)
    zscore = ((spread - roll.mean()) / roll.std().replace(0.0, np.nan)).clip(-cfg.max_z, cfg.max_z)

    # Causal OU half-life gate (full weight <= 12d, linear fade to 0.25 at max_ou_halflife, 0.10 if trending)
    ou_win = max(cfg.ou_window, 126)
    ou_hl = rolling_ou_halflife(cum_undamped, window=ou_win, min_obs=max(42, ou_win // 3))
    hl_vals = ou_hl.to_numpy(dtype=float)
    gate_vals = np.where(
        np.isfinite(hl_vals) & (hl_vals > 0.0) & (hl_vals <= cfg.max_ou_halflife),
        np.clip(1.0 - np.maximum(hl_vals - 12.0, 0.0) / max(cfg.max_ou_halflife - 12.0, 1.0) * 0.75, 0.25, 1.0),
        0.10,
    )
    ou_gate = pd.DataFrame(np.where(np.isnan(hl_vals), 0.50, gate_vals), index=dates, columns=tradable)

    # Soft entry deadzone + OU gate + optional EMA smoothing + cross-sectional demean
    z_np = zscore.fillna(0.0).to_numpy(dtype=float)
    abs_z = np.abs(z_np)
    ez = cfg.entry_z
    soft_mag = np.where(abs_z >= ez, abs_z - 0.5 * ez, 0.5 * (abs_z / max(ez, 1e-6)) ** 2 * ez)
    signal = pd.DataFrame(-np.sign(z_np) * soft_mag * ou_gate.to_numpy(), index=dates, columns=tradable).where(pit, 0.0)
    if cfg.signal_ema_halflife > 0.0:
        signal = signal.ewm(halflife=cfg.signal_ema_halflife, adjust=False).mean().where(pit, 0.0)
    signal = cs_demean(signal, pit)

    return RelativeValueOutput(signal=signal, spread=spread, zscore=zscore, ou_halflife=ou_hl, ou_gate=ou_gate)


def compute_pca_stat_arb_signal(dataset: MarketDataset, cfg: PCABenchmarkConfig) -> pd.DataFrame:
    """Strictly causal rolling PCA eigenportfolio stat-arb benchmark (Avellaneda-Lee style)."""
    tradable = [t for t in dataset.universe.tradable_tickers if t in dataset.returns.columns]
    dates = dataset.returns.index
    pit = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False)
    R = dataset.returns.reindex(index=dates, columns=tradable).to_numpy(dtype=float)
    P = pit.to_numpy(dtype=bool)
    W, k_comp = cfg.rolling_window, cfg.n_components
    pca_resid = np.full(R.shape, np.nan)

    for t in range(W - 1, R.shape[0]):
        win = R[t - W + 1 : t + 1, :]
        idx_cols = np.where(P[t, :] & np.all(np.isfinite(win), axis=0))[0]
        if len(idx_cols) < max(k_comp + 2, 4):
            continue
        X = win[:, idx_cols]
        sd = np.where((raw_sd := X.std(axis=0, ddof=1)) < 1e-8, 1.0, raw_sd)
        Z = (X - X.mean(axis=0)) / sd
        try:
            _, _, vt = np.linalg.svd(Z[:-1, :], full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        loadings = vt[: min(k_comp, vt.shape[0] - 1), :]
        z_t = Z[-1, :]
        pca_resid[t, idx_cols] = (z_t - (z_t @ loadings.T) @ loadings) * sd

    spread = (pd.DataFrame(pca_resid, index=dates, columns=tradable).ewm(halflife=10.0, min_periods=10).mean() * 10.0).where(pit)
    roll = spread.rolling(window=cfg.zscore_window, min_periods=max(15, cfg.zscore_window // 2))
    z = ((spread - roll.mean()) / roll.std().replace(0.0, np.nan)).clip(-3.0, 3.0)
    return cs_demean((-z).where(pit, 0.0).fillna(0.0), pit)


def analyze_supply_chain_pairs(
    dataset: MarketDataset, pairs: list[tuple[str, str, str]]
) -> pd.DataFrame:
    """Evaluate economic supply-chain pairs via Kalman hedge ratio, ADF p-value, and OU half-life."""
    rows = []
    for y_tkr, x_tkr, link in pairs:
        if y_tkr not in dataset.adj_close.columns or x_tkr not in dataset.adj_close.columns:
            continue
        pit_y = dataset.pit_mask[y_tkr] if y_tkr in dataset.pit_mask.columns else dataset.adj_close[y_tkr].notna()
        pit_x = dataset.pit_mask[x_tkr] if x_tkr in dataset.pit_mask.columns else dataset.adj_close[x_tkr].notna()
        pit_both = pit_y & pit_x
        lp_y, lp_x = np.log(dataset.adj_close[y_tkr].where(pit_both)), np.log(dataset.adj_close[x_tkr].where(pit_both))
        kf = estimate_kalman_pair_spread(lp_y, lp_x)
        valid_sp = kf["spread"].dropna()
        if len(valid_sp) < 120:
            continue

        both_df = pd.concat([lp_y.rename("y"), lp_x.rename("x")], axis=1).dropna()
        slope, intercept = np.polyfit(both_df["x"], both_df["y"], 1)
        ols_resid = both_df["y"] - (intercept + slope * both_df["x"])
        adf_ols = adfuller(ols_resid, maxlag=5, autolag="AIC", result_object=False)
        adf_kf = adfuller(valid_sp, maxlag=5, autolag="AIC", result_object=False)
        beta_clean = kf["beta"].dropna()
        rows.append(
            {
                "pair": f"{y_tkr}/{x_tkr}",
                "economic_link": link,
                "n_days": len(both_df),
                "ols_beta": round(float(slope), 3),
                "kalman_beta_end": round(float(beta_clean.iloc[-1]), 3),
                "kalman_beta_std": round(float(beta_clean.std()), 3),
                "adf_pval_ols": round(float(adf_ols[1]), 4),
                "adf_pval_kalman": round(float(adf_kf[1]), 4),
                "ou_halflife_ols_d": round(_ou_hl_from_arrays(ols_resid.iloc[:-1].to_numpy(), np.diff(ols_resid.to_numpy()), cap=None), 1),
                "ou_halflife_kalman_d": round(_ou_hl_from_arrays(valid_sp.iloc[:-1].to_numpy(), np.diff(valid_sp.to_numpy()), cap=None), 1),
            }
        )
    return pd.DataFrame(rows)
