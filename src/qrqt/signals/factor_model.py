"""Causal dynamic factor models (Rolling OLS and Kalman Filter) and shared signal helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FactorModelResult:
    """Strictly causal factor loadings, predictive residuals, and intercepts."""

    betas: dict[str, pd.DataFrame]       # factor_name -> DataFrame(dates x assets)
    intercepts: pd.DataFrame             # DataFrame(dates x assets)
    residuals: pd.DataFrame              # Causal out-of-sample innovation residuals
    method: str


def cs_demean(signal: pd.DataFrame, active_mask: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectionally demean signal over active assets (zeroing dates with < 2 active)."""
    active_count = active_mask.sum(axis=1)
    cs_mean = signal.where(active_mask).mean(axis=1).fillna(0.0)
    return signal.sub(cs_mean, axis=0).where(
        active_mask & (active_count >= 2).to_numpy()[:, None], 0.0
    )


def l1_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize each cross-sectional row by its L1 norm (safe on all-zero rows)."""
    denom = df.abs().sum(axis=1).replace(0.0, float("nan"))
    return df.div(denom, axis=0).fillna(0.0)


def _kalman_step(
    theta: np.ndarray,
    P: np.ndarray,
    x: np.ndarray,
    y: float,
    Q: np.ndarray,
    obs_noise: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Single causal predict + Joseph-form covariance update step."""
    P_pred = P + Q
    innov = y - float(x @ theta)
    S = float(x @ P_pred @ x) + obs_noise
    K = (P_pred @ x) / S
    theta_new = theta + K * innov
    I_Kx = np.eye(len(theta)) - np.outer(K, x)
    P_new = I_Kx @ P_pred @ I_Kx.T + np.outer(K, K) * obs_noise
    return theta_new, P_new, innov, S


def estimate_rolling_ols_betas(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    window: int = 63,
    min_obs: int = 30,
) -> FactorModelResult:
    """Strictly causal rolling OLS multi-factor regression with t|t-1 predictive residuals."""
    dates, assets, factors = asset_returns.index, list(asset_returns.columns), list(factor_returns.columns)
    k = len(factors)
    F = factor_returns.reindex(dates).to_numpy(dtype=float)
    R = asset_returns.to_numpy(dtype=float)
    n_dates, n_assets = R.shape

    betas_arr = np.full((k, n_dates, n_assets), np.nan)
    alpha_arr = np.full((n_dates, n_assets), np.nan)
    resid_arr = np.full((n_dates, n_assets), np.nan)
    ridge = 1e-8 * np.eye(k + 1)

    for j in range(n_assets):
        y = R[:, j]
        prev_params: np.ndarray | None = None
        for t in range(n_dates):
            if prev_params is not None and np.isfinite(y[t]) and np.all(np.isfinite(F[t])):
                resid_arr[t, j] = y[t] - float(np.concatenate(([1.0], F[t])) @ prev_params)

            start = max(0, t - window + 1)
            y_win, f_win = y[start : t + 1], F[start : t + 1]
            valid = np.isfinite(y_win) & np.all(np.isfinite(f_win), axis=1)
            if int(valid.sum()) < min_obs:
                prev_params = None
                continue

            yv = y_win[valid]
            xv = np.column_stack([np.ones(yv.shape[0]), f_win[valid]])
            params = np.linalg.solve(xv.T @ xv + ridge, xv.T @ yv)
            alpha_arr[t, j] = params[0]
            betas_arr[:, t, j] = params[1:]
            prev_params = params

    return FactorModelResult(
        betas={factors[i]: pd.DataFrame(betas_arr[i], index=dates, columns=assets) for i in range(k)},
        intercepts=pd.DataFrame(alpha_arr, index=dates, columns=assets),
        residuals=pd.DataFrame(resid_arr, index=dates, columns=assets),
        method="ols",
    )


def estimate_kalman_betas(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    process_noise: float = 5e-4,
    obs_noise: float = 1e-3,
    warmup: int = 21,
) -> FactorModelResult:
    """Strictly causal linear Gaussian Kalman Filter for dynamic factor hedge ratios."""
    dates, assets, factors = asset_returns.index, list(asset_returns.columns), list(factor_returns.columns)
    k = len(factors)
    dim = k + 1
    F = factor_returns.reindex(dates).to_numpy(dtype=float)
    R_mat = asset_returns.to_numpy(dtype=float)
    n_dates, n_assets = R_mat.shape

    betas_arr = np.full((k, n_dates, n_assets), np.nan)
    alpha_arr = np.full((n_dates, n_assets), np.nan)
    resid_arr = np.full((n_dates, n_assets), np.nan)

    # Keep Q_alpha << Q_beta so alpha_t does not absorb short-horizon RV mispricing
    Q = np.diag([1e-8] + [process_noise] * k)

    for j in range(n_assets):
        y = R_mat[:, j]
        theta = np.zeros(dim, dtype=float)
        if k >= 1:
            theta[1] = 0.5
        P = np.eye(dim, dtype=float)
        P[0, 0] = 1e-6
        obs_seen = 0

        for t in range(n_dates):
            if not (np.isfinite(y[t]) and np.all(np.isfinite(F[t]))):
                continue
            theta, P, innov, _ = _kalman_step(theta, P, np.concatenate(([1.0], F[t])), y[t], Q, obs_noise)
            obs_seen += 1
            if obs_seen >= warmup:
                alpha_arr[t, j] = theta[0]
                betas_arr[:, t, j] = theta[1:]
                resid_arr[t, j] = innov

    return FactorModelResult(
        betas={factors[i]: pd.DataFrame(betas_arr[i], index=dates, columns=assets) for i in range(k)},
        intercepts=pd.DataFrame(alpha_arr, index=dates, columns=assets),
        residuals=pd.DataFrame(resid_arr, index=dates, columns=assets),
        method="kalman",
    )


def estimate_kalman_pair_spread(
    log_price_y: pd.Series,
    log_price_x: pd.Series,
    process_noise_beta: float = 5e-5,
    process_noise_alpha: float = 5e-6,
    obs_noise: float = 2e-2,
    warmup: int = 30,
) -> pd.DataFrame:
    """Strictly causal 1D Kalman Filter dynamic hedge ratio for a log-price pair."""
    aligned = pd.concat([log_price_y.rename("y"), log_price_x.rename("x")], axis=1)
    idx, y, x = aligned.index, aligned["y"].to_numpy(dtype=float), aligned["x"].to_numpy(dtype=float)
    out = np.full((len(idx), 4), np.nan)

    theta = np.array([0.0, 1.0], dtype=float)
    P = np.eye(2, dtype=float)
    Q = np.diag([process_noise_alpha, process_noise_beta])
    obs_seen = 0

    for t in range(len(idx)):
        if not (np.isfinite(y[t]) and np.isfinite(x[t])):
            continue
        theta, P, innov, S = _kalman_step(theta, P, np.array([1.0, x[t]]), y[t], Q, obs_noise)
        obs_seen += 1
        if obs_seen >= warmup:
            out[t] = (theta[0], theta[1], innov, innov / np.sqrt(max(S, 1e-12)))

    return pd.DataFrame(out, index=idx, columns=["alpha", "beta", "spread", "spread_z"])
