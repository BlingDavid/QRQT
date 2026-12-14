"""Causal dynamic factor models (Rolling OLS and Kalman Filter) for residualization."""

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


def estimate_rolling_ols_betas(
    asset_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    window: int = 63,
    min_obs: int = 30,
) -> FactorModelResult:
    """Strictly causal rolling OLS multi-factor regression.

    At date t, betas are estimated using [t - window + 1, ..., t].
    The predictive residual at date t uses betas estimated through t - 1,
    ensuring zero contemporaneous overfitting and zero lookahead.
    """
    dates = asset_returns.index
    assets = list(asset_returns.columns)
    factors = list(factor_returns.columns)
    k = len(factors)

    F = factor_returns.reindex(dates).to_numpy(dtype=float)
    R = asset_returns.to_numpy(dtype=float)
    n_dates, n_assets = R.shape

    betas_arr = np.full((k, n_dates, n_assets), np.nan, dtype=float)
    alpha_arr = np.full((n_dates, n_assets), np.nan, dtype=float)
    resid_arr = np.full((n_dates, n_assets), np.nan, dtype=float)

    for j in range(n_assets):
        y = R[:, j]
        prev_params: np.ndarray | None = None
        for t in range(n_dates):
            # Predictive residual using parameters known strictly through t-1
            if prev_params is not None and np.isfinite(y[t]) and np.all(np.isfinite(F[t])):
                x_t = np.concatenate(([1.0], F[t]))
                resid_arr[t, j] = y[t] - float(x_t @ prev_params)

            # Update rolling OLS estimate through t
            start = max(0, t - window + 1)
            y_win = y[start : t + 1]
            f_win = F[start : t + 1]
            valid = np.isfinite(y_win) & np.all(np.isfinite(f_win), axis=1)
            if int(valid.sum()) < min_obs:
                prev_params = None
                continue

            yv = y_win[valid]
            xv = np.column_stack([np.ones(yv.shape[0]), f_win[valid]])
            # Ridge-stabilized normal equations for numerical robustness
            xtx = xv.T @ xv + 1e-8 * np.eye(k + 1)
            xty = xv.T @ yv
            params = np.linalg.solve(xtx, xty)
            alpha_arr[t, j] = params[0]
            for f_idx in range(k):
                betas_arr[f_idx, t, j] = params[f_idx + 1]
            prev_params = params

    betas_dict = {
        factors[f_idx]: pd.DataFrame(betas_arr[f_idx], index=dates, columns=assets)
        for f_idx in range(k)
    }
    return FactorModelResult(
        betas=betas_dict,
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
    """Strictly causal linear Gaussian Kalman Filter for dynamic factor hedge ratios.

    State equation:       theta_t = theta_{t-1} + w_t,    w_t ~ N(0, Q)
    Observation equation: r_{i,t} = x_t' theta_t + v_t,   v_t ~ N(0, R)
      where theta_t = [alpha_t, beta_{1,t}, ..., beta_{k,t}]'
      and   x_t     = [1, F_{1,t}, ..., F_{k,t}]'.

    Innovation residual nu_t = r_{i,t} - x_t' theta_{t|t-1} is strictly causal.
    """
    dates = asset_returns.index
    assets = list(asset_returns.columns)
    factors = list(factor_returns.columns)
    k = len(factors)
    dim = k + 1

    F = factor_returns.reindex(dates).to_numpy(dtype=float)
    R_mat = asset_returns.to_numpy(dtype=float)
    n_dates, n_assets = R_mat.shape

    betas_arr = np.full((k, n_dates, n_assets), np.nan, dtype=float)
    alpha_arr = np.full((n_dates, n_assets), np.nan, dtype=float)
    resid_arr = np.full((n_dates, n_assets), np.nan, dtype=float)

    # Daily return intercept has ~1e-4 magnitude (variance ~1e-8), whereas factor betas
    # multiply ~1e-2 factor returns and have ~1.0 magnitude. Keep Q_alpha << Q_beta
    # so alpha_t does not absorb short-horizon relative-value mispricing.
    q_diag = np.full(dim, process_noise, dtype=float)
    q_diag[0] = 1e-8
    Q = np.diag(q_diag)

    for j in range(n_assets):
        y = R_mat[:, j]
        # Prior state: alpha=0, factor betas initialized near 0.5 for semiconductors
        theta = np.zeros(dim, dtype=float)
        if k >= 1:
            theta[1] = 0.5
        P = np.eye(dim, dtype=float) * 1.0
        P[0, 0] = 1e-6
        obs_seen = 0

        for t in range(n_dates):
            if not (np.isfinite(y[t]) and np.all(np.isfinite(F[t]))):
                continue

            x_t = np.concatenate(([1.0], F[t]))
            # Predict step: P_{t|t-1} = P_{t-1|t-1} + Q
            P_pred = P + Q
            y_pred = float(x_t @ theta)
            innovation = y[t] - y_pred

            # Update step
            S = float(x_t @ P_pred @ x_t) + obs_noise
            K = (P_pred @ x_t) / S
            theta = theta + K * innovation
            # Joseph-form covariance update for numerical stability
            I_Kx = np.eye(dim) - np.outer(K, x_t)
            P = I_Kx @ P_pred @ I_Kx.T + np.outer(K, K) * obs_noise

            obs_seen += 1
            if obs_seen >= warmup:
                alpha_arr[t, j] = theta[0]
                for f_idx in range(k):
                    betas_arr[f_idx, t, j] = theta[f_idx + 1]
                resid_arr[t, j] = innovation

    betas_dict = {
        factors[f_idx]: pd.DataFrame(betas_arr[f_idx], index=dates, columns=assets)
        for f_idx in range(k)
    }
    return FactorModelResult(
        betas=betas_dict,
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
    """Strictly causal 1D Kalman Filter dynamic hedge ratio for a log-price pair.

    Models: log(P_y,t) = alpha_t + beta_t * log(P_x,t) + spread_t
    Uses slower drift on alpha_t and realistic observation variance so the
    predicted spread represents a persistent tradable mispricing (not white noise).
    Returns DataFrame with columns ['alpha', 'beta', 'spread', 'spread_z'].
    """
    aligned = pd.concat([log_price_y.rename("y"), log_price_x.rename("x")], axis=1)
    idx = aligned.index
    y = aligned["y"].to_numpy(dtype=float)
    x = aligned["x"].to_numpy(dtype=float)
    n = len(idx)

    alpha_out = np.full(n, np.nan)
    beta_out = np.full(n, np.nan)
    spread_out = np.full(n, np.nan)
    z_out = np.full(n, np.nan)

    theta = np.array([0.0, 1.0], dtype=float)
    P = np.eye(2, dtype=float) * 1.0
    Q = np.diag([process_noise_alpha, process_noise_beta])
    obs_seen = 0

    for t in range(n):
        if not (np.isfinite(y[t]) and np.isfinite(x[t])):
            continue
        obs_vec = np.array([1.0, x[t]], dtype=float)
        P_pred = P + Q
        pred = float(obs_vec @ theta)
        innov = y[t] - pred
        S = float(obs_vec @ P_pred @ obs_vec) + obs_noise
        K = (P_pred @ obs_vec) / S
        theta = theta + K * innov
        I_Kx = np.eye(2) - np.outer(K, obs_vec)
        P = I_Kx @ P_pred @ I_Kx.T + np.outer(K, K) * obs_noise

        obs_seen += 1
        if obs_seen >= warmup:
            alpha_out[t] = theta[0]
            beta_out[t] = theta[1]
            spread_out[t] = innov
            z_out[t] = innov / np.sqrt(max(S, 1e-12))

    return pd.DataFrame(
        {
            "alpha": alpha_out,
            "beta": beta_out,
            "spread": spread_out,
            "spread_z": z_out,
        },
        index=idx,
    )
