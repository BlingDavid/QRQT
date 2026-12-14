"""Market-neutral, beta-neutral, volatility-targeted portfolio construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrqt.config import PortfolioConfig
from qrqt.data.dataset import MarketDataset


@dataclass
class PortfolioConstructionResult:
    """Target weights (including ETF hedge legs) and ex-ante risk diagnostics."""

    target_weights: pd.DataFrame          # dates x (tradable + hedge ETFs)
    optics_weights: pd.DataFrame          # dates x tradable
    hedge_weights: pd.DataFrame           # dates x hedge ETFs
    ex_ante_vol: pd.Series                # Annualized causal ex-ante portfolio vol
    ex_ante_betas: pd.DataFrame           # Residual ex-ante factor betas after hedging
    gross_leverage: pd.Series
    net_exposure: pd.Series


def _project_dollar_and_beta_neutral(
    w: np.ndarray,
    beta_matrix: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Project weight vector onto the nullspace of [1, beta_factors] over active names.

    Solves min ||u - w||_2^2 s.t. A' u = 0 where columns of A are [1, beta_1, ..., beta_k].
    """
    idx = np.where(active_mask)[0]
    m = len(idx)
    if m < 2:
        return np.zeros_like(w)

    w_act = w[idx].copy()
    # Build constraint matrix A (m x c)
    cols = [np.ones(m, dtype=float)]
    if beta_matrix.size > 0 and m >= beta_matrix.shape[1] + 2:
        for f in range(beta_matrix.shape[1]):
            b = beta_matrix[idx, f]
            if np.all(np.isfinite(b)) and np.std(b) > 1e-4:
                cols.append(b)
    A = np.column_stack(cols)
    # Regularized normal equations for numerical stability
    ata = A.T @ A + 1e-6 * np.eye(A.shape[1])
    proj = w_act - A @ np.linalg.solve(ata, A.T @ w_act)

    out = np.zeros_like(w)
    out[idx] = proj
    return out


def construct_portfolio_weights(
    signals: pd.DataFrame,
    dataset: MarketDataset,
    factor_betas: dict[str, pd.DataFrame],
    cfg: PortfolioConfig,
) -> PortfolioConstructionResult:
    """Build strictly causal target portfolio weights at each date t.

    Pipeline at close of date t (using strictly data <= t):
      1. Inverse-volatility risk-parity scaling of raw alpha scores.
      2. Constrained projection for dollar-neutrality and factor beta-neutrality.
      3. Iterative single-name cap (`max_single_name_weight`) and supply-chain tier
         net exposure cap (`max_tier_net_weight`), re-centering to dollar-neutral.
      4. Optional liquid ETF hedge leg (`SMH`, `QQQ`) to absorb residual factor beta
         left after single-name capping.
      5. Causal shrinkage-covariance volatility targeting (`target_annual_vol`) capped
         by `max_gross_leverage`.
      6. No-trade rebalance deadband (`rebalance_deadband`) to suppress tiny churn
         while still forcing immediate exits when an asset's target becomes 0.
    """
    dates = signals.index
    tradable = [t for t in signals.columns if t in dataset.returns.columns]
    hedge_factors = [
        f for f in cfg.neutralize_factors if f in factor_betas and f in dataset.returns.columns
    ]
    all_assets = tradable + ([f for f in hedge_factors if f not in tradable] if cfg.use_etf_hedge_leg else [])
    hedge_cols = [f for f in hedge_factors if f not in tradable]

    n_dates = len(dates)
    n_trad = len(tradable)
    n_all = len(all_assets)

    sig_np = signals[tradable].fillna(0.0).to_numpy(dtype=float)
    pit_np = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False).to_numpy(dtype=bool)
    ret_all = dataset.returns.reindex(index=dates, columns=all_assets).to_numpy(dtype=float)

    # Causal rolling asset volatility (trailing vol_lookback)
    vol_df = (
        dataset.returns.reindex(index=dates, columns=tradable)
        .rolling(window=cfg.vol_lookback, min_periods=max(15, cfg.vol_lookback // 2))
        .std()
        * np.sqrt(252.0)
    )
    vol_np = vol_df.clip(lower=0.12, upper=2.50).fillna(0.45).to_numpy(dtype=float)

    # Align factor beta arrays (n_dates x n_trad x n_factors)
    n_f = len(hedge_factors)
    beta_tensor = np.zeros((n_dates, n_trad, n_f), dtype=float)
    for fi, fname in enumerate(hedge_factors):
        b_df = factor_betas[fname].reindex(index=dates, columns=tradable)
        beta_tensor[:, :, fi] = b_df.fillna(0.0).clip(-3.0, 3.0).to_numpy(dtype=float)

    # Map supply-chain tiers to integer index groups for tier net caps
    tier_groups: dict[str, list[int]] = {}
    for j, tkr in enumerate(tradable):
        tier_groups.setdefault(dataset.universe.tier_of(tkr), []).append(j)

    weights_all = np.zeros((n_dates, n_all), dtype=float)
    ex_ante_vol = np.full(n_dates, np.nan, dtype=float)
    ex_ante_betas = np.zeros((n_dates, n_f), dtype=float)

    w_prev = np.zeros(n_all, dtype=float)
    L = cfg.vol_lookback

    for t in range(n_dates):
        active = pit_np[t] & (np.abs(sig_np[t]) > 1e-10)
        if int(active.sum()) < 2:
            # Flatten cleanly if fewer than 2 active signals
            w_prev = np.zeros(n_all, dtype=float)
            weights_all[t] = 0.0
            continue

        # Scheduled rebalance cadence (strictly causal): on off-schedule days, hold
        # prior weights UNLESS a held position must exit (PIT exit or earnings blackout),
        # in which case rebalance cleanly so dollar & factor neutrality never drift.
        forced_exit = bool(np.any((np.abs(w_prev[:n_trad]) > 1e-10) & (~active)))
        is_rebal_day = (
            (cfg.rebalance_every_n_days <= 1)
            or (t % cfg.rebalance_every_n_days == 0)
            or (np.abs(w_prev).sum() < 1e-10)
            or forced_exit
        )
        if not is_rebal_day:
            w_hold = w_prev.copy()
            weights_all[t] = w_hold
            w_prev = w_hold
            for fi, fname in enumerate(hedge_factors):
                b_opt = float(w_hold[:n_trad] @ beta_tensor[t, :, fi])
                b_etf = w_hold[all_assets.index(fname)] if fname in all_assets[n_trad:] else 0.0
                ex_ante_betas[t, fi] = b_opt + b_etf
            continue

        # 1. Inverse-volatility scaled alpha
        raw_w = np.where(active, sig_np[t] / vol_np[t], 0.0)

        # 2. Dollar-neutral and factor-beta-neutral projection inside optics
        w_opt = _project_dollar_and_beta_neutral(raw_w, beta_tensor[t], active)
        gross_opt = float(np.abs(w_opt).sum())
        if gross_opt < 1e-10:
            w_prev = np.zeros(n_all, dtype=float)
            weights_all[t] = 0.0
            continue
        w_opt = w_opt / gross_opt  # Normalize to unit gross before scaling

        # 3. Single-name & supply-chain tier net exposure caps (proportional to unit gross)
        max_name_unit = cfg.max_single_name_weight / max(cfg.max_gross_leverage * 0.5, 1.0)
        for _ in range(3):
            w_opt = np.clip(w_opt, -max_name_unit, max_name_unit)
            # Enforce tier net cap
            for grp_idx in tier_groups.values():
                t_net = float(w_opt[grp_idx].sum())
                cap_t = cfg.max_tier_net_weight / max(cfg.max_gross_leverage * 0.5, 1.0)
                if abs(t_net) > cap_t and len(grp_idx) > 0:
                    excess = t_net - np.sign(t_net) * cap_t
                    act_grp = [i for i in grp_idx if active[i]]
                    if act_grp:
                        w_opt[act_grp] -= excess / len(act_grp)
            # Re-center dollar neutrality over active names
            act_idx = np.where(active)[0]
            if len(act_idx) > 0:
                w_opt[act_idx] -= w_opt[act_idx].mean()
        w_opt = np.where(active, w_opt, 0.0)

        # 4. Compute residual factor betas and optional ETF hedge leg
        w_vec = np.zeros(n_all, dtype=float)
        w_vec[:n_trad] = w_opt
        if cfg.use_etf_hedge_leg and hedge_cols:
            # Residual beta of optics leg to each hedge factor
            for fi, fname in enumerate(hedge_factors):
                if fname in all_assets[n_trad:]:
                    h_pos = all_assets.index(fname)
                    res_beta = float(w_opt @ beta_tensor[t, :, fi])
                    # Hedge with opposite ETF weight, capped at 0.30 of unit optics gross
                    w_vec[h_pos] = np.clip(-res_beta, -0.30, 0.30)

        # 5. Strictly causal portfolio volatility targeting (shrunk trailing covariance)
        start = max(0, t - L + 1)
        win_ret = ret_all[start : t + 1, :]
        # Fill missing pre-IPO entries in unused columns with 0
        nz = np.where(np.abs(w_vec) > 1e-10)[0]
        if len(nz) > 0 and win_ret.shape[0] >= 15:
            sub_r = np.nan_to_num(win_ret[:, nz], nan=0.0)
            cov = np.cov(sub_r, rowvar=False, ddof=1)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            # Shrink 20% toward diagonal to guard against small-sample estimation error
            diag_cov = np.diag(np.diag(cov))
            cov_shrunk = 0.80 * cov + 0.20 * diag_cov
            w_nz = w_vec[nz]
            port_var = float(w_nz @ cov_shrunk @ w_nz)
            ann_vol_unit = np.sqrt(max(port_var, 1e-10) * 252.0)
        else:
            ann_vol_unit = 0.15

        scale = cfg.target_annual_vol / max(ann_vol_unit, 0.03)
        gross_after = float(np.abs(w_vec).sum()) * scale
        if gross_after > cfg.max_gross_leverage:
            scale *= cfg.max_gross_leverage / gross_after

        w_target = w_vec * scale

        # Final hard clip on single-name optics weights
        w_target[:n_trad] = np.clip(
            w_target[:n_trad], -cfg.max_single_name_weight, cfg.max_single_name_weight
        )

        # 6. No-trade deadband: keep previous weight if delta < deadband AND still active
        if cfg.rebalance_deadband > 0.0 and t > 0:
            delta = np.abs(w_target - w_prev)
            keep_prev = delta < cfg.rebalance_deadband
            # Never hold onto an asset whose target is 0 (blackout or PIT exit)
            force_zero = np.abs(w_target) < 1e-10
            w_final = np.where(keep_prev & (~force_zero), w_prev, w_target)
            # Re-verify gross leverage ceiling after deadband
            g_fin = float(np.abs(w_final).sum())
            if g_fin > cfg.max_gross_leverage:
                w_final *= cfg.max_gross_leverage / g_fin
        else:
            w_final = w_target

        weights_all[t] = w_final
        w_prev = w_final

        # Record causal ex-ante diagnostics
        ex_ante_vol[t] = ann_vol_unit * scale
        for fi, fname in enumerate(hedge_factors):
            b_opt = float(w_final[:n_trad] @ beta_tensor[t, :, fi])
            b_etf = w_final[all_assets.index(fname)] if fname in all_assets[n_trad:] else 0.0
            ex_ante_betas[t, fi] = b_opt + b_etf

    w_df = pd.DataFrame(weights_all, index=dates, columns=all_assets)
    optics_df = w_df[tradable]
    hedge_df = w_df[hedge_cols] if hedge_cols else pd.DataFrame(index=dates)

    return PortfolioConstructionResult(
        target_weights=w_df,
        optics_weights=optics_df,
        hedge_weights=hedge_df,
        ex_ante_vol=pd.Series(ex_ante_vol, index=dates, name="ex_ante_vol"),
        ex_ante_betas=pd.DataFrame(ex_ante_betas, index=dates, columns=hedge_factors),
        gross_leverage=w_df.abs().sum(axis=1).rename("gross_leverage"),
        net_exposure=w_df.sum(axis=1).rename("net_exposure"),
    )
