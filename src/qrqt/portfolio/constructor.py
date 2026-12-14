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
    w: np.ndarray, beta_matrix: np.ndarray, active_mask: np.ndarray
) -> np.ndarray:
    """Project weight vector onto nullspace of [1, beta_factors] over active names."""
    idx = np.where(active_mask)[0]
    m = len(idx)
    if m < 2:
        return np.zeros_like(w)

    w_act = w[idx].copy()
    cols = [np.ones(m, dtype=float)]
    if beta_matrix.size > 0 and m >= beta_matrix.shape[1] + 2:
        for f in range(beta_matrix.shape[1]):
            b = beta_matrix[idx, f]
            if np.all(np.isfinite(b)) and np.std(b) > 1e-4:
                cols.append(b)
    A = np.column_stack(cols)
    proj = w_act - A @ np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ w_act)
    out = np.zeros_like(w)
    out[idx] = proj
    return out


def construct_portfolio_weights(
    signals: pd.DataFrame,
    dataset: MarketDataset,
    factor_betas: dict[str, pd.DataFrame],
    cfg: PortfolioConfig,
) -> PortfolioConstructionResult:
    """Build strictly causal target portfolio weights at each date t."""
    dates = signals.index
    tradable = [t for t in signals.columns if t in dataset.returns.columns]
    hedge_factors = [f for f in cfg.neutralize_factors if f in factor_betas and f in dataset.returns.columns]
    hedge_cols = [f for f in hedge_factors if f not in tradable]
    all_assets = tradable + (hedge_cols if cfg.use_etf_hedge_leg else [])
    hedge_pos = {f: all_assets.index(f) for f in hedge_factors if f in all_assets[len(tradable) :]}

    n_dates, n_trad, n_all, n_f = len(dates), len(tradable), len(all_assets), len(hedge_factors)
    sig_np = signals[tradable].fillna(0.0).to_numpy(dtype=float)
    pit_np = dataset.pit_mask.reindex(index=dates, columns=tradable).fillna(False).to_numpy(dtype=bool)
    ret_all = dataset.returns.reindex(index=dates, columns=all_assets).to_numpy(dtype=float)

    vol_np = (
        (
            dataset.returns.reindex(index=dates, columns=tradable)
            .rolling(window=cfg.vol_lookback, min_periods=max(15, cfg.vol_lookback // 2))
            .std()
            * np.sqrt(252.0)
        )
        .clip(lower=0.12, upper=2.50)
        .fillna(0.45)
        .to_numpy(dtype=float)
    )

    beta_tensor = np.zeros((n_dates, n_trad, n_f), dtype=float)
    for fi, fname in enumerate(hedge_factors):
        beta_tensor[:, :, fi] = factor_betas[fname].reindex(index=dates, columns=tradable).fillna(0.0).clip(-3.0, 3.0)

    tier_groups: dict[str, list[int]] = {}
    for j, tkr in enumerate(tradable):
        tier_groups.setdefault(dataset.universe.tier_of(tkr), []).append(j)

    weights_all = np.zeros((n_dates, n_all), dtype=float)
    ex_ante_vol = np.full(n_dates, np.nan)
    ex_ante_betas = np.zeros((n_dates, n_f), dtype=float)
    w_prev = np.zeros(n_all, dtype=float)
    unit_scale_denom = max(cfg.max_gross_leverage * 0.5, 1.0)
    max_name_unit = cfg.max_single_name_weight / unit_scale_denom
    cap_tier_unit = cfg.max_tier_net_weight / unit_scale_denom

    def _record_betas(t_idx: int, w_row: np.ndarray) -> None:
        for fi, fname in enumerate(hedge_factors):
            ex_ante_betas[t_idx, fi] = float(w_row[:n_trad] @ beta_tensor[t_idx, :, fi]) + (
                w_row[hedge_pos[fname]] if fname in hedge_pos else 0.0
            )

    for t in range(n_dates):
        active = pit_np[t] & (np.abs(sig_np[t]) > 1e-10)
        if int(active.sum()) < 2:
            w_prev = np.zeros(n_all, dtype=float)
            continue

        # On off-schedule days hold prior weights unless a held name must exit (PIT/blackout)
        forced_exit = bool(np.any((np.abs(w_prev[:n_trad]) > 1e-10) & (~active)))
        if (
            cfg.rebalance_every_n_days > 1
            and (t % cfg.rebalance_every_n_days != 0)
            and (np.abs(w_prev).sum() >= 1e-10)
            and not forced_exit
        ):
            weights_all[t] = w_prev
            _record_betas(t, w_prev)
            continue

        # 1-2. Inverse-vol alpha -> nullspace [1, beta_factors] projection -> unit gross
        raw_w = np.where(active, sig_np[t] / vol_np[t], 0.0)
        w_opt = _project_dollar_and_beta_neutral(raw_w, beta_tensor[t], active)
        gross_opt = float(np.abs(w_opt).sum())
        if gross_opt < 1e-10:
            w_prev = np.zeros(n_all, dtype=float)
            continue
        w_opt /= gross_opt

        # 3. Iterative single-name & supply-chain tier net caps with dollar-neutral re-centering
        act_idx = np.where(active)[0]
        for _ in range(3):
            w_opt = np.clip(w_opt, -max_name_unit, max_name_unit)
            for grp_idx in tier_groups.values():
                t_net = float(w_opt[grp_idx].sum())
                if abs(t_net) > cap_tier_unit and grp_idx:
                    act_grp = [i for i in grp_idx if active[i]]
                    if act_grp:
                        w_opt[act_grp] -= (t_net - np.sign(t_net) * cap_tier_unit) / len(act_grp)
            w_opt[act_idx] -= w_opt[act_idx].mean()
        w_opt = np.where(active, w_opt, 0.0)

        # 4. Optional liquid ETF hedge leg to mop up post-cap residual factor beta
        w_vec = np.zeros(n_all, dtype=float)
        w_vec[:n_trad] = w_opt
        if cfg.use_etf_hedge_leg:
            for fi, fname in enumerate(hedge_factors):
                if fname in hedge_pos:
                    w_vec[hedge_pos[fname]] = np.clip(-float(w_opt @ beta_tensor[t, :, fi]), -0.30, 0.30)

        # 5. Strictly causal 20%-shrunk covariance volatility targeting + leverage cap
        win_ret = ret_all[max(0, t - cfg.vol_lookback + 1) : t + 1, :]
        nz = np.where(np.abs(w_vec) > 1e-10)[0]
        if len(nz) > 0 and win_ret.shape[0] >= 15:
            cov = np.cov(np.nan_to_num(win_ret[:, nz], nan=0.0), rowvar=False, ddof=1)
            cov = np.array([[float(cov)]]) if cov.ndim == 0 else cov
            cov_shrunk = 0.80 * cov + 0.20 * np.diag(np.diag(cov))
            ann_vol_unit = np.sqrt(max(float(w_vec[nz] @ cov_shrunk @ w_vec[nz]), 1e-10) * 252.0)
        else:
            ann_vol_unit = 0.15

        scale = cfg.target_annual_vol / max(ann_vol_unit, 0.03)
        gross_after = float(np.abs(w_vec).sum()) * scale
        if gross_after > cfg.max_gross_leverage:
            scale *= cfg.max_gross_leverage / gross_after

        w_target = w_vec * scale
        w_target[:n_trad] = np.clip(w_target[:n_trad], -cfg.max_single_name_weight, cfg.max_single_name_weight)

        # 6. No-trade rebalance deadband (still enforces immediate zero exits)
        if cfg.rebalance_deadband > 0.0 and t > 0:
            keep = (np.abs(w_target - w_prev) < cfg.rebalance_deadband) & (np.abs(w_target) >= 1e-10)
            w_final = np.where(keep, w_prev, w_target)
            g_fin = float(np.abs(w_final).sum())
            if g_fin > cfg.max_gross_leverage:
                w_final *= cfg.max_gross_leverage / g_fin
        else:
            w_final = w_target

        weights_all[t] = w_prev = w_final
        ex_ante_vol[t] = ann_vol_unit * scale
        _record_betas(t, w_final)

    w_df = pd.DataFrame(weights_all, index=dates, columns=all_assets)
    return PortfolioConstructionResult(
        target_weights=w_df,
        optics_weights=w_df[tradable],
        hedge_weights=w_df[hedge_cols] if hedge_cols else pd.DataFrame(index=dates),
        ex_ante_vol=pd.Series(ex_ante_vol, index=dates, name="ex_ante_vol"),
        ex_ante_betas=pd.DataFrame(ex_ante_betas, index=dates, columns=hedge_factors),
        gross_leverage=w_df.abs().sum(axis=1).rename("gross_leverage"),
        net_exposure=w_df.sum(axis=1).rename("net_exposure"),
    )
