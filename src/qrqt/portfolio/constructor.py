"""Convex cost-aware, beta-neutral, volatility-targeted portfolio construction."""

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


def _project_box_tier_gross(
    z: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    tier_groups: list[list[int]],
    tier_cap: float,
    max_gross: float,
) -> np.ndarray:
    """Project weight vector onto box bounds, supply-chain tier net caps, and L1 gross cap."""
    z = np.clip(z, lb, ub)
    if tier_groups:
        for _ in range(3):
            changed = False
            for grp in tier_groups:
                net = float(z[grp].sum())
                if abs(net) > tier_cap:
                    z[grp] -= (net - np.sign(net) * tier_cap) / len(grp)
                    z = np.clip(z, lb, ub)
                    changed = True
            if not changed:
                break
    gross = float(np.abs(z).sum())
    if gross > max_gross and gross > 1e-12:
        z = z * (max_gross / gross)
    return z


def _solve_cost_aware_qp(
    alpha: np.ndarray,
    cov: np.ndarray,
    A: np.ndarray,
    w_prev: np.ndarray,
    cost_vec: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    tier_groups: list[list[int]],
    tier_cap: float,
    max_gross: float,
    max_iters: int = 80,
) -> np.ndarray:
    """Solve convex cost-aware QP via ADMM over active variables.

    min_w  0.5 * w' cov w - alpha' w + cost_vec' |w - w_prev|
    s.t.   A w = 0, lb <= w <= ub, |sum_{i in g} w_i| <= tier_cap, ||w||_1 <= max_gross
    """
    n, m = len(alpha), A.shape[0]
    rho = max(float(np.mean(np.diag(cov))) * 2.0, 0.25)

    kkt = np.zeros((n + m, n + m), dtype=float)
    kkt[:n, :n] = cov + rho * np.eye(n)
    kkt[:n, n:] = A.T
    kkt[n:, :n] = A
    kkt[n:, n:] = -1e-9 * np.eye(m)
    kkt_nn = np.linalg.inv(kkt)[:n, :n]

    w = np.clip(w_prev.copy(), lb, ub)
    z = w.copy()
    u = np.zeros(n, dtype=float)
    thresh = cost_vec / rho
    rho_sq = rho * rho

    for _ in range(max_iters):
        w = kkt_nn @ (alpha + rho * (z - u))
        d = (w + u) - w_prev
        z_prox = w_prev + np.sign(d) * np.maximum(np.abs(d) - thresh, 0.0)
        z_new = _project_box_tier_gross(z_prox, lb, ub, tier_groups, tier_cap, max_gross)
        dw = w - z_new
        dz = z_new - z
        z = z_new
        u += dw
        if float(np.dot(dw, dw)) < 1e-12 and rho_sq * float(np.dot(dz, dz)) < 1e-12:
            break

    return z


class DailyPortfolioOptimizer:
    """Strictly causal single-step convex QP optimizer for open- or closed-loop execution."""

    def __init__(
        self,
        signals: pd.DataFrame,
        dataset: MarketDataset,
        factor_betas: dict[str, pd.DataFrame],
        cfg: PortfolioConfig,
        risk_scale: pd.Series | None = None,
        half_spread_bps: pd.DataFrame | None = None,
    ) -> None:
        self.cfg = cfg
        self.dates = signals.index
        self.tradable = [t for t in signals.columns if t in dataset.returns.columns]
        self.hedge_factors = [
            f for f in cfg.neutralize_factors if f in factor_betas and f in dataset.returns.columns
        ]
        self.hedge_cols = [f for f in self.hedge_factors if f not in self.tradable]
        self.all_assets = self.tradable + (self.hedge_cols if cfg.use_etf_hedge_leg else [])
        self.n_trad = len(self.tradable)
        self.n_all = len(self.all_assets)
        self.n_f = len(self.hedge_factors)
        self.hedge_pos = {
            f: self.all_assets.index(f) for f in self.hedge_factors if f in self.all_assets[self.n_trad :]
        }

        self.sig_np = signals[self.tradable].fillna(0.0).to_numpy(dtype=float)
        self.pit_np = (
            dataset.pit_mask.reindex(index=self.dates, columns=self.tradable).fillna(False).to_numpy(dtype=bool)
        )
        self.ret_all = dataset.returns.reindex(index=self.dates, columns=self.all_assets).to_numpy(dtype=float)
        self.risk_scale_np = (
            risk_scale.reindex(self.dates).ffill().fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=float)
            if risk_scale is not None
            else np.ones(len(self.dates), dtype=float)
        )

        # Strictly causal per-asset transaction cost input (decimal half-spread) for QP L1 penalty
        if half_spread_bps is not None:
            hs_arr = half_spread_bps.reindex(index=self.dates, columns=self.all_assets).ffill().fillna(5.0).to_numpy(dtype=float)
        else:
            floors = np.array([dataset.universe.spread_floor_bps(a) for a in self.all_assets], dtype=float)
            hs_arr = np.tile(floors, (len(self.dates), 1))
        self.cost_dec = hs_arr / 10_000.0

        self.beta_tensor = np.zeros((len(self.dates), self.n_trad, self.n_f), dtype=float)
        for fi, fname in enumerate(self.hedge_factors):
            self.beta_tensor[:, :, fi] = (
                factor_betas[fname].reindex(index=self.dates, columns=self.tradable).fillna(0.0).clip(-3.0, 3.0)
            )

        self.tier_groups: dict[str, list[int]] = {}
        for j, tkr in enumerate(self.tradable):
            self.tier_groups.setdefault(dataset.universe.tier_of(tkr), []).append(j)

    def ex_ante_factor_betas(self, t: int, w_row: np.ndarray) -> np.ndarray:
        """Compute residual ex-ante factor betas of weight vector `w_row` at date index `t`."""
        betas = np.zeros(self.n_f, dtype=float)
        for fi, fname in enumerate(self.hedge_factors):
            betas[fi] = float(w_row[: self.n_trad] @ self.beta_tensor[t, :, fi]) + (
                w_row[self.hedge_pos[fname]] if fname in self.hedge_pos else 0.0
            )
        return betas

    def step(
        self,
        t: int,
        w_prev: np.ndarray,
        extra_risk_scale: float = 1.0,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Compute strictly causal optimal target weights at date index `t` given live `w_prev`."""
        cfg = self.cfg
        active_opt = self.pit_np[t] & (np.abs(self.sig_np[t]) > 1e-10)
        eff_scale = float(np.clip(self.risk_scale_np[t] * extra_risk_scale, 0.0, 1.0))

        if int(active_opt.sum()) < 2 or eff_scale <= 1e-6:
            z = np.zeros(self.n_all, dtype=float)
            return z, 0.0, np.zeros(self.n_f, dtype=float)

        # Optional multi-day cadence (still forces immediate rebalance on PIT/blackout exits)
        forced_exit = bool(np.any((np.abs(w_prev[: self.n_trad]) > 1e-10) & (~active_opt)))
        if (
            cfg.rebalance_every_n_days > 1
            and (t % cfg.rebalance_every_n_days != 0)
            and (np.abs(w_prev).sum() >= 1e-10)
            and not forced_exit
        ):
            return w_prev.copy(), np.nan, self.ex_ante_factor_betas(t, w_prev)

        # Active variable subset: active tradable optics + ETF hedge legs (inactive optics fixed to exact 0.0)
        act_opt_idx = np.where(active_opt)[0]
        hedge_idx = np.arange(self.n_trad, self.n_all)
        act_all = np.concatenate([act_opt_idx, hedge_idx])
        m_opt, n_act = len(act_opt_idx), len(act_all)

        # 1. Strictly causal 20%-shrunk annualized covariance matrix over active subset
        win_ret = self.ret_all[max(0, t - cfg.vol_lookback + 1) : t + 1, :]
        if win_ret.shape[0] >= 15:
            sub_r = np.nan_to_num(win_ret[:, act_all], nan=0.0)
            cov_d = np.cov(sub_r, rowvar=False, ddof=1)
            cov_d = np.array([[float(cov_d)]]) if cov_d.ndim == 0 else cov_d
            cov_ann = (0.80 * cov_d + 0.20 * np.diag(np.diag(cov_d))) * 252.0
            # Floor diagonal variance at (12% ann vol)^2 for numerical conditioning
            diag_floor = np.maximum(np.diag(cov_ann), 0.12**2)
            np.fill_diagonal(cov_ann, diag_floor)
        else:
            cov_ann = np.eye(n_act, dtype=float) * (0.35**2)

        # 2. Exact linear neutrality constraint matrix A w = 0:
        #    Row 0: optics dollar neutrality; Rows 1..k: SMH/QQQ factor beta neutrality
        rows: list[np.ndarray] = []
        dollar_row = np.zeros(n_act, dtype=float)
        dollar_row[:m_opt] = 1.0
        rows.append(dollar_row)

        for fi, fname in enumerate(self.hedge_factors):
            brow = np.zeros(n_act, dtype=float)
            b_opt = self.beta_tensor[t, act_opt_idx, fi]
            has_etf = fname in self.hedge_pos
            if has_etf or (m_opt >= self.n_f + 2 and np.std(b_opt) > 1e-4):
                brow[:m_opt] = b_opt
                if has_etf:
                    brow[m_opt + (self.hedge_pos[fname] - self.n_trad)] = 1.0
                rows.append(brow)
        A = np.vstack(rows)

        # 3. Calibrate annualized alpha scale so unconstrained beta-neutral MV portfolio hits eff_target_vol
        eff_target_vol = cfg.target_annual_vol * eff_scale
        eff_max_gross = cfg.max_gross_leverage * eff_scale
        eff_max_name = cfg.max_single_name_weight * eff_scale
        eff_max_tier = cfg.max_tier_net_weight * eff_scale

        alpha_raw = np.zeros(n_act, dtype=float)
        alpha_raw[:m_opt] = self.sig_np[t, act_opt_idx]

        # Single KKT solve for unconstrained zero-cost direction w0 = argmin_{Aw=0} 0.5 w'cov w - alpha_raw' w
        m_c = A.shape[0]
        kkt0 = np.zeros((n_act + m_c, n_act + m_c), dtype=float)
        kkt0[:n_act, :n_act] = cov_ann + 1e-6 * np.eye(n_act)
        kkt0[:n_act, n_act:] = A.T
        kkt0[n_act:, :n_act] = A
        kkt0[n_act:, n_act:] = -1e-9 * np.eye(m_c)
        rhs0 = np.zeros(n_act + m_c, dtype=float)
        rhs0[:n_act] = alpha_raw
        w0 = np.linalg.solve(kkt0, rhs0)[:n_act]
        vol0 = float(np.sqrt(max(float(w0 @ cov_ann @ w0), 1e-12)))
        if vol0 < 1e-8 or float(np.abs(w0[:m_opt]).sum()) < 1e-10:
            z = np.zeros(self.n_all, dtype=float)
            return z, 0.0, np.zeros(self.n_f, dtype=float)

        alpha_cal = alpha_raw * (eff_target_vol / max(vol0, 1e-4))

        # 4. Box bounds, local active tier index groups, and L1 transaction-cost vector
        lb = np.full(n_act, -eff_max_name, dtype=float)
        ub = np.full(n_act, eff_max_name, dtype=float)
        if n_act > m_opt:
            etf_cap = min(0.45 * eff_max_gross, 0.60)
            lb[m_opt:] = -etf_cap
            ub[m_opt:] = etf_cap

        opt_to_local = {int(orig): loc for loc, orig in enumerate(act_opt_idx)}
        local_tiers = [
            [opt_to_local[i] for i in grp if i in opt_to_local]
            for grp in self.tier_groups.values()
        ]
        local_tiers = [g for g in local_tiers if len(g) > 0]

        # Objective is normalized by risk aversion lambda = 1 / eff_target_vol (since alpha_cal targets eff_target_vol).
        # Scale annualized L1 spread cost by the same 1 / lambda = eff_target_vol so alpha and TC share identical units.
        cost_vec = cfg.tc_aversion * self.cost_dec[t, act_all] * (252.0 / 15.0) * eff_target_vol
        w_prev_act = w_prev[act_all]

        w_act = _solve_cost_aware_qp(
            alpha=alpha_cal,
            cov=cov_ann,
            A=A,
            w_prev=w_prev_act,
            cost_vec=cost_vec,
            lb=lb,
            ub=ub,
            tier_groups=local_tiers,
            tier_cap=eff_max_tier,
            max_gross=eff_max_gross,
        )

        # Optional legacy deadband if user explicitly sets rebalance_deadband > 0
        w_full = np.zeros(self.n_all, dtype=float)
        w_full[act_all] = w_act
        if cfg.rebalance_deadband > 0.0 and t > 0:
            keep = (np.abs(w_full - w_prev) < cfg.rebalance_deadband) & (np.abs(w_full) >= 1e-10)
            w_full = np.where(keep, w_prev, w_full)
            g_fin = float(np.abs(w_full).sum())
            if g_fin > eff_max_gross > 1e-12:
                w_full *= eff_max_gross / g_fin

        # Strictly enforce exact 0.0 on inactive / blackout optics
        w_full[: self.n_trad] = np.where(active_opt, w_full[: self.n_trad], 0.0)
        w_act_fin = w_full[act_all]
        ex_vol = float(np.sqrt(max(float(w_act_fin @ cov_ann @ w_act_fin), 0.0)))
        return w_full, ex_vol, self.ex_ante_factor_betas(t, w_full)


def construct_portfolio_weights(
    signals: pd.DataFrame,
    dataset: MarketDataset,
    factor_betas: dict[str, pd.DataFrame],
    cfg: PortfolioConfig,
    risk_scale: pd.Series | None = None,
    half_spread_bps: pd.DataFrame | None = None,
) -> PortfolioConstructionResult:
    """Build strictly causal target portfolio weights using the convex cost-aware QP."""
    opt = DailyPortfolioOptimizer(
        signals=signals,
        dataset=dataset,
        factor_betas=factor_betas,
        cfg=cfg,
        risk_scale=risk_scale,
        half_spread_bps=half_spread_bps,
    )
    n_dates = len(opt.dates)
    weights_all = np.zeros((n_dates, opt.n_all), dtype=float)
    ex_ante_vol = np.full(n_dates, np.nan)
    ex_ante_betas = np.zeros((n_dates, opt.n_f), dtype=float)
    w_prev = np.zeros(opt.n_all, dtype=float)

    for t in range(n_dates):
        w_t, v_t, b_t = opt.step(t, w_prev)
        weights_all[t] = w_prev = w_t
        ex_ante_vol[t] = v_t
        ex_ante_betas[t] = b_t

    w_df = pd.DataFrame(weights_all, index=opt.dates, columns=opt.all_assets)
    return PortfolioConstructionResult(
        target_weights=w_df,
        optics_weights=w_df[opt.tradable],
        hedge_weights=w_df[opt.hedge_cols] if opt.hedge_cols else pd.DataFrame(index=opt.dates),
        ex_ante_vol=pd.Series(ex_ante_vol, index=opt.dates, name="ex_ante_vol"),
        ex_ante_betas=pd.DataFrame(ex_ante_betas, index=opt.dates, columns=opt.hedge_factors),
        gross_leverage=w_df.abs().sum(axis=1).rename("gross_leverage"),
        net_exposure=w_df.sum(axis=1).rename("net_exposure"),
    )
