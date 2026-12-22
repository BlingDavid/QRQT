"""Event-driven daily execution simulator with exact MTM, weight drift, and closed-loop QP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrqt.backtest.costs import build_causal_cost_inputs
from qrqt.config import ExecutionConfig, PortfolioConfig
from qrqt.data.dataset import MarketDataset
from qrqt.portfolio.constructor import DailyPortfolioOptimizer


@dataclass
class BacktestResult:
    """Full daily ledger of executed weights, PnL components, costs, and fills."""

    dates: pd.DatetimeIndex
    executed_weights: pd.DataFrame
    trades: pd.DataFrame
    gross_returns: pd.Series
    net_returns: pd.Series
    spread_cost: pd.Series
    impact_cost: pd.Series
    commission_cost: pd.Series
    borrow_cost: pd.Series
    financing_cost: pd.Series
    total_cost: pd.Series
    turnover: pd.Series                # One-way daily turnover = 0.5 * sum(|dw|)
    gross_leverage: pd.Series
    net_exposure: pd.Series
    drawdown_throttle: pd.Series
    fill_rate: pd.Series               # Fraction of desired trade notional filled
    equity_gross: pd.Series
    equity_net: pd.Series
    asset_gross_pnl: pd.DataFrame      # Per-asset daily gross return contribution
    asset_net_pnl: pd.DataFrame        # Per-asset daily net return contribution
    config_execution: ExecutionConfig
    config_portfolio: PortfolioConfig


def _simulate_ledger(
    dates: pd.DatetimeIndex,
    assets: list[str],
    dataset: MarketDataset,
    port_cfg: PortfolioConfig,
    exec_cfg: ExecutionConfig,
    w_tgt_arr: np.ndarray | None = None,
    optimizer: DailyPortfolioOptimizer | None = None,
    precomputed_costs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series] | None = None,
) -> BacktestResult:
    """Core daily execution engine supporting both precomputed targets and closed-loop QP."""
    n_dates, n_assets = len(dates), len(assets)

    def _arr(df: pd.DataFrame) -> np.ndarray:
        return df.reindex(index=dates, columns=assets).to_numpy(dtype=float)

    adj_open, adj_high, adj_low, adj_close = (
        _arr(dataset.adj_open), _arr(dataset.adj_high), _arr(dataset.adj_low), _arr(dataset.adj_close)
    )
    hs_df, dv_df, adv_df, borrow_s = precomputed_costs or build_causal_cost_inputs(dataset, assets, exec_cfg)
    half_spread_bps, daily_vol, trailing_adv = _arr(hs_df), _arr(dv_df), _arr(adv_df)
    borrow_cal_day = borrow_s.reindex(assets).fillna(0.0035 / 360.0).to_numpy(dtype=float)
    fin_cal_day = exec_cfg.financing_spread_bps / 10_000.0 / 360.0

    fill_modes = {
        "next_open": adj_open,
        "next_vwap": 0.25 * (adj_open + adj_high + adj_low + adj_close),
        "next_close": adj_close,
    }
    if exec_cfg.fill_price_mode not in fill_modes:
        raise ValueError(f"Unsupported fill_price_mode: {exec_cfg.fill_price_mode}")
    fill_px = fill_modes[exec_cfg.fill_price_mode]

    exec_w = np.zeros((n_dates, n_assets))
    trades = np.zeros((n_dates, n_assets))
    asset_gross = np.zeros((n_dates, n_assets))
    asset_net = np.zeros((n_dates, n_assets))
    gross_ret, net_ret, spread_c, impact_c, comm_c, borrow_c, fin_c, turnover = (
        np.zeros(n_dates) for _ in range(8)
    )
    dd_throttle, fill_rate = np.ones(n_dates), np.ones(n_dates)

    w_held = np.zeros(n_assets)
    equity_curr = peak_equity = 1.0
    dd_span = max(port_cfg.drawdown_throttle_max - port_cfg.drawdown_throttle_start, 1e-6)

    for t in range(1, n_dates):
        # 1. Causal drawdown risk throttle from realized equity strictly through close(t-1)
        dd = max(0.0, 1.0 - equity_curr / max(peak_equity, 1e-12))
        throttle = 1.0 - 0.75 * float(np.clip((dd - port_cfg.drawdown_throttle_start) / dd_span, 0.0, 1.0))
        dd_throttle[t] = throttle

        # Target weights decided strictly at close(t-1): closed-loop QP sees actual drifted w_held
        if optimizer is not None:
            w_des, _, _ = optimizer.step(t - 1, w_held, extra_risk_scale=throttle)
        else:
            assert w_tgt_arr is not None
            w_des = w_tgt_arr[t - 1] * throttle

        c_prev, f_curr, c_curr = adj_close[t - 1], fill_px[t], adj_close[t]
        o_curr, h_curr, l_curr = adj_open[t], adj_high[t], adj_low[t]
        valid_bar = (
            np.isfinite(c_prev) & (c_prev > 0.0)
            & np.isfinite(f_curr) & (f_curr > 0.0)
            & np.isfinite(c_curr) & (c_curr > 0.0)
        )

        # 2. Execution mode: aggressive crossing vs resting passive bid/ask limit sim
        #    Note: trade delta is computed against pre-fill drifted positions p_pre = w_held * (1 + r_pre)
        #    so exiting to w_des=0 liquidates 100% of the drifted holding cleanly.
        r_pre_base = np.where(valid_bar, (f_curr / c_prev) - 1.0, 0.0)
        p_pre_base = w_held * (1.0 + r_pre_base)
        dw_des = np.where(valid_bar, w_des - p_pre_base, 0.0)

        eff_fill_px = f_curr.copy()
        eff_impact_mult: float | np.ndarray = 1.0
        adv_sel_bps: float | np.ndarray = 0.0
        if exec_cfg.execution_mode == "aggressive":
            dw = dw_des
            eff_spread_bps: np.ndarray = half_spread_bps[t - 1]
        else:
            hs_dec = half_spread_bps[t - 1] / 10_000.0
            buy_lim, sell_lim = o_curr * (1.0 - hs_dec), o_curr * (1.0 + hs_dec)
            buy_touch = valid_bar & np.isfinite(l_curr) & np.isfinite(o_curr) & (l_curr < buy_lim)
            sell_touch = valid_bar & np.isfinite(h_curr) & np.isfinite(o_curr) & (h_curr > sell_lim)
            is_buy, is_sell = dw_des > 0.0, dw_des < 0.0
            passive_filled = (is_buy & buy_touch) | (is_sell & sell_touch)
            is_exit = (np.abs(w_des) < 1e-10) & (np.abs(w_held) > 1e-10) & valid_bar
            forced_cross = is_exit & (~passive_filled)
            eff_fill_px = np.where(is_buy & buy_touch, buy_lim, np.where(is_sell & sell_touch, sell_lim, f_curr))
            r_pre_eff = np.where(valid_bar, (eff_fill_px / c_prev) - 1.0, 0.0)
            p_pre_eff = w_held * (1.0 + r_pre_eff)
            dw_eff = np.where(valid_bar, w_des - p_pre_eff, 0.0)
            dw = np.where(passive_filled | is_exit, dw_eff, 0.0)
            eff_spread_bps = np.where(forced_cross, half_spread_bps[t - 1], 0.0)
            eff_impact_mult = np.where(forced_cross, 1.0, 0.50)
            adv_sel_bps = np.where(forced_cross, 0.0, exec_cfg.passive_adverse_selection_bps)

        des_notional, act_notional = float(np.abs(dw_des).sum()), float(np.abs(dw).sum())
        fill_rate[t] = min(act_notional / des_notional, 1.0) if des_notional > 1e-10 else 1.0

        # 3. Exact compounded pre-fill / post-fill mark-to-market accounting
        r_pre = np.where(valid_bar, (eff_fill_px / c_prev) - 1.0, 0.0)
        r_post = np.where(valid_bar, (c_curr / eff_fill_px) - 1.0, 0.0)
        p_post_fill = w_held * (1.0 + r_pre) + dw
        p_eod = p_post_fill * (1.0 + r_post)
        g_asset = w_held * ((1.0 + r_pre) * (1.0 + r_post) - 1.0) + dw * r_post

        # 4. Transaction, ACT/360 calendar-day borrow, and prime-brokerage financing carry
        abs_dw = np.abs(dw)
        participation = np.clip((abs_dw * port_cfg.nav_usd * equity_curr) / np.maximum(trailing_adv[t - 1], 1e6), 0.0, 1.0)
        imp_bps = exec_cfg.impact_coeff * daily_vol[t - 1] * np.sqrt(participation) * 10_000.0 * eff_impact_mult

        cal_days = max(1, int((dates[t] - dates[t - 1]).days))
        sp_asset = abs_dw * (eff_spread_bps + adv_sel_bps) / 10_000.0
        imp_asset = abs_dw * imp_bps / 10_000.0
        cm_asset = abs_dw * exec_cfg.commission_bps / 10_000.0
        br_asset = np.maximum(-p_post_fill, 0.0) * borrow_cal_day * cal_days

        gross_post = float(np.abs(p_post_fill).sum())
        fin_total = abs(float(p_post_fill.sum())) * fin_cal_day * cal_days
        fn_asset = (np.abs(p_post_fill) / gross_post) * fin_total if gross_post > 1e-12 else np.zeros(n_assets)

        tot_asset_c = sp_asset + imp_asset + cm_asset + br_asset + fn_asset
        asset_gross[t], asset_net[t] = g_asset, g_asset - tot_asset_c
        gross_ret[t] = float(g_asset.sum())
        spread_c[t], impact_c[t], comm_c[t], borrow_c[t], fin_c[t] = (
            float(sp_asset.sum()),
            float(imp_asset.sum()),
            float(cm_asset.sum()),
            float(br_asset.sum()),
            float(fn_asset.sum()),
        )
        net_ret[t] = gross_ret[t] - spread_c[t] - impact_c[t] - comm_c[t] - borrow_c[t] - fin_c[t]
        turnover[t] = 0.5 * act_notional

        # 5. True end-of-day weight drift (no free phantom rebalancing between trades!)
        w_eod = p_eod / max(1.0 + net_ret[t], 1e-6)
        # Clean machine-precision dust on liquidated positions
        w_eod = np.where(np.abs(p_post_fill) < 1e-12, 0.0, w_eod)

        exec_w[t], trades[t] = w_eod, dw
        equity_curr = max(equity_curr * (1.0 + net_ret[t]), 1e-6)
        peak_equity = max(peak_equity, equity_curr)
        w_held = w_eod

    ser = lambda a, name: pd.Series(a, index=dates, name=name)  # noqa: E731
    gross_s, net_s = ser(gross_ret, "gross_return"), ser(net_ret, "net_return")
    spread_s, impact_s, comm_s, borrow_s, fin_s = (
        ser(spread_c, "spread_cost"),
        ser(impact_c, "impact_cost"),
        ser(comm_c, "commission_cost"),
        ser(borrow_c, "borrow_cost"),
        ser(fin_c, "financing_cost"),
    )
    w_exec_df = pd.DataFrame(exec_w, index=dates, columns=assets)

    return BacktestResult(
        dates=dates,
        executed_weights=w_exec_df,
        trades=pd.DataFrame(trades, index=dates, columns=assets),
        gross_returns=gross_s,
        net_returns=net_s,
        spread_cost=spread_s,
        impact_cost=impact_s,
        commission_cost=comm_s,
        borrow_cost=borrow_s,
        financing_cost=fin_s,
        total_cost=(spread_s + impact_s + comm_s + borrow_s + fin_s).rename("total_cost"),
        turnover=ser(turnover, "turnover"),
        gross_leverage=w_exec_df.abs().sum(axis=1).rename("gross_leverage"),
        net_exposure=w_exec_df.sum(axis=1).rename("net_exposure"),
        drawdown_throttle=ser(dd_throttle, "drawdown_throttle"),
        fill_rate=ser(fill_rate, "fill_rate"),
        equity_gross=(1.0 + gross_s).cumprod().rename("equity_gross"),
        equity_net=(1.0 + net_s).cumprod().rename("equity_net"),
        asset_gross_pnl=pd.DataFrame(asset_gross, index=dates, columns=assets),
        asset_net_pnl=pd.DataFrame(asset_net, index=dates, columns=assets),
        config_execution=exec_cfg,
        config_portfolio=port_cfg,
    )


def run_backtest(
    target_weights: pd.DataFrame,
    dataset: MarketDataset,
    port_cfg: PortfolioConfig,
    exec_cfg: ExecutionConfig,
) -> BacktestResult:
    """Simulate realistic execution of precomputed target weights with exact MTM and weight drift."""
    return _simulate_ledger(
        dates=target_weights.index,
        assets=list(target_weights.columns),
        dataset=dataset,
        port_cfg=port_cfg,
        exec_cfg=exec_cfg,
        w_tgt_arr=target_weights.fillna(0.0).to_numpy(dtype=float),
    )


def run_closed_loop_backtest(
    signals: pd.DataFrame,
    dataset: MarketDataset,
    factor_betas: dict[str, pd.DataFrame],
    port_cfg: PortfolioConfig,
    exec_cfg: ExecutionConfig,
    risk_scale: pd.Series | None = None,
) -> BacktestResult:
    """Run closed-loop convex QP portfolio optimization & execution on live drifted holdings."""
    tradable = [t for t in signals.columns if t in dataset.returns.columns]
    hedge_factors = [f for f in port_cfg.neutralize_factors if f in factor_betas and f in dataset.returns.columns]
    hedge_cols = [f for f in hedge_factors if f not in tradable]
    all_assets = tradable + (hedge_cols if port_cfg.use_etf_hedge_leg else [])
    costs = build_causal_cost_inputs(dataset, all_assets, exec_cfg)
    opt = DailyPortfolioOptimizer(
        signals=signals,
        dataset=dataset,
        factor_betas=factor_betas,
        cfg=port_cfg,
        risk_scale=risk_scale,
        half_spread_bps=costs[0],
    )
    return _simulate_ledger(
        dates=opt.dates,
        assets=opt.all_assets,
        dataset=dataset,
        port_cfg=port_cfg,
        exec_cfg=exec_cfg,
        optimizer=opt,
        precomputed_costs=costs,
    )
