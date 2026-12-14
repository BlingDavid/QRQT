"""Event-driven daily execution simulator with strict t -> t+1 lag and cost accounting.

Accounting timeline for each trading day t -> t+1:
  - At close of day t, target portfolio weights `w_target[t]` are finalized strictly
    from information available <= t.
  - A causal drawdown risk throttle based on realized equity through close of day t
    scales `w_target[t]`.
  - On trading day t+1, trades execute at the chosen fill benchmark:
      * `next_open`:  fill_px = adj_open[t+1]
      * `next_vwap`:  fill_px = (adj_open + adj_high + adj_low + adj_close) / 4
      * `next_close`: fill_px = adj_close[t+1]
  - Exact mark-to-market return decomposition on day t+1:
      r_pre  = (fill_px[t+1] / adj_close[t]) - 1   (earned by prior holdings w_held[t])
      r_post = (adj_close[t+1] / fill_px[t+1]) - 1 (earned by post-trade holdings w_held[t+1])
      gross_return[t+1] = sum_i( w_held[t, i] * r_pre[i] + w_held[t+1, i] * r_post[i] )
  - Exact cost identity:
      net_return = gross_return - spread_cost - impact_cost - commission_cost - borrow_cost
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrqt.backtest.costs import build_causal_cost_inputs
from qrqt.config import ExecutionConfig, PortfolioConfig
from qrqt.data.dataset import MarketDataset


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


def run_backtest(
    target_weights: pd.DataFrame,
    dataset: MarketDataset,
    port_cfg: PortfolioConfig,
    exec_cfg: ExecutionConfig,
) -> BacktestResult:
    """Simulate realistic execution of target weights with strict t -> t+1 lag."""
    dates = target_weights.index
    assets = list(target_weights.columns)
    n_dates = len(dates)
    n_assets = len(assets)

    adj_open = dataset.adj_open.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    adj_high = dataset.adj_high.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    adj_low = dataset.adj_low.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    adj_close = dataset.adj_close.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    w_tgt = target_weights.fillna(0.0).to_numpy(dtype=float)

    # Precompute strictly causal microstructure cost inputs (indexed by t; applied at t+1 using value at t)
    half_spread_df, daily_vol_df, adv_df, borrow_daily_s = build_causal_cost_inputs(
        dataset=dataset,
        assets=assets,
        cfg=exec_cfg,
    )
    half_spread_bps = half_spread_df.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    daily_vol = daily_vol_df.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    trailing_adv = adv_df.reindex(index=dates, columns=assets).to_numpy(dtype=float)
    borrow_daily = borrow_daily_s.reindex(assets).fillna(0.0035 / 252.0).to_numpy(dtype=float)

    # Choose fill price matrix for day t+1
    if exec_cfg.fill_price_mode == "next_open":
        fill_px = adj_open
    elif exec_cfg.fill_price_mode == "next_vwap":
        fill_px = 0.25 * (adj_open + adj_high + adj_low + adj_close)
    elif exec_cfg.fill_price_mode == "next_close":
        fill_px = adj_close
    else:
        raise ValueError(f"Unsupported fill_price_mode: {exec_cfg.fill_price_mode}")

    # Output buffers
    exec_w = np.zeros((n_dates, n_assets), dtype=float)
    trades = np.zeros((n_dates, n_assets), dtype=float)
    gross_ret = np.zeros(n_dates, dtype=float)
    net_ret = np.zeros(n_dates, dtype=float)
    spread_c = np.zeros(n_dates, dtype=float)
    impact_c = np.zeros(n_dates, dtype=float)
    comm_c = np.zeros(n_dates, dtype=float)
    borrow_c = np.zeros(n_dates, dtype=float)
    turnover = np.zeros(n_dates, dtype=float)
    dd_throttle = np.ones(n_dates, dtype=float)
    fill_rate = np.ones(n_dates, dtype=float)
    asset_gross = np.zeros((n_dates, n_assets), dtype=float)
    asset_net = np.zeros((n_dates, n_assets), dtype=float)

    w_held = np.zeros(n_assets, dtype=float)
    equity_curr = 1.0
    peak_equity = 1.0

    for t in range(1, n_dates):
        # 1. Causal drawdown throttle computed from realized equity strictly through close of t-1
        dd = max(0.0, 1.0 - equity_curr / max(peak_equity, 1e-12))
        if dd <= port_cfg.drawdown_throttle_start:
            throttle = 1.0
        elif dd >= port_cfg.drawdown_throttle_max:
            throttle = 0.25
        else:
            frac = (dd - port_cfg.drawdown_throttle_start) / max(
                port_cfg.drawdown_throttle_max - port_cfg.drawdown_throttle_start, 1e-6
            )
            throttle = 1.0 - 0.75 * frac
        dd_throttle[t] = throttle

        # Target weight decided at close of t-1 (strictly causal)
        w_des = w_tgt[t - 1] * throttle

        # Check valid prices for day t and t-1
        c_prev = adj_close[t - 1]
        f_curr = fill_px[t]
        c_curr = adj_close[t]
        o_curr = adj_open[t]
        h_curr = adj_high[t]
        l_curr = adj_low[t]

        valid_bar = (
            np.isfinite(c_prev)
            & (c_prev > 0.0)
            & np.isfinite(f_curr)
            & (f_curr > 0.0)
            & np.isfinite(c_curr)
            & (c_curr > 0.0)
        )

        # Cannot trade an asset without a valid bar on day t
        dw_des = np.where(valid_bar, w_des - w_held, 0.0)

        # 2. Execution mode: aggressive vs passive limit-order simulation
        eff_impact_mult: float | np.ndarray
        adv_sel_bps: float | np.ndarray
        eff_fill_px = f_curr.copy()
        if exec_cfg.execution_mode == "aggressive":
            dw = dw_des
            eff_spread_bps = half_spread_bps[t - 1]
            eff_impact_mult = 1.0
            adv_sel_bps = 0.0
        else:
            # Realistic passive limit order resting at the opening bid/ask:
            # Buy limit rests at open * (1 - half_spread); fills iff low < buy_limit
            # (price must trade strictly through the bid to clear queue priority).
            # Sell limit rests at open * (1 + half_spread); fills iff high > sell_limit.
            # Booked at the exact limit price (saving the crossing half-spread, NOT deep
            # dip-buying), while incurring explicit queue adverse selection + half impact.
            hs_dec = half_spread_bps[t - 1] / 10_000.0
            buy_limit_px = o_curr * (1.0 - hs_dec)
            sell_limit_px = o_curr * (1.0 + hs_dec)
            buy_touch = valid_bar & np.isfinite(l_curr) & np.isfinite(o_curr) & (
                l_curr < buy_limit_px
            )
            sell_touch = valid_bar & np.isfinite(h_curr) & np.isfinite(o_curr) & (
                h_curr > sell_limit_px
            )
            is_buy = dw_des > 0.0
            is_sell = dw_des < 0.0
            passive_filled = (is_buy & buy_touch) | (is_sell & sell_touch)
            is_exit = (np.abs(w_des) < 1e-10) & (np.abs(w_held) > 1e-10) & valid_bar
            dw = np.where(passive_filled | is_exit, dw_des, 0.0)
            eff_fill_px = np.where(
                is_buy & buy_touch,
                buy_limit_px,
                np.where(is_sell & sell_touch, sell_limit_px, f_curr),
            )

            # Passive fills already rest at bid/ask (0 crossing spread); forced exits pay full spread
            eff_spread_bps = np.where(
                is_exit & (~passive_filled),
                half_spread_bps[t - 1],
                0.0,
            )
            eff_impact_mult = np.where(is_exit & (~passive_filled), 1.0, 0.50)
            adv_sel_bps = np.where(
                is_exit & (~passive_filled), 0.0, exec_cfg.passive_adverse_selection_bps
            )

        des_notional = float(np.abs(dw_des).sum())
        act_notional = float(np.abs(dw).sum())
        fill_rate[t] = act_notional / des_notional if des_notional > 1e-10 else 1.0

        w_new = w_held + dw

        # 3. Exact pre-fill and post-fill mark-to-market returns
        r_pre = np.where(valid_bar, (eff_fill_px / c_prev) - 1.0, 0.0)
        r_post = np.where(valid_bar, (c_curr / eff_fill_px) - 1.0, 0.0)
        g_asset = w_held * r_pre + w_new * r_post

        # 4. Transaction & borrow costs (using strictly causal t-1 liquidity & vol)
        abs_dw = np.abs(dw)
        # Current trading capital scales order notional for realistic capacity/impact modeling
        nav_t = port_cfg.nav_usd * equity_curr
        order_usd = abs_dw * nav_t
        participation = np.clip(order_usd / np.maximum(trailing_adv[t - 1], 1e6), 0.0, 1.0)

        # Square-root impact law (bps)
        imp_bps = (
            exec_cfg.impact_coeff
            * daily_vol[t - 1]
            * np.sqrt(participation)
            * 10_000.0
            * eff_impact_mult
        )

        # Costs as portfolio return drag (decimal)
        sp_asset = abs_dw * (eff_spread_bps + adv_sel_bps) / 10_000.0
        imp_asset = abs_dw * imp_bps / 10_000.0
        cm_asset = abs_dw * exec_cfg.commission_bps / 10_000.0
        br_asset = np.maximum(-w_new, 0.0) * borrow_daily

        tot_c_asset = sp_asset + imp_asset + cm_asset + br_asset
        n_asset = g_asset - tot_c_asset

        # Record ledger
        exec_w[t] = w_new
        trades[t] = dw
        asset_gross[t] = g_asset
        asset_net[t] = n_asset

        gross_ret[t] = float(g_asset.sum())
        spread_c[t] = float(sp_asset.sum())
        impact_c[t] = float(imp_asset.sum())
        comm_c[t] = float(cm_asset.sum())
        borrow_c[t] = float(br_asset.sum())
        net_ret[t] = gross_ret[t] - spread_c[t] - impact_c[t] - comm_c[t] - borrow_c[t]
        turnover[t] = 0.5 * act_notional

        # Update state for next bar
        equity_curr = max(equity_curr * (1.0 + net_ret[t]), 1e-6)
        peak_equity = max(peak_equity, equity_curr)
        w_held = w_new

    gross_s = pd.Series(gross_ret, index=dates, name="gross_return")
    net_s = pd.Series(net_ret, index=dates, name="net_return")
    spread_s = pd.Series(spread_c, index=dates, name="spread_cost")
    impact_s = pd.Series(impact_c, index=dates, name="impact_cost")
    comm_s = pd.Series(comm_c, index=dates, name="commission_cost")
    borrow_s = pd.Series(borrow_c, index=dates, name="borrow_cost")
    total_c_s = (spread_s + impact_s + comm_s + borrow_s).rename("total_cost")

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
        total_cost=total_c_s,
        turnover=pd.Series(turnover, index=dates, name="turnover"),
        gross_leverage=w_exec_df.abs().sum(axis=1).rename("gross_leverage"),
        net_exposure=w_exec_df.sum(axis=1).rename("net_exposure"),
        drawdown_throttle=pd.Series(dd_throttle, index=dates, name="drawdown_throttle"),
        fill_rate=pd.Series(fill_rate, index=dates, name="fill_rate"),
        equity_gross=(1.0 + gross_s).cumprod().rename("equity_gross"),
        equity_net=(1.0 + net_s).cumprod().rename("equity_net"),
        asset_gross_pnl=pd.DataFrame(asset_gross, index=dates, columns=assets),
        asset_net_pnl=pd.DataFrame(asset_net, index=dates, columns=assets),
        config_execution=exec_cfg,
        config_portfolio=port_cfg,
    )
