"""Automated strict point-in-time & zero-lookahead perturbation tests.

Verifies that mutating market prices, volumes, or VIX strictly after any cutoff
timestamp t NEVER changes any signal, factor beta, OU half-life, PCA residual,
target weight, cost parameter, or executed backtest ledger entry at timestamps <= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qrqt.backtest import build_causal_cost_inputs, run_closed_loop_backtest
from qrqt.config import (
    AssetSpec,
    ExperimentConfig,
    TierSpec,
    UniverseConfig,
)
from qrqt.data import MarketDataset, SupplyChainUniverse, build_dataset_from_bars
from qrqt.portfolio import construct_portfolio_weights
from qrqt.signals import (
    estimate_kalman_pair_spread,
    estimate_rolling_ols_betas,
    generate_signal_suite,
)


def make_synthetic_dataset(
    n_days: int = 360,
    seed: int = 123,
    mutate_after_idx: int | None = None,
) -> tuple[MarketDataset, ExperimentConfig]:
    """Create a deterministic multi-tier synthetic dataset with a mid-sample IPO."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    u_cfg = UniverseConfig(
        universe_name="synthetic_optics",
        min_warmup_trading_days=40,
        min_trailing_adv_usd=5_000_000.0,
        min_nominal_price_usd=3.0,
        tiers={
            "transceivers_lasers": TierSpec(description="Transceivers"),
            "dsp_serdes": TierSpec(description="DSPs"),
            "contract_mfg": TierSpec(description="Contract Mfg"),
            "networking_fiber": TierSpec(description="Networking"),
            "anchors_benchmarks": TierSpec(description="Anchors"),
        },
        borrow_rates_annual={"gc": 0.0035, "moderate": 0.010, "warm_htb": 0.030},
        spread_floor_bps={"mega_etf": 2.0, "large_cap": 5.0, "mid_optics": 8.0, "small_optics": 15.0},
        assets=[
            AssetSpec(ticker="COHR", name="Coherent", tier="transceivers_lasers", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="moderate", liquidity_tier="mid_optics"),
            AssetSpec(ticker="LITE", name="Lumentum", tier="transceivers_lasers", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="moderate", liquidity_tier="mid_optics"),
            AssetSpec(ticker="AAOI", name="AAOI", tier="transceivers_lasers", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="warm_htb", liquidity_tier="small_optics"),
            AssetSpec(ticker="CRDO", name="Credo", tier="dsp_serdes", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="moderate", liquidity_tier="mid_optics"),
            AssetSpec(ticker="ALAB", name="Astera", tier="dsp_serdes", role="tradable_optics", is_tradable=True, pit_start_date=dates[120].strftime("%Y-%m-%d"), borrow_tier="warm_htb", liquidity_tier="small_optics"),
            AssetSpec(ticker="MRVL", name="Marvell", tier="dsp_serdes", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="large_cap"),
            AssetSpec(ticker="AVGO", name="Broadcom", tier="dsp_serdes", role="tradable_optics", is_tradable=True, is_anchor=True, pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="mega_etf"),
            AssetSpec(ticker="FN", name="Fabrinet", tier="contract_mfg", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="moderate", liquidity_tier="mid_optics"),
            AssetSpec(ticker="ANET", name="Arista", tier="networking_fiber", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="large_cap"),
            AssetSpec(ticker="NVDA", name="NVIDIA", tier="anchors_benchmarks", role="anchor", is_anchor=True, pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="mega_etf"),
            AssetSpec(ticker="SMH", name="SMH", tier="anchors_benchmarks", role="benchmark_hedge", is_anchor=True, pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="mega_etf"),
            AssetSpec(ticker="QQQ", name="QQQ", tier="anchors_benchmarks", role="benchmark_hedge", pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="mega_etf"),
            AssetSpec(ticker="^VIX", name="VIX", tier="anchors_benchmarks", role="regime_indicator", pit_start_date="2020-01-01", borrow_tier="gc", liquidity_tier="mega_etf"),
        ],
    )

    # Common market + semi factors
    f_qqq = rng.normal(0.0004, 0.012, size=n_days)
    f_smh = 0.85 * f_qqq + rng.normal(0.0003, 0.014, size=n_days)

    bars: dict[str, pd.DataFrame] = {}
    for asset in u_cfg.assets:
        tkr = asset.ticker
        if tkr == "^VIX":
            vix = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.7, size=n_days)), 11.0, 45.0)
            df = pd.DataFrame(
                {"open": vix, "high": vix * 1.03, "low": vix * 0.97, "close": vix, "adj_close": vix, "volume": 0.0},
                index=dates,
            )
            bars[tkr] = df
            continue

        if tkr == "QQQ":
            ret = f_qqq
        elif tkr == "SMH":
            ret = f_smh
        elif tkr == "NVDA":
            ret = 1.25 * f_smh + rng.normal(0.0005, 0.018, size=n_days)
        else:
            # Mean-reverting idiosyncratic component + semi beta
            eps = np.zeros(n_days)
            for i in range(1, n_days):
                eps[i] = 0.85 * eps[i - 1] + rng.normal(0.0, 0.022)
            idio = np.diff(eps, prepend=0.0)
            beta_s = rng.uniform(0.7, 1.4)
            ret = beta_s * f_smh + 0.2 * f_qqq + idio

        close = 50.0 * np.exp(np.cumsum(ret))
        open_px = close * np.exp(rng.normal(0.0, 0.004, size=n_days))
        high = np.maximum(open_px, close) * np.exp(np.abs(rng.normal(0.0, 0.009, size=n_days)))
        low = np.minimum(open_px, close) * np.exp(-np.abs(rng.normal(0.0, 0.009, size=n_days)))
        vol = rng.uniform(500_000, 5_000_000, size=n_days)

        df = pd.DataFrame(
            {"open": open_px, "high": high, "low": low, "close": close, "adj_close": close, "volume": vol},
            index=dates,
        )
        # Simulate mid-sample IPO for ALAB
        if tkr == "ALAB":
            df = df.iloc[120:].copy()
        bars[tkr] = df

    # Apply extreme future perturbations strictly AFTER mutate_after_idx
    if mutate_after_idx is not None:
        rng_mut = np.random.default_rng(9999)
        cutoff_dt = dates[mutate_after_idx]
        for _tkr, df in bars.items():
            future_mask = df.index > cutoff_dt
            n_fut = int(future_mask.sum())
            if n_fut == 0:
                continue
            mult = rng_mut.uniform(0.25, 3.8, size=n_fut)
            for col in ("open", "high", "low", "close", "adj_close"):
                df.loc[future_mask, col] = df.loc[future_mask, col].to_numpy() * mult
            df.loc[future_mask, "high"] = np.maximum(
                df.loc[future_mask, "high"],
                np.maximum(df.loc[future_mask, "open"], df.loc[future_mask, "close"]),
            )
            df.loc[future_mask, "low"] = np.minimum(
                df.loc[future_mask, "low"],
                np.minimum(df.loc[future_mask, "open"], df.loc[future_mask, "close"]),
            )
            df.loc[future_mask, "volume"] = df.loc[future_mask, "volume"].to_numpy() * rng_mut.uniform(
                0.1, 10.0, size=n_fut
            )

    earnings = {
        "COHR": [dates[i] for i in (90, 180, 270) if i < n_days],
        "LITE": [dates[i] for i in (95, 185, 275) if i < n_days],
        "CRDO": [dates[i] for i in (100, 190, 279) if i < n_days],
    }
    universe = SupplyChainUniverse(u_cfg)
    ds = build_dataset_from_bars(universe=universe, daily_bars=bars, earnings_dates=earnings)
    exp_cfg = ExperimentConfig()
    return ds, exp_cfg


@pytest.mark.parametrize("cutoff_idx", [180, 260])
@pytest.mark.parametrize("factor_method", ["kalman", "ols"])
@pytest.mark.parametrize("exec_mode", ["aggressive", "passive"])
def test_full_pipeline_zero_lookahead(
    cutoff_idx: int,
    factor_method: str,
    exec_mode: str,
) -> None:
    """Mutating any market data after t_cut must leave ALL outputs at <= t_cut bit-identical."""
    ds_base, cfg = make_synthetic_dataset(n_days=340, seed=42, mutate_after_idx=None)
    ds_mut, _ = make_synthetic_dataset(n_days=340, seed=42, mutate_after_idx=cutoff_idx)

    cfg.signals.factor_model.method = factor_method  # type: ignore[assignment]
    cfg.execution.execution_mode = exec_mode  # type: ignore[assignment]

    cutoff_dt = ds_base.adj_close.index[cutoff_idx]

    # 1. PIT eligibility mask
    pd.testing.assert_frame_equal(
        ds_base.pit_mask.loc[:cutoff_dt],
        ds_mut.pit_mask.loc[:cutoff_dt],
    )

    # 2. Full signal suite (factor betas, residuals, RV spread, OU HL, lead-lag, PCA, overlay)
    sig_base = generate_signal_suite(ds_base, cfg)
    sig_mut = generate_signal_suite(ds_mut, cfg)

    for fname in sig_base.factor_model.betas:
        np.testing.assert_allclose(
            sig_base.factor_model.betas[fname].loc[:cutoff_dt].to_numpy(),
            sig_mut.factor_model.betas[fname].loc[:cutoff_dt].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

    for frame_name, df_b, df_m in [
        ("factor_residuals", sig_base.factor_model.residuals, sig_mut.factor_model.residuals),
        ("rv_spread", sig_base.rv_output.spread, sig_mut.rv_output.spread),
        ("rv_zscore", sig_base.rv_output.zscore, sig_mut.rv_output.zscore),
        ("rv_ou_halflife", sig_base.rv_output.ou_halflife, sig_mut.rv_output.ou_halflife),
        ("rv_signal", sig_base.rv_output.signal, sig_mut.rv_output.signal),
        ("lead_lag_signal", sig_base.lead_lag_signal, sig_mut.lead_lag_signal),
        ("pca_signal", sig_base.pca_signal, sig_mut.pca_signal),
        ("final_signal", sig_base.final_signal, sig_mut.final_signal),
    ]:
        np.testing.assert_allclose(
            df_b.loc[:cutoff_dt].to_numpy(),
            df_m.loc[:cutoff_dt].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"Lookahead detected in {frame_name}!",
        )

    # 3. Pairwise Kalman spread
    kp_b = estimate_kalman_pair_spread(
        np.log(ds_base.adj_close["COHR"]), np.log(ds_base.adj_close["LITE"])
    )
    kp_m = estimate_kalman_pair_spread(
        np.log(ds_mut.adj_close["COHR"]), np.log(ds_mut.adj_close["LITE"])
    )
    np.testing.assert_allclose(
        kp_b.loc[:cutoff_dt].to_numpy(),
        kp_m.loc[:cutoff_dt].to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
        err_msg="Lookahead detected in pairwise Kalman spread!",
    )

    # 4. Portfolio construction weights (with VIX risk scale)
    port_b = construct_portfolio_weights(
        sig_base.final_signal, ds_base, sig_base.factor_model.betas, cfg.portfolio, risk_scale=sig_base.overlay.vix_scale
    )
    port_m = construct_portfolio_weights(
        sig_mut.final_signal, ds_mut, sig_mut.factor_model.betas, cfg.portfolio, risk_scale=sig_mut.overlay.vix_scale
    )
    np.testing.assert_allclose(
        port_b.target_weights.loc[:cutoff_dt].to_numpy(),
        port_m.target_weights.loc[:cutoff_dt].to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
        err_msg="Lookahead detected in target_weights!",
    )

    # 5. Microstructure cost inputs
    assets = list(port_b.target_weights.columns)
    hs_b, dv_b, adv_b, _ = build_causal_cost_inputs(ds_base, assets, cfg.execution)
    hs_m, dv_m, adv_m, _ = build_causal_cost_inputs(ds_mut, assets, cfg.execution)
    for name, a, b in [("half_spread", hs_b, hs_m), ("daily_vol", dv_b, dv_m), ("adv", adv_b, adv_m)]:
        np.testing.assert_allclose(
            a.loc[:cutoff_dt].to_numpy(),
            b.loc[:cutoff_dt].to_numpy(),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"Lookahead detected in cost input {name}!",
        )

    # 6. Full closed-loop backtest ledger (live QP + drifted weights, gross/net returns, costs)
    bt_b = run_closed_loop_backtest(
        sig_base.final_signal, ds_base, sig_base.factor_model.betas, cfg.portfolio, cfg.execution, risk_scale=sig_base.overlay.vix_scale
    )
    bt_m = run_closed_loop_backtest(
        sig_mut.final_signal, ds_mut, sig_mut.factor_model.betas, cfg.portfolio, cfg.execution, risk_scale=sig_mut.overlay.vix_scale
    )
    for field_name in ("executed_weights", "gross_returns", "net_returns", "total_cost"):
        val_b = getattr(bt_b, field_name).loc[:cutoff_dt].to_numpy()
        val_m = getattr(bt_m, field_name).loc[:cutoff_dt].to_numpy()
        np.testing.assert_allclose(
            val_b,
            val_m,
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"Lookahead detected in closed-loop BacktestResult.{field_name}!",
        )


def test_rolling_ols_zero_lookahead() -> None:
    """Confirm rolling OLS predictive residuals never peek at future bars."""
    ds_base, _ = make_synthetic_dataset(n_days=220, seed=7, mutate_after_idx=None)
    ds_mut, _ = make_synthetic_dataset(n_days=220, seed=7, mutate_after_idx=150)
    cutoff_dt = ds_base.adj_close.index[150]

    trad = ds_base.universe.tradable_tickers
    r_b = estimate_rolling_ols_betas(ds_base.returns[trad], ds_base.returns[["SMH", "QQQ"]])
    r_m = estimate_rolling_ols_betas(ds_mut.returns[trad], ds_mut.returns[["SMH", "QQQ"]])

    np.testing.assert_allclose(
        r_b.residuals.loc[:cutoff_dt].to_numpy(),
        r_m.residuals.loc[:cutoff_dt].to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
