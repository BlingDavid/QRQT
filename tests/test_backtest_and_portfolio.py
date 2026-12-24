"""Unit tests for PIT IPO enforcement, portfolio neutrality, cost monotonicity, and PnL identity."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd

from qrqt.backtest import (
    estimate_corwin_schultz_half_spread_bps,
    run_backtest,
    run_closed_loop_backtest,
)
from qrqt.config import AssetSpec, ExecutionConfig, PortfolioConfig, TierSpec, UniverseConfig
from qrqt.data import SupplyChainUniverse, YFinanceProvider, build_dataset_from_bars
from qrqt.portfolio import construct_portfolio_weights
from qrqt.signals import generate_signal_suite
from tests.test_zero_lookahead import make_synthetic_dataset


def test_no_trading_before_ipo_or_warmup() -> None:
    """Late-IPO stock (ALAB starting at bar 120, warmup=40) must have 0 weight before bar 159."""
    ds, cfg = make_synthetic_dataset(n_days=300, seed=55)
    sig = generate_signal_suite(ds, cfg)
    port = construct_portfolio_weights(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio, risk_scale=sig.overlay.vix_scale
    )
    bt = run_backtest(port.target_weights, ds, cfg.portfolio, cfg.execution)

    # ALAB starts at index 120; with min_warmup=40, first eligible bar is >= 159
    pre_eligible_dates = ds.adj_close.index[:159]
    assert not ds.pit_mask.loc[pre_eligible_dates, "ALAB"].any()
    assert (sig.final_signal.loc[pre_eligible_dates, "ALAB"].abs() == 0.0).all()
    assert (port.target_weights.loc[pre_eligible_dates, "ALAB"].abs() == 0.0).all()
    assert (bt.executed_weights.loc[pre_eligible_dates, "ALAB"].abs() == 0.0).all()
    # After warmup, ALAB should eventually become eligible
    assert ds.pit_mask.iloc[165:]["ALAB"].any()


def test_pnl_accounting_identity_and_cost_monotonicity() -> None:
    """Verify exact net = gross - all_costs identity and impact scaling with NAV."""
    ds, cfg = make_synthetic_dataset(n_days=280, seed=99)
    sig = generate_signal_suite(ds, cfg)
    port = construct_portfolio_weights(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio, risk_scale=sig.overlay.vix_scale
    )

    bt_small = run_backtest(port.target_weights, ds, cfg.portfolio, cfg.execution)

    # Exact return identity including ACT/360 financing cost
    reconstructed_cost = (
        bt_small.spread_cost
        + bt_small.impact_cost
        + bt_small.commission_cost
        + bt_small.borrow_cost
        + bt_small.financing_cost
    )
    np.testing.assert_allclose(bt_small.total_cost, reconstructed_cost, atol=1e-14)
    np.testing.assert_allclose(
        bt_small.net_returns,
        bt_small.gross_returns - bt_small.total_cost,
        atol=1e-14,
    )
    np.testing.assert_allclose(bt_small.asset_net_pnl.sum(axis=1), bt_small.net_returns, atol=1e-13)
    assert (bt_small.spread_cost >= 0.0).all()
    assert (bt_small.impact_cost >= 0.0).all()
    assert (bt_small.commission_cost >= 0.0).all()
    assert (bt_small.borrow_cost >= 0.0).all()
    assert (bt_small.financing_cost >= 0.0).all()

    # Scaling NAV from $10M to $100M must strictly increase market impact drag
    cfg_big = cfg.model_copy(deep=True)
    cfg_big.portfolio.nav_usd = 100_000_000.0
    bt_big = run_backtest(port.target_weights, ds, cfg_big.portfolio, cfg_big.execution)
    assert bt_big.impact_cost.sum() > bt_small.impact_cost.sum() * 2.5


def test_portfolio_constraints_and_neutrality() -> None:
    """Check single-name caps, leverage caps, and exact dollar & SMH/QQQ neutrality under convex QP."""
    ds, cfg = make_synthetic_dataset(n_days=300, seed=77)
    cfg.portfolio.rebalance_deadband = 0.0
    cfg.portfolio.tc_aversion = 0.0
    sig = generate_signal_suite(ds, cfg)
    port = construct_portfolio_weights(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio, risk_scale=sig.overlay.vix_scale
    )

    trad = ds.universe.tradable_tickers
    assert port.optics_weights[trad].abs().max().max() <= cfg.portfolio.max_single_name_weight + 1e-6
    assert port.gross_leverage.max() <= cfg.portfolio.max_gross_leverage + 1e-6

    active_days = port.gross_leverage > 0.1
    assert port.optics_weights.loc[active_days].sum(axis=1).abs().mean() < 1e-3
    assert port.ex_ante_betas.loc[active_days, "SMH"].abs().mean() < 1e-3
    assert port.ex_ante_betas.loc[active_days, "QQQ"].abs().mean() < 1e-3


def test_earnings_blackout_flat_entering_event_day() -> None:
    """Under t -> t+1 execution lag, portfolio must hold 0 weight entering day E (BMO) and on day E (AMC)."""
    ds, cfg = make_synthetic_dataset(n_days=300, seed=42)
    cfg.signals.regime_overlay.enabled = True
    cfg.signals.regime_overlay.earnings_scale = 0.0
    cfg.portfolio.rebalance_every_n_days = 3

    sig = generate_signal_suite(ds, cfg)
    bt = run_closed_loop_backtest(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio, cfg.execution, risk_scale=sig.overlay.vix_scale
    )

    for tkr in ("COHR", "LITE", "CRDO"):
        for ed in ds.earnings_dates[tkr]:
            pos = int(ds.adj_close.index.searchsorted(ed))
            if pos <= 1 or pos >= len(ds.adj_close.index) - 1:
                continue
            assert abs(bt.executed_weights.iloc[pos - 1][tkr]) < 1e-12
            assert abs(bt.executed_weights.iloc[pos][tkr]) < 1e-12


def test_vix_throttle_genuinely_scales_portfolio_risk() -> None:
    """High VIX must genuinely reduce ex-ante vol and gross leverage (never canceled by normalization)."""
    ds_low, cfg = make_synthetic_dataset(n_days=220, seed=19)
    ds_high, _ = make_synthetic_dataset(n_days=220, seed=19)
    ds_low.vix[:] = 14.0
    ds_high.vix[:] = 35.0
    cfg.portfolio.tc_aversion = 0.0

    sig_low = generate_signal_suite(ds_low, cfg)
    sig_high = generate_signal_suite(ds_high, cfg)
    assert np.allclose(sig_low.overlay.vix_scale, 1.0)
    assert np.allclose(sig_high.overlay.vix_scale, cfg.signals.regime_overlay.vix_high_scale)

    p_low = construct_portfolio_weights(
        sig_low.final_signal, ds_low, sig_low.factor_model.betas, cfg.portfolio, risk_scale=sig_low.overlay.vix_scale
    )
    p_high = construct_portfolio_weights(
        sig_high.final_signal, ds_high, sig_high.factor_model.betas, cfg.portfolio, risk_scale=sig_high.overlay.vix_scale
    )
    active = p_low.gross_leverage > 0.1
    ratio_vol = float(p_high.ex_ante_vol.loc[active].mean() / p_low.ex_ante_vol.loc[active].mean())
    ratio_gross = float(p_high.gross_leverage.loc[active].mean() / p_low.gross_leverage.loc[active].mean())
    assert 0.45 <= ratio_vol <= 0.55
    assert 0.45 <= ratio_gross <= 0.55


def test_exact_compounded_mtm_weight_drift_and_weekend_borrow() -> None:
    """Verify exact compounded gap+intraday MTM, real EOD weight drift, and 3-day weekend ACT/360 borrow."""
    # Thu -> Fri -> Mon -> Tue (Mon has 3 calendar days elapsed!)
    dates = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])
    # Day 2 (Mon): +10% overnight gap AND +10% intraday -> exact +21% close-to-close!
    bars = {
        "TEST": pd.DataFrame(
            {
                "open": [100.0, 100.0, 110.0, 121.0],
                "high": [101.0, 101.0, 122.0, 122.0],
                "low": [99.0, 99.0, 109.0, 120.0],
                "close": [100.0, 100.0, 121.0, 121.0],
                "adj_close": [100.0, 100.0, 121.0, 121.0],
                "volume": [1e6, 1e6, 1e6, 1e6],
            },
            index=dates,
        )
    }
    u_cfg = UniverseConfig(
        universe_name="mtm_audit",
        min_warmup_trading_days=1,
        min_trailing_adv_usd=1.0,
        min_nominal_price_usd=1.0,
        tiers={"t": TierSpec(description="t")},
        borrow_rates_annual={"gc": 0.036},  # 360 bps/yr -> exactly 1 bp per calendar day!
        spread_floor_bps={"large_cap": 0.0},
        assets=[AssetSpec(ticker="TEST", name="Test", tier="t", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01")],
    )
    ds = build_dataset_from_bars(SupplyChainUniverse(u_cfg), bars)
    exec_cfg = ExecutionConfig(
        use_corwin_schultz_spread=False, impact_coeff=0.0, commission_bps=0.0, financing_spread_bps=0.0
    )
    # Enter -0.50 short on Fri open, then hold passively (no trade on Mon via passive mode with untouchable limit)
    w_tgt = pd.DataFrame({"TEST": [-0.50, -0.50, -0.50, -0.50]}, index=dates)
    bt_aggr = run_backtest(w_tgt, ds, PortfolioConfig(drawdown_throttle_start=0.9, drawdown_throttle_max=0.99), exec_cfg)
    # On Fri (idx=1): -0.50 short accrues 1 cal day borrow = 0.00005 -> Fri EOD w_held = -0.50 / 0.99995.
    # On Mon (idx=2): +10% gap + +10% intraday; rebalances back to -0.50 at open -> exact gross = w_fri*0.10 - 0.50*0.10.
    w_fri = -0.50 / (1.0 - 0.50 * (0.036 / 360.0))
    assert np.isclose(bt_aggr.gross_returns.iloc[2], w_fri * 0.10 + (-0.50) * 0.10, atol=1e-12)
    # EOD weight drifted away from -0.50 due to +10% intraday move (no phantom free reset!)
    assert bt_aggr.executed_weights.iloc[2]["TEST"] < -0.55
    # ACT/360 weekend borrow: Monday (3 cal days) is 3x Friday (1 cal day) for equal -0.50 post-fill short
    assert np.isclose(bt_aggr.borrow_cost.iloc[2] / bt_aggr.borrow_cost.iloc[1], 3.0, atol=1e-12)
    # Pure no-trade hold on Mon (via high passive limit): verifies exact compounded -0.50 * (1.1*1.1 - 1) = -0.105
    u_zero = u_cfg.model_copy(deep=True, update={"borrow_rates_annual": {"gc": 0.0}})
    ds_zero = build_dataset_from_bars(SupplyChainUniverse(u_zero), bars)
    exec_pass = ExecutionConfig(
        execution_mode="passive", use_corwin_schultz_spread=False, impact_coeff=0.0,
        commission_bps=0.0, passive_adverse_selection_bps=0.0, financing_spread_bps=0.0,
    )
    # Day 1 enters -0.50 at open (h=101 > 100); Day 2 holds because target=-0.55 matches p_pre -> dw=0
    w_hold = pd.DataFrame({"TEST": [-0.50, -0.55, -0.55, -0.55]}, index=dates)
    bt_hold = run_backtest(w_hold, ds_zero, PortfolioConfig(drawdown_throttle_start=0.9, drawdown_throttle_max=0.99), exec_pass)
    assert np.isclose(bt_hold.trades.iloc[2]["TEST"], 0.0, atol=1e-12)
    assert np.isclose(bt_hold.gross_returns.iloc[2], -0.50 * (1.10 * 1.10 - 1.0), atol=1e-12)


def test_closed_loop_qp_turnover_penalty_reduces_churn() -> None:
    """Higher convex QP L1 transaction-cost aversion must reduce turnover without freezing default vol."""
    ds, cfg = make_synthetic_dataset(n_days=240, seed=31)
    sig = generate_signal_suite(ds, cfg)
    c_lo = cfg.portfolio.model_copy(deep=True, update={"tc_aversion": 0.0})
    c_hi = cfg.portfolio.model_copy(deep=True, update={"tc_aversion": 4.0})
    bt_def = run_closed_loop_backtest(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio, cfg.execution, risk_scale=sig.overlay.vix_scale
    )
    bt_lo = run_closed_loop_backtest(
        sig.final_signal, ds, sig.factor_model.betas, c_lo, cfg.execution, risk_scale=sig.overlay.vix_scale
    )
    bt_hi = run_closed_loop_backtest(
        sig.final_signal, ds, sig.factor_model.betas, c_hi, cfg.execution, risk_scale=sig.overlay.vix_scale
    )
    assert float(bt_def.gross_returns.std() * np.sqrt(252.0)) > 0.035
    assert bt_hi.turnover.sum() < bt_lo.turnover.sum() * 0.85


def test_splits_dividends_and_yfinance_multiindex() -> None:
    """Verify multi-split raw_close reconstruction, ex-div total returns, ADV, CS spread, and retry parsing."""
    dates = pd.bdate_range("2024-01-02", periods=60)
    splits = np.zeros(len(dates))
    splits[25], splits[35] = 10.0, 4.0  # 40x cumulative forward split
    close_sa = np.where(np.arange(len(dates)) < 45, 2.50, 2.00)  # $0.50 cash dividend on day 45
    adj_close = np.where(np.arange(len(dates)) < 45, close_sa * 0.80, close_sa)
    raw_df = pd.DataFrame(
        {
            ("Open", "TEST"): close_sa,
            ("High", "TEST"): close_sa * 1.01,
            ("Low", "TEST"): close_sa * 0.99,
            ("Close", "TEST"): close_sa,
            ("Adj Close", "TEST"): adj_close,
            ("Volume", "TEST"): np.full(len(dates), 40_000_000.0),
            ("Stock Splits", "TEST"): splits,
        },
        index=dates,
    )
    with patch("yfinance.download", return_value=raw_df):
        parsed = YFinanceProvider().fetch_daily_bars(["TEST"], "2024-01-02")

    df = parsed["TEST"]
    assert np.allclose(df["raw_close"].iloc[:25], 100.0)
    assert np.allclose(df["raw_close"].iloc[25:35], 10.0)
    assert np.allclose(df["raw_close"].iloc[35:45], 2.50)
    assert np.allclose(df["raw_close"].iloc[45:], 2.00)

    u_cfg = UniverseConfig(
        universe_name="audit",
        min_warmup_trading_days=5,
        min_trailing_adv_usd=10_000_000.0,
        min_nominal_price_usd=3.0,
        tiers={"t": TierSpec(description="t")},
        borrow_rates_annual={"gc": 0.0035},
        spread_floor_bps={"large_cap": 5.0},
        assets=[AssetSpec(ticker="TEST", name="Test", tier="t", role="tradable_optics", is_tradable=True, pit_start_date="2020-01-01")],
    )
    ds = build_dataset_from_bars(SupplyChainUniverse(u_cfg), parsed)
    assert np.allclose(ds.returns["TEST"].iloc[1:], 0.0, atol=1e-12)
    assert np.allclose(ds.overnight_returns["TEST"].iloc[1:], 0.0, atol=1e-12)
    assert np.allclose(ds.intraday_returns["TEST"], 0.0, atol=1e-12)
    assert np.allclose(ds.dollar_volume["TEST"].iloc[:45], 100_000_000.0)
    assert np.allclose(ds.dollar_volume["TEST"].iloc[45:], 80_000_000.0)
    assert ds.pit_mask["TEST"].iloc[20:35].all() and not ds.pit_mask["TEST"].iloc[35:].any()
    cs = estimate_corwin_schultz_half_spread_bps(ds.adj_high, ds.adj_low, window=5)["TEST"].dropna()
    assert np.allclose(cs, cs.iloc[0], atol=1e-12)
    bt = run_backtest(pd.DataFrame({"TEST": 1.0}, index=dates), ds, PortfolioConfig(), ExecutionConfig())
    assert np.allclose(bt.gross_returns.iloc[2:], 0.0, atol=1e-12)


