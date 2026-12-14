"""Unit tests for PIT IPO enforcement, portfolio neutrality, cost monotonicity, and PnL identity."""

from __future__ import annotations

import numpy as np

from qrqt.backtest import run_backtest
from qrqt.portfolio import construct_portfolio_weights
from qrqt.signals import generate_signal_suite
from tests.test_zero_lookahead import make_synthetic_dataset


def test_no_trading_before_ipo_or_warmup() -> None:
    """Late-IPO stock (ALAB starting at bar 120, warmup=40) must have 0 weight before bar 159."""
    ds, cfg = make_synthetic_dataset(n_days=300, seed=55)
    sig = generate_signal_suite(ds, cfg)
    port = construct_portfolio_weights(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio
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
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio
    )

    bt_small = run_backtest(port.target_weights, ds, cfg.portfolio, cfg.execution)

    # Exact return identity
    reconstructed_cost = (
        bt_small.spread_cost
        + bt_small.impact_cost
        + bt_small.commission_cost
        + bt_small.borrow_cost
    )
    np.testing.assert_allclose(bt_small.total_cost, reconstructed_cost, atol=1e-14)
    np.testing.assert_allclose(
        bt_small.net_returns,
        bt_small.gross_returns - bt_small.total_cost,
        atol=1e-14,
    )
    assert (bt_small.spread_cost >= 0.0).all()
    assert (bt_small.impact_cost >= 0.0).all()
    assert (bt_small.commission_cost >= 0.0).all()
    assert (bt_small.borrow_cost >= 0.0).all()

    # Scaling NAV from $10M to $100M must strictly increase market impact drag
    cfg_big = cfg.model_copy(deep=True)
    cfg_big.portfolio.nav_usd = 100_000_000.0
    bt_big = run_backtest(port.target_weights, ds, cfg_big.portfolio, cfg_big.execution)
    assert bt_big.impact_cost.sum() > bt_small.impact_cost.sum() * 2.5


def test_portfolio_constraints_and_neutrality() -> None:
    """Check single-name weight caps, leverage caps, and near-zero ex-ante SMH/QQQ beta."""
    ds, cfg = make_synthetic_dataset(n_days=300, seed=77)
    cfg.portfolio.rebalance_deadband = 0.0  # Check exact constraints without deadband drift
    sig = generate_signal_suite(ds, cfg)
    port = construct_portfolio_weights(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio
    )

    trad = ds.universe.tradable_tickers
    assert port.optics_weights[trad].abs().max().max() <= cfg.portfolio.max_single_name_weight + 1e-6
    assert port.gross_leverage.max() <= cfg.portfolio.max_gross_leverage + 1e-6

    # Optics leg should be nearly dollar-neutral on active days
    active_days = port.gross_leverage > 0.1
    assert port.optics_weights.loc[active_days].sum(axis=1).abs().mean() < 0.03
    # Ex-ante SMH and QQQ betas after hedging should be very small
    assert port.ex_ante_betas.loc[active_days, "SMH"].abs().mean() < 0.08
    assert port.ex_ante_betas.loc[active_days, "QQQ"].abs().mean() < 0.08


def test_earnings_blackout_flat_entering_event_day() -> None:
    """Under t -> t+1 execution lag, portfolio must hold 0 weight entering day E (BMO) and on day E (AMC)."""
    ds, cfg = make_synthetic_dataset(n_days=300, seed=42)
    cfg.signals.regime_overlay.enabled = True
    cfg.signals.regime_overlay.earnings_scale = 0.0
    cfg.portfolio.rebalance_every_n_days = 3

    sig = generate_signal_suite(ds, cfg)
    port = construct_portfolio_weights(
        sig.final_signal, ds, sig.factor_model.betas, cfg.portfolio
    )
    bt = run_backtest(port.target_weights, ds, cfg.portfolio, cfg.execution)

    for tkr in ("COHR", "LITE", "CRDO"):
        for ed in ds.earnings_dates[tkr]:
            pos = int(ds.adj_close.index.searchsorted(ed))
            if pos <= 1 or pos >= len(ds.adj_close.index) - 1:
                continue
            # Weight entering day E (held overnight E-1 -> E) must be strictly 0
            assert abs(bt.executed_weights.iloc[pos - 1][tkr]) < 1e-12
            # Weight held during day E (open -> close & E -> E+1) must be strictly 0
            assert abs(bt.executed_weights.iloc[pos][tkr]) < 1e-12

