# QRQT — AI Optics Supply-Chain Lead-Lag & Relative-Value Trading Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-17%20passed%20%28zero--lookahead%20verified%29-brightgreen.svg)](tests/)
[![Lint & Types](https://img.shields.io/badge/ruff%20%2B%20mypy-clean-teal.svg)](pyproject.toml)

An end-to-end, strictly point-in-time (PIT), market-neutral quantitative research, backtesting, and execution-simulation framework studying **information propagation and relative value across the AI optical interconnect supply chain** (`2018–2026`).

Rather than black-box return prediction, this repository emphasizes **trading-desk rigor**: explicit economic supply-chain structure, adaptive Kalman & rolling OLS hedging, true split-reconstructed PIT price filters, a closed-loop ADMM convex cost-aware QP optimizer, realistic microstructure/execution friction (Corwin-Schultz spread, Almgren-Chriss square-root market impact, bid/ask passive fills with adverse selection, exact compounded MTM + EOD weight drift, ACT/360 calendar-day borrow & prime financing), automated **bit-for-bit zero-lookahead perturbation tests**, and honest out-of-sample failure-mode attribution.

---

## Core Empirical Results (`2018-01-02` to `2026-12-24`, `$10M` NAV)

| Strategy Variant | Gross Sharpe | Net Sharpe | IS Net (`18–22`) | OOS Net (`23–26`) | Net Max DD | Ann. Turnover | Cost Drag (bps/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Blended (Primary, Aggr Next-Open)** | **+0.81** | **+0.39** | +0.04 | **+0.69** | -13.68% | 12.6x | 254 |
| **Blended (Passive Limit Sim)** | +0.67 | **+0.46** | **+0.09** | **+0.77** | **-13.06%** | 12.4x | **133** |
| **Economic Supply-Chain RV Only** | +0.73 | +0.36 | +0.01 | **+0.64** | -12.19% | 11.4x | 233 |
| Blended (Rolling OLS vs. Kalman) | +0.85 | +0.40 | +0.10 | +0.67 | -11.62% | 14.3x | 275 |
| Blended (No Earnings/VIX Filter) | +0.60 | +0.36 | -0.41 | +1.04 | -24.95% | 8.6x | 177 |
| Pure Statistical PCA Benchmark | +0.21 | -0.45 | -0.70 | -0.13 | -26.61% | 17.7x | 348 |
| Pure Daily Lead-Lag Only | +0.09 | -0.79 | -1.02 | -0.47 | -28.62% | 17.2x | 348 |

### Headline Findings & Diagnostics
1. **Pure Market-Neutrality Verified Ex-Post:** Realized `SMH` beta is **`+0.001`** (`t = +0.15`), `QQQ` beta is **`+0.002`** (`t = +0.17`), combined factor **`R² = 0.02%`**. Pure residual alpha accounts for **`+4.88%/yr`** (`t = +2.35`) of the `+4.95%/yr` gross return.
2. **Naive Daily & `15m` Lead-Lag Is Arbitraged Away:** Within-session `15m` anchor-to-optics correlations (`NVDA`/`AVGO`/`SMH` → 10 optical names) peak contemporaneously at **`lag = 0` (`r = 0.65 – 0.81`)** and turn mildly negative at `lag = +1` (`-0.002` to `-0.065`). Standalone daily lead-lag yields `-0.79` Net Sharpe (`-0.47` OOS).
3. **Economic Supply-Chain Structure Crushes Pure Statistical PCA:** Standalone Economic Tier RV (`+0.73` Gross / `+0.36` Net Full / **`+0.64` Net OOS**) outperforms rolling PCA (`+0.21` Gross / `-0.45` Net Full / `-0.13` Net OOS) by **`+0.77` OOS Net Sharpe** (`+0.81` Full), `14.4%` shallower Max DD, and `115 bps/yr` lower cost drag.
4. **Execution Quality & Adverse-Selection Filtering:**
   - Enforcing a strict BMO/AMC **own-earnings blackout** (verified `0.0000` weight entering day `E`) + portfolio-level VIX throttle raises Gross Sharpe by **`+0.21`** (`+0.60` → `+0.81`) and **nearly halves Net Max DD (`-24.95%` → `-13.68%`)**, rescuing IS (`+0.04` vs `-0.41`) though lowering OOS Net Sharpe (`+0.69` vs `+1.04`).
   - Realistic **passive bid/ask execution** sacrifices `-83 bps/yr` gross return to adverse selection (`+0.67` vs `+0.81` Gross Sharpe; `95.4%` avg fill rate) yet nearly halves cost drag (`133` vs `254 bps/yr`), lifting **Net Sharpe to `+0.46` Full (`+0.77` OOS)**.
   - Alpha is strongest in **AI Optics Boom `2023–2024` (`+1.32` Gross / `+0.97` Net)**, **Hyperscaler/Anchor Earnings Windows (`+1.42` Gross / `+0.88` Net)**, and **core optical tiers (`dsp_serdes +2.38%/yr` Net, `transceivers_lasers +1.81%/yr` Net)**, while High-VIX (`-0.40` Net), `2022` semi bear market (`-0.31` Net), and `networking_fiber` (`GLW -1.58%/yr`) drove drawdowns.

![Economic RV vs PCA Comparison](reports/figures/03_cointegration_and_rv_spreads.png)
![Gross vs Net Backtest Comparison](reports/figures/04_backtest_gross_vs_net_and_execution.png)
![PnL Attribution and Regimes](reports/figures/05_pnl_attribution_and_regimes.png)

---

## Architecture

```text
configs/
├── universe.yaml               # PIT supply-chain tiers, IPO dates, borrow & spread floors
└── experiment_default.yaml     # Reproducible signal, portfolio & execution parameters

src/qrqt/
├── config.py                   # Pydantic-validated schemas
├── cli.py                      # Reproducible CLI entrypoints (qrqt-fetch, qrqt-pipeline)
├── data/
│   ├── providers.py            # MarketDataProvider ABC + YFinance (split-reconstructed raw_close), Parquet, Polygon & Databento
│   ├── universe.py             # Strict PIT eligibility (IPO + 63d warmup + $10M ADV + $3 true tape price)
│   └── dataset.py              # Aligned panels, overnight/intraday decomposition, earnings masks
├── signals/
│   ├── factor_model.py         # Strictly causal Kalman Filter & Rolling OLS + pairwise Kalman spreads
│   ├── lead_lag.py             # Cross-tier anchor shocks, 15m cross-corr, local projections, event study
│   ├── relative_value.py       # Tier-neutral RV, undamped causal OU half-life gate, Avellaneda-Lee PCA benchmark
│   ├── regime_overlay.py       # Portfolio-level VIX stress throttle, BMO/AMC own-earnings blackout, IV-move hook
│   └── blend.py                # Causal L1-normalized signal blending orchestrator
├── portfolio/
│   └── constructor.py          # Closed-loop ADMM convex cost-aware QP (1/λ TC scaling, [1, β_SMH, β_QQQ] neutrality, ETF hedge leg)
├── backtest/
│   ├── costs.py                # Corwin-Schultz spread, Almgren-Chriss sqrt(Q/ADV) impact, ACT/360 borrow & financing
│   └── engine.py               # Strict t->t+1 lag, closed-loop QP execution, exact compounded MTM + EOD weight drift, passive sim
├── analytics/
│   ├── metrics.py              # Sharpe/Sortino/Calmar, OLS factor & cost waterfall, regime/catalyst splits
│   └── plotting.py             # 6 publication-grade figures
└── research/
    └── pipeline.py             # End-to-end ablations, capacity sweep, parameter stability grid

tests/
├── test_zero_lookahead.py      # Perturbation tests asserting bit-for-bit equality (atol=0) for all t <= t_cut
└── test_backtest_and_portfolio.py # PIT IPO, BMO/AMC flatness, VIX scaling, QP churn/vol, exact MTM drift, ACT/360 borrow, splits/divs

reports/
├── research_memo.md            # Trading-desk-style research memo with full empirical diagnostics
├── figures/                    # 6 high-DPI charts
└── tables/                     # Machine-readable CSV/JSON outputs
```

---

## Quickstart & Reproduction

```bash
# 1. Create virtual environment and install package + dev tools
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Fetch and cache daily bars (2018-present, with stock splits), 15m intraday bars (60d), and earnings calendars
.venv/bin/qrqt-fetch

# 3. Run the complete research, backtest ablations, capacity sweep, sensitivity grid & charts
.venv/bin/qrqt-pipeline

# 4. Run zero-lookahead perturbation tests, BMO/AMC blackout & PnL identity checks, linter, and type checker
.venv/bin/pytest -v
.venv/bin/ruff check src tests
.venv/bin/mypy src/qrqt --ignore-missing-imports
```

---

## Reports & Documentation

- **[Trading-Desk Research Memo](reports/research_memo.md):** Full quantitative analysis, tables, charts, and out-of-sample failure-mode autopsy.
- **[Research Walkthrough Notebook](notebooks/01_ai_optics_research_walkthrough.ipynb):** Interactive reproduction of all 4 research phases.