# QRQT — AI Optics Supply-Chain Lead-Lag & Relative-Value Trading Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-13%20passed%20%28zero--lookahead%20verified%29-brightgreen.svg)](tests/)
[![Lint & Types](https://img.shields.io/badge/ruff%20%2B%20mypy-clean-teal.svg)](pyproject.toml)

An end-to-end, strictly point-in-time (PIT), market-neutral quantitative research, backtesting, and execution-simulation framework studying **information propagation and relative value across the AI optical interconnect supply chain** (`2018–2026`).

Rather than black-box return prediction, this repository emphasizes **trading-desk rigor**: explicit economic supply-chain structure, adaptive Kalman & rolling OLS hedging, true split-reconstructed PIT price filters, realistic microstructure/execution friction (Corwin-Schultz spread, Almgren-Chriss square-root market impact, realistic bid/ask passive fills with adverse selection, tiered short borrow), automated **bit-for-bit zero-lookahead perturbation tests**, and honest out-of-sample failure-mode attribution.

---

## Core Empirical Results (`2018-01-02` to `2026-12-14`, `$10M` NAV)

| Strategy Variant | Gross Sharpe | Net Sharpe | IS Net (`18–22`) | OOS Net (`23–26`) | Net Max DD | Ann. Turnover | Cost Drag (bps/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Blended (Primary, Aggr Next-Open)** | **+0.50** | **+0.01** | -0.16 | **+0.19** | -20.55% | 13.8x | 351 |
| **Blended (Passive Limit Sim)** | +0.39 | **+0.16** | **+0.02** | **+0.31** | **-18.08%** | 13.9x | **175** |
| **Economic Supply-Chain RV Only** | **+0.54** | **+0.10** | -0.21 | **+0.43** | -19.43% | 12.4x | 320 |
| Blended (Rolling OLS vs. Kalman) | +0.53 | +0.02 | +0.31 | -0.46 | -25.01% | 13.6x | 335 |
| Blended (No Earnings/VIX Filter) | +0.17 | -0.10 | -0.60 | +0.44 | -25.38% | 8.2x | 207 |
| Pure Statistical PCA Benchmark | +0.28 | -0.37 | -0.44 | -0.29 | -27.53% | 17.6x | 438 |
| Pure Daily Lead-Lag Only | +0.02 | -0.76 | -0.69 | -1.21 | -33.21% | 17.3x | 429 |

### Headline Findings & Diagnostics
1. **Pure Market-Neutrality Verified Ex-Post:** Realized `SMH` beta is **`+0.006`** (`t = 0.63`), `QQQ` beta is **`-0.014`** (`t = -1.04`), combined factor **`R² = 0.07%`**. Pure residual alpha accounts for **`+3.64%/yr`** (`t = 1.50`) of the `+3.54%/yr` gross return.
2. **Naive Daily & `15m` Lead-Lag Is Arbitraged Away:** Within-session `15m` anchor-to-optics correlations (`NVDA`/`AVGO`/`SMH` → `COHR`/`LITE`/`FN`/`CRDO`/`ALAB`) peak contemporaneously at **`lag = 0` (`r = 0.64 – 0.79`)** and turn mildly negative at `lag = +1` (`-0.01` to `-0.07`). Standalone daily lead-lag yields `-0.76` Net Sharpe (`-1.21` OOS).
3. **Economic Supply-Chain Structure Crushes Pure Statistical PCA:** Standalone Economic Tier RV (`+0.54` Gross / `+0.10` Net Full / **`+0.43` Net OOS**) outperforms rolling PCA (`+0.28` Gross / `-0.37` Net Full / `-0.29` Net OOS) by **`+0.72` OOS Net Sharpe**, `8.1%` shallower Max DD, and `118 bps/yr` lower cost drag.
4. **Execution Quality & Adverse-Selection Filtering:**
   - Enforcing a strict BMO/AMC **own-earnings blackout** (verified `0.0000` weight entering day `E`) + VIX throttle raises Gross Sharpe by **`+0.33`** (`+0.17` → `+0.50`) and cuts Max DD by `4.8%`.
   - Realistic **passive bid/ask execution** sacrifices `-0.61%/yr` gross return to adverse selection (`+0.39` vs `+0.50` Gross Sharpe) yet halves cost drag (`175` vs `351 bps/yr`), lifting **Net Sharpe to `+0.16` Full (`+0.31` OOS)**.
   - Alpha is strongest in **AI Optics Boom `2023–2024` (`+0.96` Gross / `+0.53` Net)**, **Hyperscaler/Anchor Earnings Windows (`+0.93` Gross / `+0.37` Net)**, and **core optical tiers (`transceivers_lasers +0.97%/yr` Net, `dsp_serdes +0.80%/yr` Net)**, while `2022` semi bear market (`-0.71` Net) and `networking_fiber` (`GLW -1.13%/yr`) drove drawdowns.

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
│   ├── regime_overlay.py       # VIX stress throttle, BMO/AMC own-earnings blackout, optional IV-move hook
│   └── blend.py                # Causal L1-normalized signal blending orchestrator
├── portfolio/
│   └── constructor.py          # Nullspace [1, β_SMH, β_QQQ] projection, ETF hedge leg, shrunk-cov vol target
├── backtest/
│   ├── costs.py                # Corwin-Schultz spread, Almgren-Chriss sqrt(Q/ADV) impact, tiered borrow
│   └── engine.py               # Strict t->t+1 lag, exact pre/post-fill MTM, aggressive vs bid/ask passive sim
├── analytics/
│   ├── metrics.py              # Sharpe/Sortino/Calmar, OLS factor & cost waterfall, regime/catalyst splits
│   └── plotting.py             # 6 publication-grade figures
└── research/
    └── pipeline.py             # End-to-end ablations, capacity sweep, parameter stability grid

tests/
├── test_zero_lookahead.py      # Perturbation tests asserting bit-for-bit equality (atol=0) for all t <= t_cut
└── test_backtest_and_portfolio.py # PIT IPO enforcement, BMO/AMC blackout flatness, exact PnL identity, impact scaling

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