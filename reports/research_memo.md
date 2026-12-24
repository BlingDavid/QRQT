# Research Memo: AI Optical Interconnect Supply-Chain Lead-Lag & Relative-Value Engine

**Date:** December 24, 2026  
**Sample:** `2018-01-02` to `2026-12-24` (`2,258` daily trading bars; `60d` of `15m` intraday bars; `17` historical earnings calendars)  
**Walk-Forward Split:** In-Sample (`2018-01-02` – `2022-12-31`, `1,196` active days) vs. Out-of-Sample (`2023-01-03` – `2026-12-24`, `999` active days — AI Optics CapEx Supercycle)  
**Base Book Assumptions:** `$10M` NAV, `10%` target vol, closed-loop ADMM convex cost-aware QP optimizer (`tc_aversion = 1.5`, L1 spread penalty scaled by `1/λ = eff_target_vol`), dollar-neutral & `SMH`/`QQQ` beta-neutral, exact compounded MTM + EOD weight drift, ACT/360 calendar-day borrow & prime financing, strict `t -> t+1` execution lag  

---

## 1. Executive Summary

We design, audit, and evaluate a strictly point-in-time (PIT), market-neutral quantitative research and execution framework across the **AI optical interconnect supply chain**—spanning lasers/transceivers (`COHR`, `LITE`, `AAOI`), optical DSPs/SerDes (`CRDO`, `ALAB`, `MRVL`, `AVGO`), optical contract manufacturing (`FN`), and AI networking/fiber (`ANET`, `GLW`, `CIEN`), benchmarked against liquid semiconductor anchors (`NVDA`, `TSM`, `SMH`, `QQQ`) and hyperscaler CapEx catalysts (`MSFT`, `META`, `GOOGL`, `AMZN`).

### Key Empirical Findings

1. **Hypothesis 1 (Cross-Tier Lead-Lag) — Falsified at Daily & 15-Minute Horizons:**  
   Within-session `15m` cross-correlations between liquid anchors (`NVDA`, `AVGO`, `SMH`) and optical names (`COHR`, `LITE`, `AAOI`, `FN`, `CRDO`, `ALAB`, `MRVL`, `ANET`, `GLW`, `CIEN`) peak **contemporaneously at `lag = 0` (`r = 0.65 – 0.81`; pure-plays `0.65 – 0.78`)** and turn **mildly negative at `lag = +1` bar (`-0.002` to `-0.065`)**. With optical pure-play liquidity expanding 10x–50x during the AI cycle (recent 63d ADV `$324M – $3.19B`), electronic market makers reprice optical pure-plays on **sub-minute timescales**. A standalone daily lead-lag strategy yields **`+0.09` Gross Sharpe / `-0.79` Net Sharpe** (`-1.02` IS / `-0.47` OOS).
2. **Hypothesis 2 (Economic Supply-Chain Relative Value vs. Pure PCA) — Clear Structural Edge Out-of-Sample:**  
   - Under the closed-loop convex cost-aware QP optimizer, our primary blended strategy (85% Economic Tier RV / 15% Lead-Lag + Earnings/VIX Overlay) achieves **near-zero realized factor beta** (`β_SMH = +0.001`, `t = +0.15`; `β_QQQ = +0.002`, `t = +0.17`; combined **`R² = 0.02%`**) and **`+4.88%/yr` pure residual alpha (`t = +2.35`)**.
   - Under **aggressive spread-crossing at `t+1` open**, full-sample Net Sharpe is **`+0.39`** (Gross **`+0.81`**, IS **`+0.04`**, **OOS `+0.69`**, **AI Optics Boom `2023–2024`: `+1.32` Gross / `+0.97` Net Sharpe**), Net CAGR **`+2.26%`**, Net Max DD **`-13.68%`** (`-9.11%` OOS), with **`254 bps/yr`** total cost drag (`173 bps` spread + `47 bps` square-root impact + `13 bps` commission + `19 bps` ACT/360 short borrow + `2 bps` ACT/360 financing).
   - Under **realistic passive bid/ask limit execution** (resting at `open ± half_spread`, filling only on strict trade-through with explicit queue adverse selection; `95.4%` avg fill rate), passive gross Sharpe is honestly lower than aggressive (`+0.67` vs `+0.81`, `-83 bps/yr` adverse selection), yet cutting total cost drag nearly in half (**`133` vs `254 bps/yr`**) lifts **Net Sharpe to `+0.46` Full (`+0.09` IS, `+0.77` OOS; Net CAGR `+2.65%`; Net Max DD `-13.06%`; breakeven extra cost `+11.2 bps`)**.
   - **Economic Supply-Chain RV decisively outperforms Pure Statistical PCA:** Standalone Economic Tier RV delivers **`+0.73` Gross / `+0.36` Net Sharpe Full (`+0.64` Net OOS)** and `-12.19%` Max DD (`11.4x` turnover, `233 bps/yr` drag), outperforming the rolling Avellaneda-Lee PCA benchmark (`+0.21` Gross / `-0.45` Net Full / `-0.13` Net OOS, `-26.61%` Max DD, `17.7x` turnover, `348 bps/yr` drag) by **`+0.77` OOS Net Sharpe** (`+0.81` Full) and `115 bps/yr` lower cost drag.
   - **Adaptive Kalman vs. Rolling OLS (Parity Under Cost-Aware QP):** Once the closed-loop QP L1 turnover penalty stabilizes weights, Kalman (`+0.81` Gross / `+0.39` Net Full / `+0.69` OOS, `12.6x` turnover, `254 bps/yr` drag) and 63-day Rolling OLS (`+0.85` Gross / `+0.40` Net Full / `+0.67` OOS, `14.3x` turnover, `275 bps/yr` drag) perform comparably overall: OLS posts slightly lower Max DD (`-11.62%` vs `-13.68%`) and stronger IS (`+0.10` vs `+0.04`), while Kalman edges OOS Net Sharpe (`+0.69` vs `+0.67`) with `21 bps/yr` lower cost drag.
3. **Hypothesis 3 (Regime & Catalyst Conditioning):**  
   - Enforcing a strict BMO/AMC **own-earnings blackout** (verified `0.0000` weight entering day `E` and on day `E`) plus portfolio-level VIX vol-target throttling (`0.50x` when VIX > 28) lifts **Gross Sharpe by `+0.21` (`+0.60` → `+0.81`)**, raises Full Net Sharpe from `+0.36` to `+0.39`, and **nearly halves Net Max DD (`-24.95%` → `-13.68%`, `-11.3%`)**. Note honestly that the overlay rescues IS (`+0.04` vs `-0.41`) at the cost of lower OOS Net Sharpe (`+0.69` vs `+1.04` unfiltered) due to extra blackout churn (`12.6x` vs `8.6x` turnover) and lower vol scaling during stress bounces.
   - Alpha concentrates strongly around **Hyperscaler/Anchor Earnings Windows (`[0, +2d]`: `+1.42` Gross / `+0.88` Net Sharpe)** and **Low-VIX (`<16`: `+1.35` Gross / `+0.91` Net Sharpe)** dispersion regimes.
4. **Honest Failure Modes & Weak Spots:**  
   - **High-VIX (`> 24`) & 2022 Semi Bear Market:** In High-VIX regimes (`+0.09` Gross / `-0.40` Net Sharpe) and 2022 (`+0.20` Gross / `-0.31` Net Sharpe), cross-tier correlations spiked and multi-quarter valuation compression dampened short-horizon mean reversion (though the true portfolio-level VIX throttle limited 2022 vol to `4.23%` and drawdown well below the unfiltered book).
   - **Per-Tier Divergence:** Core optical tiers **`dsp_serdes` (`+2.38%/yr` Net)** and **`transceivers_lasers` (`+1.81%/yr` Net)**—plus `contract_mfg` (`+0.19%/yr` Net)—drove returns (`AVGO +1.41%`, `COHR +1.17%`, `MRVL +0.93%`, `LITE +0.86%`, `CRDO +0.76%`), whereas **`networking_fiber` (`-1.93%/yr` Net, dragged by `GLW -1.58%` and `CIEN -0.49%`)** and post-IPO **`ALAB` (`-0.73%`)** accounted for the bulk of negative attribution.

---

## 2. Point-in-Time Universe & Liquidity Regime Shift

All instruments obey strict point-in-time (PIT) eligibility: an asset enters the tradable set at close `t` only after `t >= pit_start_date`, `>= 63` trading days of valid post-IPO history, trailing 20-day median dollar volume `>= $10M`, and **reconstructed unadjusted historical tape close** `>= $3.00` (computed by reversing Yahoo Finance's backward split adjustments using `Stock Splits`, e.g., restoring `NVDA` 2018-01-02 from split-adjusted `$4.98` to true tape `$199.35`, `AVGO` from `$26.70` to `$267.01`, and `ANET` from `$14.44` to `$231.03`).

![Point-in-Time Universe and ADV Liquidity Shift](figures/01_universe_timeline_and_tiers.png)

| Ticker | Supply-Chain Tier | First Eligible (PIT) | Eligible Days | Median ADV ($M) | Recent 63d ADV ($M) | Borrow (bps/yr) | Spread Floor (bps) |
|---|---|---|---:|---:|---:|---:|---:|
| `COHR` | Transceivers & Lasers | 2018-04-03 | 2,196 | 81.7 | 1,857.1 | 100 | 8.0 |
| `LITE` | Transceivers & Lasers | 2018-04-03 | 2,196 | 87.8 | 3,188.1 | 100 | 8.0 |
| `AAOI` | Transceivers & Lasers | 2018-04-03* | 1,121 | 13.5 | 669.0 | 300 | 15.0 |
| `CRDO` | Optical DSP / SerDes | 2022-08-09 | 1,075 | 64.6 | 1,184.7 | 100 | 8.0 |
| `ALAB` | Optical DSP / SerDes | 2024-06-18 | 633 | 574.6 | 1,118.2 | 300 | 15.0 |
| `MRVL` | Optical DSP / SerDes | 2018-04-03 | 2,196 | 482.9 | 4,261.2 | 35 | 5.0 |
| `AVGO` | Optical DSP / SerDes | 2018-04-03 | 2,196 | 1,314.2 | 9,009.5 | 35 | 2.0 |
| `FN` | Contract Mfg | 2018-04-03 | 2,134 | 24.7 | 324.0 | 100 | 8.0 |
| `ANET` | Networking & Fiber | 2018-04-03 | 2,196 | 291.4 | 1,259.8 | 35 | 5.0 |
| `GLW` | Networking & Fiber | 2018-04-03 | 2,196 | 167.1 | 1,035.2 | 35 | 5.0 |
| `CIEN` | Networking & Fiber | 2018-04-03 | 2,196 | 89.2 | 954.6 | 35 | 5.0 |

*\*`AAOI` automatically drops out of the PIT tradable set during its 2019–2023 sub-`$3` / sub-`$10M` ADV distress period and re-enters once liquidity recovers.*

---

## 3. Exploratory Research Findings

### 3.1 Hypothesis 1: Cross-Tier Lead-Lag & Catalyst Propagation

![Lead-Lag and Catalyst Diagnostics](figures/02_lead_lag_analysis.png)

- **Intraday 15-Minute Bar Decay (Panel A):** Within-session correlations between the anchor basket (`NVDA`, `AVGO`, `SMH`) and all 10 non-anchor optical names collapse immediately after `lag = 0` (`MRVL 0.807`, `ALAB 0.779`, `CRDO 0.769`, `LITE 0.739`, `GLW 0.725`, `AAOI 0.704`, `ANET 0.691`, `COHR 0.686`, `CIEN 0.651`, `FN 0.650`) into mild negative reversal at `lag = +1` (`LITE -0.065`, `CRDO -0.044`, `MRVL -0.038`, `ALAB -0.037`, `CIEN -0.035`). Tradable cross-tier lead-lag in modern AI optics lives at **sub-second to 1-minute frequencies** (requiring ITCH/TAQ L1/L2 feeds), not 15m or daily bars.
- **Overnight vs. Intraday Tug-of-War (Lou, Polk & Skouras Microstructure Effect):**

| Sample | Lookback | Overnight IC (`C[t]→O[t+1]`) | Intraday IC (`O[t+1]→C[t+1]`) | Fwd 10d IC | Fwd 21d IC |
|---|---:|---:|---:|---:|---:|
| IS (`2018–2022`) | 10d | **-0.0562** | +0.0315 | -0.0333 | -0.0318 |
| IS (`2018–2022`) | 21d | **-0.0536** | +0.0188 | -0.0281 | -0.0226 |
| IS (`2018–2022`) | 63d | -0.0111 | +0.0055 | -0.0202 | -0.0254 |
| OOS (`2023–2026`) | 10d | +0.0036 | +0.0049 | -0.0351 | -0.0241 |
| OOS (`2023–2026`) | 42d | +0.0052 | +0.0097 | -0.0047 | -0.0192 |
| OOS (`2023–2026`) | 63d | -0.0028 | +0.0006 | **-0.0415** | **-0.0530** |

In-sample, mean reversion occurred predominantly **overnight** (`IC = -0.054` to `-0.056`), while regular trading hours showed **intraday continuation** (`+0.019` to `+0.032`). Executing a fast mean-reversion signal at `next_open` therefore forfeits the first night's reversion and absorbs adverse intraday trend—making multi-day holding discipline (`6–7+` days) essential. Out-of-sample, multi-week mean reversion persisted strongly at `63d` (`-0.053` Fwd 21d IC) once Kalman intercept over-adaptation was eliminated.

### 3.2 Hypothesis 2: Cointegration, Kalman Hedge Ratios & Economic RV vs. PCA

![Cointegration and RV vs PCA Comparison](figures/03_cointegration_and_rv_spreads.png)

- **Adaptive Hedge Ratios (Panel A):** Static OLS (`COHR/LITE`: `β = 0.715`, ADF `p = 0.113`) fails to reject a unit root across structural breaks such as the July 2022 `IIVI -> COHR` merger and 2024 AI 800G transceiver ramp, whereas the causal Kalman filter adapts smoothly (`β_end = 0.702`, `σ_β = 0.078`, residual ADF `p < 0.001`).
- **Undamped Causal OU Half-Lives (Panel B):** Estimated over trailing `126d` windows on undamped cumulative tier-relative residuals, median half-lives range from **`11.1d` (`CRDO`) to `22.8d` (`AAOI`)**, with **`22.3%` of PIT asset-days (`n = 19,802`) exceeding the `35d` cutoff** and receiving downweighted exposure during trending regimes.
- **Economic RV vs. Pure PCA (Panel C):** Economic tier structure outperforms rolling PCA across both full sample (`+0.36` vs `-0.45` Net Sharpe) and out-of-sample (`+0.64` vs `-0.13` Net Sharpe).

---

## 4. Backtest Results & Execution Ablations

![Gross vs Net and Execution Comparison](figures/04_backtest_gross_vs_net_and_execution.png)

| Strategy Variant | Gross Sharpe | Net Sharpe | IS Net Sharpe | OOS Net Sharpe | Net CAGR | Ann. Vol | Net Max DD | Avg Hold (d) | Ann. Turnover | Cost Drag (bps/yr) | Breakeven Extra (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Blended (Primary, Aggr Open)** | **0.81** | **+0.39** | +0.04 | **+0.69** | +2.26% | 6.13% | -13.68% | 6.2 | 12.6x | 254 | +9.6 |
| **Blended (Passive Limit Sim)** | 0.67 | **+0.46** | **+0.09** | **+0.77** | **+2.65%** | 6.14% | **-13.06%** | 6.3 | 12.4x | **133** | **+11.2** |
| Blended (Aggr Next-VWAP) | 0.83 | +0.41 | +0.10 | +0.67 | +2.32% | 6.02% | -13.18% | 6.2 | 12.6x | 255 | +9.8 |
| **Economic Supply-Chain RV Only** | 0.73 | +0.36 | +0.01 | **+0.64** | +2.02% | 6.15% | -12.19% | 6.8 | 11.4x | 233 | +9.6 |
| Pure Lead-Lag Only | 0.09 | -0.79 | -1.02 | -0.47 | -3.17% | 3.95% | -28.62% | 3.0 | 17.2x | 348 | -9.1 |
| Pure Statistical PCA Benchmark | 0.21 | -0.45 | -0.70 | -0.13 | -2.48% | 5.27% | -26.61% | 3.8 | 17.7x | 348 | -6.7 |
| Blended (No Earnings/VIX Filter) | 0.60 | +0.36 | -0.41 | +1.04 | +2.42% | 7.40% | -24.95% | 9.2 | 8.6x | 177 | +15.5 |
| Blended (Rolling OLS vs Kalman) | 0.85 | +0.40 | +0.10 | +0.67 | +2.25% | 6.04% | -11.62% | 5.9 | 14.3x | 275 | +8.4 |

---

## 5. Granular PnL Attribution & Regime Diagnostics

![PnL Attribution and Regime Splits](figures/05_pnl_attribution_and_regimes.png)

### 5.1 Ex-Post Factor & Cost PnL Waterfall (Primary Aggressive Open)

| PnL Component | Annualized Contribution | Diagnostic Detail |
|---|---:|---|
| **Pure Residual Signal Alpha** | **+4.88%** | Ex-post OLS intercept (`t = +2.35`) |
| `SMH` Semiconductor Beta Exposure | +0.04% | Realized `β_SMH = +0.001` (`t = +0.15`) |
| `QQQ` Nasdaq-100 Beta Exposure | +0.04% | Realized `β_QQQ = +0.002` (`t = +0.17`); combined **`R² = 0.02%`** |
| **Total Gross Return** | **+4.95%** | **Gross Sharpe `+0.81`**, Avg Net Exposure `-0.35%` |
| Bid-Ask Half-Spread Drag | -1.73% | Corwin-Schultz + ADV-tier floors |
| Square-Root Market Impact Drag | -0.47% | Almgren-Chriss law at `$10M` NAV |
| Commissions & Clearing | -0.13% | `0.5 bps` institutional rate |
| Short-Borrow Fee Accrual | -0.19% | ACT/360 calendar-day tiered GC (`35 bps`), Mod (`100 bps`), Warm-HTB (`300 bps`) |
| Financing Spread Drag | -0.02% | ACT/360 prime-brokerage spread (`50 bps`) on non-zero net exposure |
| **Net Realized Return** | **+2.42%** | **Net Sharpe `+0.39`** (`+0.69` OOS; `+0.46` Full / `+0.77` OOS Passive) |

### 5.2 Per-Tier Attribution

| Supply-Chain Tier | Gross Ann. (%) | Net Ann. (%) | Cost Drag (%) | Avg Abs Weight (%) | Takeaway |
|---|---:|---:|---:|---:|---|
| `dsp_serdes` (`AVGO`, `CRDO`, `MRVL`, `ALAB`) | **+3.06%** | **+2.38%** | 0.68% | 16.3% | Strongest net alpha (`AVGO +1.41%`, `MRVL +0.93%`, `CRDO +0.76%`) |
| `transceivers_lasers` (`LITE`, `COHR`, `AAOI`) | **+2.42%** | **+1.81%** | 0.61% | 10.9% | Broad pure-play alpha (`COHR +1.17%`, `LITE +0.86%`) |
| `contract_mfg` (`FN`) | +0.51% | +0.19% | 0.32% | 5.1% | Positive net carry after QP turnover discipline |
| `anchors_benchmarks` (`SMH`, `QQQ` hedge legs) | +0.16% | -0.04% | 0.20% | 8.3% | Virtually free beta neutrality (`R² = 0.02%`) |
| `networking_fiber` (`CIEN`, `ANET`, `GLW`) | -1.20% | -1.93% | 0.73% | 21.7% | Legacy glass/fiber (`GLW -1.58%`, `CIEN -0.49%`) vs AI Ethernet (`ANET +0.15%`) |

### 5.3 Regime & Catalyst Performance Splits (Primary Aggressive Open)

| Regime / Split | Trading Days | Gross Ann. Ret | Net Ann. Ret | Gross Sharpe | Net Sharpe |
|---|---:|---:|---:|---:|---:|
| In-Sample (`2018–2022`) | 1,196 | +2.66% | +0.22% | +0.54 | +0.04 |
| **Out-of-Sample (`2023–2026`)** | 999 | **+7.71%** | **+5.05%** | **+1.06** | **+0.69** |
| **Low VIX (`< 16`)** | 727 | **+8.42%** | **+5.68%** | **+1.35** | **+0.91** |
| Normal VIX (`16 – 24`) | 1,035 | +4.43% | +1.85% | +0.67 | +0.28 |
| High VIX (`> 24`) | 433 | +0.38% | -1.72% | +0.09 | -0.40 |
| Pre-AI Cycle (`2018–2021`) | 945 | +3.13% | +0.62% | +0.61 | +0.12 |
| Semi Bear Market (`2022`) | 251 | +0.86% | -1.30% | +0.20 | -0.31 |
| **AI Optics Boom (`2023–2024`)** | 502 | **+9.88%** | **+7.24%** | **+1.32** | **+0.97** |
| Maturation & Vol (`2025–2026`) | 497 | +5.51% | +2.84% | +0.78 | +0.40 |
| **Hyperscaler/Anchor Earnings (`[0, +2d]`)** | 522 | **+8.44%** | **+5.24%** | **+1.42** | **+0.88** |
| Non-Catalyst Days | 1,673 | +3.87% | +1.54% | +0.63 | +0.25 |

---

## 6. Capacity Curve & Parameter Stability

![Capacity and Parameter Sensitivity](figures/06_capacity_and_sensitivity.png)

- **Capacity Curve (Panel A, open-loop QP target weights across NAVs):** Under the square-root market impact model, full-sample aggressive Net Sharpe stays positive all the way to **`$250M` NAV**: **`+0.42` at `$1M`**, **`+0.38` at `$5M`**, **`+0.36` at `$10M`** (vs. `+0.39` closed-loop), **`+0.32` at `$25M`**, **`+0.27` at `$50M`**, **`+0.19` at `$100M`**, and **`+0.06` at `$250M`** (with **OOS `2023+` Net Sharpe at `+0.73` `$1M`, `+0.69` `$10M`, `+0.62` `$50M`, `+0.57` `$100M`, and `+0.47` `$250M`**).
- **Parameter Stability (Panel B):** All **20/20** cells in the `residual_lookback x zscore_window` grid (`15d–63d` x `30d–84d`) are strictly net positive (`+0.10` to `+0.49` Full Net Sharpe; `+0.50` to `+0.78` OOS Net Sharpe), forming a broad plateau across `30d–63d` x `30d–63d` peaking at `63d x 42d` (`+0.93` Gross / `+0.49` Net / `+0.78` OOS Net; default `42d x 63d` sits inside the plateau at `+0.81` Gross / `+0.39` Net / `+0.69` OOS Net).

---

## 7. Failure Modes & Production Next Steps

1. **Execution Quality Remains the Primary Edge Lever:** Crossing full spreads aggressively (`254 bps/yr` drag) consumes roughly half of full-sample gross alpha (`+495 bps/yr`), whereas passive bid/ask execution nearly halves cost drag (`133 bps/yr`) and lifts Net Sharpe to `+0.46` full sample / `+0.77` OOS despite genuine adverse selection (`-83 bps/yr` lower gross return; `95.4%` avg fill rate).
2. **Peer Grouping Refinement (`networking_fiber`):** Grouping legacy optical fiber/glass (`GLW`) with hyper-growth AI Ethernet switching (`ANET`) caused `-1.93%/yr` net drag. Separating datacenter switching (`ANET`/`CSCO`) from pure-play optical components (`COHR`/`LITE`/`AAOI`/`CRDO`/`MRVL`) is a clear domain refinement.
3. **Sub-Minute Data Upgrade (`Databento` / `Polygon`):** The `15m` cross-correlation decay confirms anchor-to-optics lead-lag happens inside 15 minutes. Plugging `DatabentoProvider` (`XNAS.ITCH` `OHLCV-1s` / `TBBO`) into `MarketDataProvider` enables testing sub-minute order-book imbalance propagation with real NBBO spread & queue modeling.
4. **Options IV Overlay:** Integrating historical options implied-move data into `apply_regime_and_event_overlay(..., implied_move=...)` allows replacing the binary earnings blackout (`+4.0x/yr` extra turnover vs. unfiltered) with continuous **implied-move / realized-vol sizing**.
5. **Survivorship & Delisting Bias (Free-Data Limitation):** While entry-side point-in-time eligibility is strictly enforced (late IPOs `CRDO`/`ALAB`, `63d` warmup, `$10M` ADV, and split-reconstructed `$3` tape close), Yahoo Finance does not serve delisted historical tickers. Consequently, the `2018–2026` universe omits historically acquired or delisted optical peers — notably `OCLR` (acquired by `LITE`, Dec 2018), `FNSR` (acquired by `IIVI`/`COHR`, Sep 2019), `ACIA` (acquired by `CSCO`, Mar 2021), `IPHI` (acquired by `MRVL`, Apr 2021), `NPTN` (acquired by `LITE`, Aug 2022), `INFN` (acquired by Nokia, Feb 2025), and distressed micro-cap `EMKR` (delisted Feb 2025). For a dollar-neutral mean-reversion strategy, this omits both **short-side M&A buyout gap risk** and **long-side terminal distress risk** (concentrated primarily in In-Sample `2018–2022`, where 5 of the 6 major liquid exits occurred; `2023–2026` OOS core tiers are largely unaffected, though `MRVL`'s announced Nov 2026 acquisition of `LITE` introduces live merger-arb spread dynamics). Production deployment requires plugging a survivorship-free feed (**CRSP**, **Norgate Data**, **Sharadar**, or **Polygon.io** delisted history) into `MarketDataProvider` alongside `delist_date` and merger cash-out handling.
