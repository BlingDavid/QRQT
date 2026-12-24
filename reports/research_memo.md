# Research Memo: AI Optical Interconnect Supply-Chain Lead-Lag & Relative-Value Engine

**Date:** December 14, 2026  
**Sample:** `2018-01-02` to `2026-12-14` (`2,250` daily trading bars; `60d` of `15m` intraday bars; `17` historical earnings calendars)  
**Walk-Forward Split:** In-Sample (`2018-01-02` – `2022-12-31`, `1,196` active days) vs. Out-of-Sample (`2023-01-03` – `2026-12-14`, `991` active days — AI Optics CapEx Supercycle)  
**Base Book Assumptions:** `$10M` NAV, `10%` target vol, dollar-neutral & `SMH`/`QQQ` beta-neutral, strict `t -> t+1` execution lag  

---

## 1. Executive Summary

We design, audit, and evaluate a strictly point-in-time (PIT), market-neutral quantitative research and execution framework across the **AI optical interconnect supply chain**—spanning lasers/transceivers (`COHR`, `LITE`, `AAOI`), optical DSPs/SerDes (`CRDO`, `ALAB`, `MRVL`, `AVGO`), optical contract manufacturing (`FN`), and AI networking/fiber (`ANET`, `GLW`, `CIEN`), benchmarked against liquid semiconductor anchors (`NVDA`, `TSM`, `SMH`, `QQQ`) and hyperscaler CapEx catalysts (`MSFT`, `META`, `GOOGL`, `AMZN`).

### Key Empirical Findings

1. **Hypothesis 1 (Cross-Tier Lead-Lag) — Falsified at Daily & 15-Minute Horizons:**  
   Within-session `15m` cross-correlations between liquid anchors (`NVDA`, `AVGO`, `SMH`) and smaller optical pure-plays (`COHR`, `LITE`, `FN`, `CRDO`, `ALAB`) peak **contemporaneously at `lag = 0` (`r = 0.64 – 0.79`)** and turn **mildly negative at `lag = +1` bar (`-0.01` to `-0.07`)**. With optical pure-play liquidity expanding 10x–50x during the AI cycle (recent 63d ADV `$324M – $3.62B`), electronic market makers reprice optical pure-plays on **sub-minute timescales**. A standalone daily lead-lag strategy yields **`+0.02` Gross Sharpe / `-0.76` Net Sharpe** (`-1.21` OOS).
2. **Hypothesis 2 (Economic Supply-Chain Relative Value vs. Pure PCA) — Clear Structural Edge Out-of-Sample:**  
   - Our primary blended market-neutral strategy (85% Economic Tier RV / 15% Lead-Lag + Earnings/VIX Overlay) achieves **near-zero realized factor beta** (`β_SMH = +0.006`, `t = 0.63`; `β_QQQ = -0.014`, `t = -1.04`; combined **`R² = 0.07%`**) and **`+3.64%/yr` pure residual alpha** (**Gross Sharpe `+0.50` Full / `+0.60` OOS**).
   - Under **aggressive spread-crossing at `t+1` open**, full-sample Net Sharpe is **`+0.01`** (IS `-0.16`, **OOS `+0.19`**, **AI Optics Boom `2023–2024`: `+0.96` Gross / `+0.53` Net Sharpe**), with `351 bps/yr` total cost drag (`215 bps` spread + `98 bps` square-root impact + `14 bps` commission + `24 bps` short borrow).
   - Under **realistic passive bid/ask limit execution** (resting at `open ± half_spread`, filling only on strict trade-through with explicit queue adverse selection), passive gross Sharpe is honestly lower than aggressive (`+0.39` vs `+0.50` due to real adverse selection), yet cutting total cost drag in half (`175` vs `351 bps/yr`) lifts **Net Sharpe to `+0.16` Full (`+0.02` IS, `+0.31` OOS; Net CAGR `+0.90%`; Net Max DD `-18.08%`; breakeven extra cost `+4.2 bps`)**.
   - **Economic Supply-Chain RV decisively outperforms Pure Statistical PCA:** Standalone Economic Tier RV delivers **`+0.54` Gross / `+0.10` Net Sharpe Full (`+0.43` Net OOS)** and `-19.43%` Max DD, crushing the rolling Avellaneda-Lee PCA benchmark (`+0.28` Gross / `-0.37` Net Full / `-0.29` Net OOS, `-27.53%` Max DD, `118 bps/yr` higher cost drag).
   - **Adaptive Kalman vs. Rolling OLS Out-of-Sample:** With properly scaled intercept process noise (`Q_α = 1e-8 << Q_β`), the Kalman filter outperforms 63-day Rolling OLS out-of-sample by **`+0.65` Net Sharpe (`+0.19` vs `-0.46`)** during the 2023–2026 AI structural regime shift.
3. **Hypothesis 3 (Regime & Catalyst Conditioning):**  
   - Enforcing a strict BMO/AMC **own-earnings blackout** (verified `0.0000` weight entering day `E` and on day `E`) plus VIX throttle lifts **Gross Sharpe by `+0.33` (`+0.17` -> `+0.50`)**, improves Net Sharpe by `+0.11`, and cuts Max DD by `4.8%` (`-25.38%` -> `-20.55%`).
   - Alpha concentrates strongly around **Hyperscaler/Anchor Earnings Windows (`[0, +2d]`: `+0.93` Gross / `+0.37` Net Sharpe)** and **Low-VIX (`<16`: `+0.94` Gross / `+0.45` Net Sharpe)** dispersion regimes.
4. **Honest Failure Modes & Weak Spots:**  
   - **2022 Semi Bear Market (`-0.13` Gross / `-0.71` Net Sharpe):** During the 2022 rate-hike selloff, cross-tier correlation spiked toward 1 and multi-quarter valuation compression overwhelmed short-horizon mean reversion.
   - **Per-Tier Divergence:** Core optical tiers **`transceivers_lasers` (`+0.97%/yr` Net)** and **`dsp_serdes` (`+0.80%/yr` Net)** were solidly net positive even aggressively (`LITE +1.17%`, `AVGO +0.99%`, `CRDO +0.31%`, `MRVL +0.23%`), whereas **`networking_fiber` (`-1.39%/yr` Net, dragged by `GLW -1.13%`)** and early post-IPO **`ALAB` (`-0.73%`)** accounted for the bulk of negative attribution.

---

## 2. Point-in-Time Universe & Liquidity Regime Shift

All instruments obey strict point-in-time (PIT) eligibility: an asset enters the tradable set at close `t` only after `t >= pit_start_date`, `>= 63` trading days of valid post-IPO history, trailing 20-day median dollar volume `>= $10M`, and **reconstructed unadjusted historical tape close** `>= $3.00` (computed by reversing Yahoo Finance's backward split adjustments using `Stock Splits`, e.g., restoring `NVDA` 2018-01-02 from split-adjusted `$4.98` to true tape `$199.35`, `AVGO` from `$26.70` to `$267.01`, and `ANET` from `$14.44` to `$231.03`).

![Point-in-Time Universe and ADV Liquidity Shift](figures/01_universe_timeline_and_tiers.png)

| Ticker | Supply-Chain Tier | First Eligible (PIT) | Eligible Days | Median ADV ($M) | Recent 63d ADV ($M) | Borrow (bps/yr) | Spread Floor (bps) |
|---|---|---|---:|---:|---:|---:|---:|
| `COHR` | Transceivers & Lasers | 2018-04-03 | 2,188 | 81.4 | 1,876.7 | 100 | 8.0 |
| `LITE` | Transceivers & Lasers | 2018-04-03 | 2,188 | 87.6 | 3,621.7 | 100 | 8.0 |
| `AAOI` | Transceivers & Lasers | 2018-04-03* | 1,113 | 13.4 | 733.7 | 300 | 15.0 |
| `CRDO` | Optical DSP / SerDes | 2022-08-09 | 1,067 | 62.7 | 1,287.6 | 100 | 8.0 |
| `ALAB` | Optical DSP / SerDes | 2024-06-18 | 625 | 572.6 | 1,172.4 | 300 | 15.0 |
| `MRVL` | Optical DSP / SerDes | 2018-04-03 | 2,188 | 481.5 | 4,330.9 | 35 | 5.0 |
| `AVGO` | Optical DSP / SerDes | 2018-04-03 | 2,188 | 1,309.4 | 8,470.5 | 35 | 2.0 |
| `FN` | Contract Mfg | 2018-04-03 | 2,126 | 24.5 | 324.0 | 100 | 8.0 |
| `ANET` | Networking & Fiber | 2018-04-03 | 2,188 | 290.4 | 1,212.2 | 35 | 5.0 |
| `GLW` | Networking & Fiber | 2018-04-03 | 2,188 | 166.9 | 1,074.6 | 35 | 5.0 |
| `CIEN` | Networking & Fiber | 2018-04-03 | 2,188 | 88.8 | 954.6 | 35 | 5.0 |

*\*`AAOI` automatically drops out of the PIT tradable set during its 2019–2023 sub-`$3` / sub-`$10M` ADV distress period and re-enters once liquidity recovers.*

---

## 3. Exploratory Research Findings

### 3.1 Hypothesis 1: Cross-Tier Lead-Lag & Catalyst Propagation

![Lead-Lag and Catalyst Diagnostics](figures/02_lead_lag_analysis.png)

- **Intraday 15-Minute Bar Decay (Panel A):** Within-session correlations between the anchor basket (`NVDA`, `AVGO`, `SMH`) and optical names collapse immediately after `lag = 0` (`ALAB 0.765`, `CRDO 0.747`, `LITE 0.707`, `COHR 0.668`, `FN 0.641`) into mild negative reversal at `lag = +1` (`LITE -0.066`, `CRDO -0.049`, `ALAB -0.032`). Tradable cross-tier lead-lag in modern AI optics lives at **sub-second to 1-minute frequencies** (requiring ITCH/TAQ L1/L2 feeds), not 15m or daily bars.
- **Overnight vs. Intraday Tug-of-War (Lou, Polk & Skouras Microstructure Effect):**

| Sample | Lookback | Overnight IC (`C[t]→O[t+1]`) | Intraday IC (`O[t+1]→C[t+1]`) | Fwd 10d IC | Fwd 21d IC |
|---|---:|---:|---:|---:|---:|
| IS (`2018–2022`) | 10d | **-0.0562** | +0.0315 | -0.0333 | -0.0318 |
| IS (`2018–2022`) | 21d | **-0.0536** | +0.0188 | -0.0281 | -0.0226 |
| IS (`2018–2022`) | 63d | -0.0111 | +0.0055 | -0.0202 | -0.0254 |
| OOS (`2023–2026`) | 10d | +0.0025 | +0.0043 | -0.0373 | -0.0283 |
| OOS (`2023–2026`) | 42d | +0.0044 | +0.0090 | -0.0092 | -0.0230 |
| OOS (`2023–2026`) | 63d | -0.0044 | -0.0001 | **-0.0469** | **-0.0591** |

In-sample, mean reversion occurred predominantly **overnight** (`IC = -0.054` to `-0.056`), while regular trading hours showed **intraday continuation** (`+0.019` to `+0.032`). Executing a fast mean-reversion signal at `next_open` therefore forfeits the first night's reversion and absorbs adverse intraday trend—making multi-day holding discipline (`6–7+` days) essential. Out-of-sample, multi-week mean reversion persisted strongly at `63d` (`-0.059` Fwd 21d IC) once Kalman intercept over-adaptation was eliminated.

### 3.2 Hypothesis 2: Cointegration, Kalman Hedge Ratios & Economic RV vs. PCA

![Cointegration and RV vs PCA Comparison](figures/03_cointegration_and_rv_spreads.png)

- **Adaptive Hedge Ratios (Panel A):** Static OLS (`β = 0.715`, ADF `p = 0.114`) fails to track structural breaks around the July 2022 `IIVI -> COHR` merger and 2024 AI 800G transceiver ramp, whereas the causal Kalman filter tracks dynamic beta smoothly (`0.45 -> 0.82 -> 0.70`).
- **Undamped Causal OU Half-Lives (Panel B):** Estimated over trailing `126d` windows on undamped cumulative tier-relative residuals, median half-lives range from **`11.1d` (`CRDO`) to `20.6d` (`AAOI`)**, with **`17.8%` of asset-days genuinely exceeding the `35d` cutoff** and receiving downweighted exposure during trending regimes.
- **Economic RV vs. Pure PCA (Panel C):** Economic tier structure outperforms rolling PCA across both full sample (`+0.10` vs `-0.37` Net Sharpe) and out-of-sample (`+0.43` vs `-0.29` Net Sharpe).

---

## 4. Backtest Results & Execution Ablations

![Gross vs Net and Execution Comparison](figures/04_backtest_gross_vs_net_and_execution.png)

| Strategy Variant | Gross Sharpe | Net Sharpe | IS Net Sharpe | OOS Net Sharpe | Net CAGR | Ann. Vol | Net Max DD | Avg Hold (d) | Ann. Turnover | Cost Drag (bps/yr) | Breakeven Extra (bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Blended (Primary, Aggr Open)** | **0.50** | **+0.01** | -0.16 | **+0.19** | -0.22% | 7.13% | -20.55% | 6.3 | 13.8x | 351 | +0.1 |
| **Blended (Passive Limit Sim)** | 0.39 | **+0.16** | **+0.02** | **+0.31** | **+0.90%** | 7.38% | **-18.08%** | 6.4 | 13.9x | **175** | **+4.2** |
| Blended (Aggr Next-VWAP) | 0.46 | -0.04 | -0.19 | +0.13 | -0.54% | 7.02% | -20.41% | 6.3 | 13.8x | 351 | -1.1 |
| **Economic Supply-Chain RV Only** | **0.54** | **+0.10** | -0.21 | **+0.43** | **+0.47%** | 7.37% | -19.43% | 7.0 | 12.4x | 320 | **+3.0** |
| Pure Lead-Lag Only | 0.02 | -0.76 | -0.69 | -1.21 | -4.27% | 5.56% | -33.21% | 3.4 | 17.3x | 429 | -12.1 |
| Pure Statistical PCA Benchmark | 0.28 | -0.37 | -0.44 | -0.29 | -2.70% | 6.70% | -27.53% | 4.3 | 17.6x | 438 | -7.1 |
| Blended (No Earnings/VIX Filter) | 0.17 | -0.10 | -0.60 | +0.44 | -1.07% | 7.83% | -25.38% | 9.5 | 8.2x | 207 | -4.7 |
| Blended (Rolling OLS vs Kalman) | 0.53 | +0.02 | +0.31 | -0.46 | -0.09% | 6.50% | -25.01% | 5.9 | 13.6x | 335 | +0.5 |

---

## 5. Granular PnL Attribution & Regime Diagnostics

![PnL Attribution and Regime Splits](figures/05_pnl_attribution_and_regimes.png)

### 5.1 Ex-Post Factor & Cost PnL Waterfall (Primary Aggressive Open)

| PnL Component | Annualized Contribution | Diagnostic Detail |
|---|---:|---|
| **Pure Residual Signal Alpha** | **+3.64%** | Ex-post OLS intercept (`t = +1.50`) |
| `SMH` Semiconductor Beta Exposure | +0.18% | Realized `β_SMH = +0.006` (`t = +0.63`) |
| `QQQ` Nasdaq-100 Beta Exposure | -0.28% | Realized `β_QQQ = -0.014` (`t = -1.04`); combined **`R² = 0.07%`** |
| **Total Gross Return** | **+3.54%** | **Gross Sharpe `+0.50`**, Avg Net Exposure `-0.94%` |
| Bid-Ask Half-Spread Drag | -2.15% | Corwin-Schultz + ADV-tier floors |
| Square-Root Market Impact Drag | -0.98% | Almgren-Chriss law at `$10M` NAV |
| Commissions & Clearing | -0.14% | `0.5 bps` institutional rate |
| Short-Borrow Fee Accrual | -0.24% | Tiered GC (`35 bps`), Mod (`100 bps`), Warm-HTB (`300 bps`) |
| **Net Realized Return** | **+0.04%** | **Net Sharpe `+0.01`** (`+0.19` OOS; `+0.16` Full / `+0.31` OOS Passive) |

### 5.2 Per-Tier Attribution

| Supply-Chain Tier | Gross Ann. (%) | Net Ann. (%) | Cost Drag (%) | Avg Abs Weight (%) | Takeaway |
|---|---:|---:|---:|---:|---|
| `transceivers_lasers` (`LITE`, `COHR`, `AAOI`) | **+2.11%** | **+0.97%** | 1.14% | 15.0% | Strongest net alpha tier (`LITE +1.17%`, `COHR +0.00%`) |
| `dsp_serdes` (`AVGO`, `CRDO`, `MRVL`, `ALAB`) | **+1.66%** | **+0.80%** | 0.85% | 18.6% | Broad net alpha (`AVGO +0.99%`, `CRDO +0.31%`, `MRVL +0.23%`) |
| `anchors_benchmarks` (`SMH`, `QQQ` hedge legs) | +0.13% | +0.02% | 0.12% | 4.7% | Virtually free beta neutrality (`R² = 0.07%`) |
| `contract_mfg` (`FN`) | +0.09% | -0.36% | 0.46% | 6.9% | Sole-source NVDA compounder; costs outweigh weak gross edge |
| `networking_fiber` (`CIEN`, `ANET`, `GLW`) | -0.45% | -1.39% | 0.94% | 23.4% | Legacy glass/fiber (`GLW -1.13%`) decoupled from AI Ethernet (`ANET`) |

### 5.3 Regime & Catalyst Performance Splits (Primary Aggressive Open)

| Regime / Split | Trading Days | Gross Ann. Ret | Net Ann. Ret | Gross Sharpe | Net Sharpe |
|---|---:|---:|---:|---:|---:|
| In-Sample (`2018–2022`) | 1,196 | +2.84% | -1.12% | +0.41 | -0.16 |
| **Out-of-Sample (`2023–2026`)** | 991 | **+4.39%** | **+1.43%** | **+0.60** | **+0.19** |
| **Low VIX (`< 16`)** | 725 | **+6.63%** | **+3.20%** | **+0.94** | **+0.45** |
| Normal VIX (`16 – 24`) | 1,030 | +1.28% | -2.15% | +0.18 | -0.30 |
| High VIX (`> 24`) | 432 | +3.76% | -0.04% | +0.53 | -0.01 |
| Pre-AI Cycle (`2018–2021`) | 945 | +3.82% | -0.25% | +0.54 | -0.04 |
| Semi Bear Market (`2022`) | 251 | -0.82% | -4.39% | -0.13 | -0.71 |
| **AI Optics Boom (`2023–2024`)** | 502 | **+7.10%** | **+3.91%** | **+0.96** | **+0.53** |
| Maturation & Vol (`2025–2026`) | 489 | +1.60% | -1.11% | +0.22 | -0.15 |
| **Hyperscaler/Anchor Earnings (`[0, +2d]`)** | 522 | **+6.68%** | **+2.66%** | **+0.93** | **+0.37** |
| Non-Catalyst Days | 1,665 | +2.56% | -0.79% | +0.36 | -0.11 |

---

## 6. Capacity Curve & Parameter Stability

![Capacity and Parameter Sensitivity](figures/06_capacity_and_sensitivity.png)

- **Capacity Curve (Panel A):** Under the square-root market impact model, full-sample aggressive Net Sharpe is **`+0.12` at `$1M` NAV**, **`+0.06` at `$5M`**, and breaks even at **`$10M` (`+0.01`)**. Because optical pure-play ADV expanded 10x–50x post-2023, **OOS (`2023+`) capacity remains net positive up to `~$50M` NAV (`+0.30` at `$1M`, `+0.19` at `$10M`, `+0.11` at `$25M`, `+0.03` at `$50M`)**.
- **Parameter Stability (Panel B):** The `residual_lookback x zscore_window` grid displays a clean, smooth plateau at longer horizons (`42d–63d` x `42d–84d`), peaking at `63d x 63d` (**`+0.57` Gross / `+0.09` Net even aggressively**) with no fragile isolated spike.

---

## 7. Failure Modes & Production Next Steps

1. **Execution Quality Is the Primary Edge Lever:** Crossing full spreads aggressively (`351 bps/yr` drag) eats nearly all full-sample gross alpha (`+354 bps/yr`), whereas passive bid/ask execution halves cost drag (`175 bps/yr`) and achieves `+0.16` Net Sharpe full sample / `+0.31` OOS despite genuine adverse selection (`-61 bps/yr` lower gross return).
2. **Peer Grouping Refinement (`networking_fiber`):** Grouping legacy optical fiber/glass (`GLW`) with hyper-growth AI Ethernet switching (`ANET`) caused `-1.39%/yr` net drag. Separating datacenter switching (`ANET`/`CSCO`) from pure-play optical components (`COHR`/`LITE`/`AAOI`/`CRDO`/`MRVL`) is a clear domain refinement.
3. **Sub-Minute Data Upgrade (`Databento` / `Polygon`):** The `15m` cross-correlation decay confirms anchor-to-optics lead-lag happens inside 15 minutes. Plugging `DatabentoProvider` (`XNAS.ITCH` `OHLCV-1s` / `TBBO`) into `MarketDataProvider` enables testing sub-minute order-book imbalance propagation with real NBBO spread & queue modeling.
4. **Options IV Overlay:** Integrating historical options implied-move data into `apply_regime_and_event_overlay(..., implied_move=...)` allows replacing the binary earnings blackout (`+5.6x/yr` extra turnover) with continuous **implied-move / realized-vol sizing**.
5. **Survivorship & Delisting Bias (Free-Data Limitation):** While entry-side point-in-time eligibility is strictly enforced (late IPOs `CRDO`/`ALAB`, `63d` warmup, `$10M` ADV, and split-reconstructed `$3` tape close), Yahoo Finance does not serve delisted historical tickers. Consequently, the `2018–2026` universe omits historically acquired or delisted optical peers — notably `OCLR` (acquired by `LITE`, Dec 2018), `FNSR` (acquired by `IIVI`/`COHR`, Sep 2019), `ACIA` (acquired by `CSCO`, Mar 2021), `IPHI` (acquired by `MRVL`, Apr 2021), `NPTN` (acquired by `LITE`, Aug 2022), `INFN` (acquired by Nokia, Feb 2025), and distressed micro-cap `EMKR` (delisted Feb 2025). For a dollar-neutral mean-reversion strategy, this omits both **short-side M&A buyout gap risk** and **long-side terminal distress risk** (concentrated primarily in In-Sample `2018–2022`, where 5 of the 6 major liquid exits occurred; `2023–2026` OOS core tiers are largely unaffected, though `MRVL`'s announced Nov 2026 acquisition of `LITE` introduces live merger-arb spread dynamics). Production deployment requires plugging a survivorship-free feed (**CRSP**, **Norgate Data**, **Sharadar**, or **Polygon.io** delisted history) into `MarketDataProvider` alongside `delist_date` and merger cash-out handling.

